#include "llama-moe-stream.h"

#include "llama-impl.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#include <malloc.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

static const uint32_t MOE_STREAM_IO_THREADS_DEFAULT = 9;
static const uint32_t MOE_STREAM_IO_THREADS_MAX     = 18;
static const int64_t  MOE_STREAM_HOT_DECAY_TOKENS   = 64;

// O_DIRECT alignment: 4096 is a multiple of any device logical block size (512/4096), so it is
// universally valid, and reading a few extra KB of head/tail padding per slab is negligible
static const size_t MOE_STREAM_DIRECT_ALIGN = 4096;

// saturating increment - route-hotness counters accumulate over a whole run and must not wrap
static uint32_t sat_inc(uint32_t & c) {
    if (c < UINT32_MAX - 1) {
        c++;
    }
    return c;
}

// page-aligned allocation, required both for O_DIRECT reads and for Metal private-buffer uploads
static void * moe_aligned_alloc(size_t n) {
#ifdef _WIN32
    return _aligned_malloc(n, MOE_STREAM_DIRECT_ALIGN);
#else
    void * p = nullptr;
    if (posix_memalign(&p, MOE_STREAM_DIRECT_ALIGN, n) != 0) {
        p = nullptr;
    }
    return p;
#endif
}

static void moe_aligned_free(void * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

// read len bytes at file offset offs into staging (thread-safe positional read); staging must have
// room for len (+ 2*MOE_STREAM_DIRECT_ALIGN when direct). returns a pointer to the len bytes
// within staging, or nullptr on failure
static const uint8_t * llama_moe_stream_pread(llama_file & file, uint8_t * staging, size_t len, size_t offs, bool direct) {
#ifdef _WIN32
    GGML_UNUSED(direct);
    // no positional read primitive; serialize the seek+read pairs
    static std::mutex io_mtx;
    std::lock_guard<std::mutex> lock(io_mtx);
    try {
        file.seek(offs, SEEK_SET);
        file.read_raw(staging, len);
        return staging;
    } catch (...) {
        return nullptr;
    }
#else
    const int fd = file.file_id();

    if (direct) {
        // O_DIRECT requires the offset, length, and buffer all block-aligned
        const size_t a     = MOE_STREAM_DIRECT_ALIGN;
        const size_t aoffs = offs & ~(a - 1);
        const size_t head  = offs - aoffs;
        const size_t total = ((head + len + a - 1)/a)*a;
        ssize_t r;
        do {
            r = pread(fd, staging, total, aoffs);
        } while (r < 0 && errno == EINTR);
        if (r < 0 || (size_t) r < head + len) {
            return nullptr;
        }
        return staging + head;
    }

    uint8_t * p    = staging;
    size_t    left = len;
    while (left > 0) {
        const ssize_t r = pread(fd, p, left, offs);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return nullptr;
        }
        if (r == 0) {
            return nullptr; // unexpected EOF
        }
        p    += r;
        offs += (size_t) r;
        left -= (size_t) r;
    }
    return staging;
#endif
}

// true iff all of the given exps tensors are this layer's cache tensors - guards against a second,
// non-streamed expert group on the same layer index (e.g. grovemoe chexps)
bool llama_moe_stream_layer::matches(const ggml_tensor * gate, const ggml_tensor * up,
                                     const ggml_tensor * down, const ggml_tensor * gate_up) const {
    auto is_cache = [this](const ggml_tensor * t) {
        for (const auto & w : weights) {
            if (w.cache == t) {
                return true;
            }
        }
        return false;
    };

    size_t n = 0;
    for (const ggml_tensor * t : { gate, up, down, gate_up }) {
        if (t == nullptr) {
            continue;
        }
        if (!is_cache(t)) {
            return false;
        }
        n++;
    }

    return n > 0 && n == weights.size();
}

// sizes the per-layer table and clamps the I/O thread count; workers are spawned lazily on first use
llama_moe_stream::llama_moe_stream(uint32_t n_layer, uint32_t n_slots, int32_t n_io_threads, bool direct) : n_slots(n_slots) {
    layers.resize(n_layer);

    this->n_io_threads = n_io_threads <= 0 ? MOE_STREAM_IO_THREADS_DEFAULT : n_io_threads;
    this->n_io_threads = std::min<int32_t>(this->n_io_threads, MOE_STREAM_IO_THREADS_MAX);

    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
    use_direct_io = direct;
}

// stop and join the I/O workers before the cache buffers and files they use are destroyed
llama_moe_stream::~llama_moe_stream() {
    if (stats.n_calls > 0) {
        print_stats(); // the server never calls llama_perf_context_print, so report the totals at teardown
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        shutting_down = true;
        q_demand.clear();
        q_prefetch.clear();
    }
    cv_work.notify_all();
    for (auto & w : workers) {
        w.join();
    }
}

ggml_tensor * llama_moe_stream::create_cache_tensor(
        int32_t il, ggml_backend_buffer_type_t buft, const ggml_tensor * meta,
        uint16_t file_idx, size_t offs) {
    GGML_ASSERT(il >= 0 && (size_t) il < layers.size());
    GGML_ASSERT(ggml_is_contiguous(meta));
    GGML_ASSERT(meta->ne[2] > 0 && meta->ne[3] == 1);

    const uint32_t n_expert  = meta->ne[2];
    const size_t   nb_expert = ggml_nbytes(meta) / n_expert;
    GGML_ASSERT(nb_expert * n_expert == ggml_nbytes(meta));
    // a pool plan sizes each layer; otherwise every layer gets n_slots
    const uint32_t n_slots_l = pool_slots.empty() ? n_slots : pool_slots[il];
    GGML_ASSERT(n_slots_l > 0 && n_slots_l < n_expert);

    ggml_context * ctx = nullptr;
    for (auto & [cur_buft, cur_ctx] : ctxs) {
        if (cur_buft == buft) {
            ctx = cur_ctx.get();
            break;
        }
    }
    if (ctx == nullptr) {
        ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead()*(layers.size()*6 + 1),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_init(params);
        if (ctx == nullptr) {
            throw std::runtime_error("failed to create ggml context for MoE expert streaming");
        }
        ctxs.emplace_back(buft, ctx);
    }

    ggml_tensor * cache = ggml_new_tensor_3d(ctx, meta->type, meta->ne[0], meta->ne[1], n_slots_l);
    ggml_format_name(cache, "%s.stream_cache", meta->name);
    GGML_ASSERT(ggml_nbytes(cache) == nb_expert * n_slots_l);

    auto & sl = layers[il];
    if (!sl) {
        sl = std::make_unique<llama_moe_stream_layer>();
        sl->mgr      = this;
        sl->il       = il;
        sl->n_expert = n_expert;
        sl->n_slots  = n_slots_l;
        sl->n_pinned = pool_pinned.empty() ? 0 : (uint32_t) pool_pinned[il].size();
        GGML_ASSERT(sl->n_pinned < n_slots_l);
        sl->slot_expert  .resize(n_slots_l, -1);
        sl->slot_state   .resize(n_slots_l, LLAMA_MOE_STREAM_SLOT_EMPTY);
        sl->slot_origin.resize(n_slots_l, llama_moe_stream_layer::demand);
        sl->slot_claimed .resize(n_slots_l, 0);
        sl->slot_gen     .resize(n_slots_l, 0);
        sl->slot_last_use.resize(n_slots_l, 0);
        sl->slot_pinned  .resize(n_slots_l, 0);
        sl->route_hotness.resize(n_expert, 0);
        sl->seen         .resize(n_expert, 0);
        sl->keep         .resize(n_slots_l, 0);
    }
    GGML_ASSERT(sl->n_expert == n_expert && sl->n_slots == n_slots_l);

    sl->weights.push_back({ cache, file_idx, offs, nb_expert });

    max_nb_expert = std::max(max_nb_expert, nb_expert);

    return cache;
}

ggml_tensor * llama_moe_stream::create_scale_cache(
        int32_t il, ggml_backend_buffer_type_t buft, const ggml_tensor * meta,
        uint16_t file_idx, size_t offs) {
    GGML_ASSERT(il >= 0 && (size_t) il < layers.size());
    GGML_ASSERT(meta->type == GGML_TYPE_F32 && ggml_n_dims(meta) == 1);
    auto & sl = layers[il];
    // the layer's weights are registered first (create_cache_tensor)
    GGML_ASSERT(sl && (uint32_t) meta->ne[0] == sl->n_expert);

    ggml_context * ctx = nullptr;
    for (auto & [cur_buft, cur_ctx] : ctxs) {
        if (cur_buft == buft) {
            ctx = cur_ctx.get();
            break;
        }
    }
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * cache = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sl->n_slots);
    ggml_format_name(cache, "%s.stream_cache", meta->name);

    sl->scales.push_back({ cache, file_idx, offs, sizeof(float) });
    // LocalCode placement looks for this text in the server binary before it pools a family with scales
    LLAMA_LOG_DEBUG("%s: moe-stream-scales: %s streams with its experts\n", __func__, meta->name);

    return cache;
}

void llama_moe_stream::alloc_bufs(bool no_alloc) {
    for (auto & [buft, ctx_ptr] : ctxs) {
        ggml_context * ctx = ctx_ptr.get();
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        ggml_backend_buffer_t buf;
        if (no_alloc) {
            buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = buf;
            }
        } else {
            buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        }
        if (buf == nullptr) {
            throw std::runtime_error(format("unable to allocate %s buffer for MoE expert streaming", ggml_backend_buft_name(buft)));
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        bufs.emplace_back(buf);

        if (pool_slots.empty()) {
            LLAMA_LOG_INFO("%s: %12s expert cache size = %8.2f MiB (%u slots per layer)\n",
                    __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0, n_slots);
        } else {
            uint64_t n_pin = 0, n_dyn = 0;
            for (const auto & sl : layers) {
                if (sl) {
                    n_pin += sl->n_pinned;
                    n_dyn += sl->n_dynamic();
                }
            }
            LLAMA_LOG_INFO("%s: %12s expert pool size = %8.2f MiB (%" PRIu64 " permanent + %" PRIu64 " dynamic slots)\n",
                    __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0, n_pin, n_dyn);
        }
    }
}

void llama_moe_stream::open_files(const std::vector<std::string> & paths) {
    for (const auto & path : paths) {
        if (path.empty()) {
            throw std::runtime_error("MoE expert streaming requires a file-based model (not a stream/file descriptor)");
        }
    }

    auto open_all = [&](bool direct) {
        files.clear();
        for (const auto & path : paths) {
            files.emplace_back(new llama_file(path.c_str(), "rb", direct));
        }
    };

#if defined(__APPLE__)
    // macOS has no O_DIRECT: the equivalent is F_NOCACHE (no page cache for this fd's reads) plus F_RDAHEAD 0
    //   (no read-ahead) on a normally opened fd; reads keep the aligned direct path so they map to whole blocks
    if (use_direct_io) {
        open_all(false);
        bool ok = true;
        for (const auto & f : files) {
            const int fd = f->file_id();
            if (fcntl(fd, F_NOCACHE, 1) == -1) {
                ok = false;
            }
            fcntl(fd, F_RDAHEAD, 0);
        }
        if (ok) {
            uint8_t * probe = (uint8_t *) moe_aligned_alloc(MOE_STREAM_DIRECT_ALIGN);
            GGML_ASSERT(probe != nullptr);
            ok = llama_moe_stream_pread(*files.front(), probe, MOE_STREAM_DIRECT_ALIGN, 0, /*direct =*/ true) != nullptr;
            moe_aligned_free(probe);
        }
        if (!ok) {
            LLAMA_LOG_WARN("%s: F_NOCACHE not usable, falling back to buffered streaming reads\n", __func__);
            use_direct_io = false;
            open_all(false);
        } else {
            LLAMA_LOG_INFO("%s: MoE expert streaming uses F_NOCACHE (page cache bypassed)\n", __func__);
        }
    } else {
        open_all(false);
    }
#else
    open_all(use_direct_io);

    // fall back to buffered when O_DIRECT is unusable: either the open did not honor it (macOS,
    // Windows, unsupported filesystems), or it opened but a probe read fails (some network/overlay
    // filesystems accept the flag then reject aligned reads). reopening is needed because O_DIRECT
    // is a property of the fd. done here, single-threaded, before any worker starts.
    if (use_direct_io) {
        bool ok = !files.empty() && files.front()->has_direct_io();
        if (ok) {
            uint8_t * probe = (uint8_t *) moe_aligned_alloc(MOE_STREAM_DIRECT_ALIGN);
            GGML_ASSERT(probe != nullptr);
            ok = llama_moe_stream_pread(*files.front(), probe, MOE_STREAM_DIRECT_ALIGN, 0, /*direct =*/ true) != nullptr;
            moe_aligned_free(probe);
        }
        if (!ok) {
            LLAMA_LOG_WARN("%s: O_DIRECT not usable, falling back to buffered streaming reads\n", __func__);
            use_direct_io = false;
            open_all(false);
        }
    }

    if (use_direct_io) {
        LLAMA_LOG_INFO("%s: MoE expert streaming uses O_DIRECT (page cache bypassed)\n", __func__);
    }
#endif

    // one token drives ~one remap per streamed layer, so decaying every 64 tokens is
    //   64 * n_streamed_layers remap calls (computed once here, off the hot path)
    int64_t n_streamed = 0;
    for (const auto & sl : layers) {
        n_streamed += sl != nullptr;
    }
    hot_decay_interval = MOE_STREAM_HOT_DECAY_TOKENS * n_streamed;
}

// spawn the I/O thread pool on first use (from the remap callback, under mtx)
void llama_moe_stream::start_workers_locked() {
    if (workers_started) {
        return;
    }
    workers_started = true;
    workers.reserve(n_io_threads);
    for (int32_t i = 0; i < n_io_threads; i++) {
        workers.emplace_back([this]() { worker_loop(); });
    }
}

// I/O worker: pops a reserved load, reads its expert slab(s) from the GGUF file into the cache
// slot, and marks the slot RESIDENT (or flags load_failed); stale/duplicate items are skipped
void llama_moe_stream::worker_loop() {
    // page-aligned staging (Metal private buffers require page-aligned source + page-multiple
    // length; O_DIRECT needs the extra head/tail slack for its aligned reads)
    uint8_t * staging = (uint8_t *) moe_aligned_alloc(max_nb_expert + 2*MOE_STREAM_DIRECT_ALIGN);
    GGML_ASSERT(staging != nullptr);

    std::unique_lock<std::mutex> lk(mtx);
    while (true) {
        cv_work.wait(lk, [&]{ return shutting_down || !q_demand.empty() || !q_prefetch.empty(); });
        if (shutting_down) {
            break;
        }

        // demand loads (a graph op is or will soon be waiting on them) before lookahead prefetches
        llama_moe_stream_work w;
        if (!q_demand.empty()) {
            w = q_demand.front();
            q_demand.pop_front();
        } else {
            w = q_prefetch.front();
            q_prefetch.pop_front();
        }

        auto & sl = *w.sl;
        if (w.gen != sl.slot_gen[w.slot] ||
            sl.slot_state[w.slot] != LLAMA_MOE_STREAM_SLOT_LOADING ||
            sl.slot_expert[w.slot] != w.expert ||
            sl.slot_claimed[w.slot]) {
            continue; // stale or duplicate item
        }
        sl.slot_claimed[w.slot] = 1;

        const bool speculative = sl.slot_origin[w.slot] != llama_moe_stream_layer::demand;
        stats.n_reads++;
        const int64_t t_read0 = ggml_time_us();
        if (n_reading++ == 0) {
            t_reading_from = t_read0;
        }
        lk.unlock();

        size_t nb_read = 0;
        bool ok = true;
        for (const auto & wt : sl.weights) {
            const uint8_t * data = llama_moe_stream_pread(*files[wt.file_idx], staging, wt.nb_expert, wt.offs + (size_t) w.expert*wt.nb_expert, use_direct_io);
            if (data == nullptr) {
                ok = false;
                break;
            }
            ggml_backend_tensor_set(wt.cache, data, (size_t) w.slot*wt.nb_expert, wt.nb_expert);
            nb_read += wt.nb_expert;
        }
        for (const auto & wt : sl.scales) {
            if (!ok) {
                break;
            }
            const uint8_t * data = llama_moe_stream_pread(*files[wt.file_idx], staging, wt.nb_expert, wt.offs + (size_t) w.expert*wt.nb_expert, use_direct_io);
            if (data == nullptr) {
                ok = false;
                break;
            }
            ggml_backend_tensor_set(wt.cache, data, (size_t) w.slot*wt.nb_expert, wt.nb_expert);
        }

        const int64_t t_read1 = ggml_time_us();
        lk.lock();

        stats.bytes_read += (int64_t) nb_read;
        stats.t_read_us  += t_read1 - t_read0;
        if (--n_reading == 0) {
            stats.t_io_wall_us += t_read1 - t_reading_from;
        }

        sl.slot_claimed[w.slot] = 0;
        if (!ok && sl.slot_origin[w.slot] != llama_moe_stream_layer::demand) {
            // A failed speculative read can be fetched again on first use.
            sl.expert_slot.erase(w.expert);
            sl.slot_expert[w.slot] = -1;
            sl.slot_state[w.slot] = LLAMA_MOE_STREAM_SLOT_EMPTY;
        } else if (!ok && speculative) {
            // Demand arrived during the failed read. Retry once as a demand load.
            q_demand.push_front(w);
            cv_work.notify_one();
        } else if (!ok) {
            load_failed = true;
        } else {
            sl.slot_state[w.slot] = LLAMA_MOE_STREAM_SLOT_RESIDENT;
        }
        cv_done.notify_all();
    }
    lk.unlock();

    moe_aligned_free(staging);
}

// least valuable evictable slot: empty first, then coldest resident (min route hotness, oldest use
// as tiebreak); LOADING and keep slots are never candidates. returns -1 when no candidate exists
int32_t llama_moe_stream::pick_victim_locked(llama_moe_stream_layer & sl, const uint8_t * keep) const {
    int32_t v = -1;

    for (uint32_t s = 0; s < sl.n_slots; s++) {
        if ((keep && keep[s]) || sl.slot_pinned[s] || sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
            continue;
        }
        if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_EMPTY) {
            return s;
        }
        if (v < 0) {
            v = s;
            continue;
        }
        const uint32_t hs = sl.route_hotness[sl.slot_expert[s]];
        const uint32_t hv = sl.route_hotness[sl.slot_expert[v]];
        if (hs < hv || (hs == hv && sl.slot_last_use[s] < sl.slot_last_use[v])) {
            v = s;
        }
    }

    return v;
}

// bind expert -> slot and mark it LOADING: evict the slot's prior occupant, bump slot_gen (so any
// in-flight load for the old occupant is recognized as stale), and update the expert_slot index
void llama_moe_stream::reserve_slot_locked(llama_moe_stream_layer & sl, int32_t expert, int32_t slot) {
    if (sl.slot_expert[slot] >= 0) {
        if (debug) {
            LLAMA_LOG_DEBUG("%s: layer %d: evict expert %d from slot %d\n", __func__, sl.il, sl.slot_expert[slot], slot);
        }
        sl.expert_slot.erase(sl.slot_expert[slot]);
    }

    sl.slot_origin[slot] = llama_moe_stream_layer::demand;
    sl.slot_expert[slot] = expert;
    sl.slot_state[slot]  = LLAMA_MOE_STREAM_SLOT_LOADING;
    sl.slot_gen[slot]++;
    sl.slot_last_use[slot] = ++sl.use_counter;
    sl.expert_slot[expert] = slot;
}

uint32_t llama_moe_stream::min_dynamic_slots() const {
    uint32_t res = 0;
    for (const auto & sl : layers) {
        if (sl) {
            res = res == 0 ? sl->n_dynamic() : std::min(res, sl->n_dynamic());
        }
    }
    return res == 0 ? n_slots : res;
}

void llama_moe_stream::load_pinned() {
    if (pool_pinned.empty()) {
        return;
    }
    const int64_t t0 = ggml_time_us();

    std::unique_lock<std::mutex> lk(mtx);
    start_workers_locked();

    size_t n_pin = 0, nb_pin = 0;
    for (auto & sl : layers) {
        if (!sl) {
            continue;
        }
        const auto & pin = pool_pinned[sl->il];
        GGML_ASSERT(pin.size() == sl->n_pinned);
        for (uint32_t s = 0; s < sl->n_pinned; s++) {
            reserve_slot_locked(*sl, pin[s], (int32_t) s);
            sl->slot_pinned[s] = 1;
            sl->seen[pin[s]]   = 1;
            q_demand.push_back({ sl.get(), pin[s], (int32_t) s, sl->slot_gen[s] });
            n_pin++;
            for (const auto & wt : sl->weights) {
                nb_pin += wt.nb_expert;
            }
        }
    }
    cv_work.notify_all();

    cv_done.wait(lk, [&]{
        if (load_failed) {
            return true;
        }
        for (const auto & sl : layers) {
            if (!sl) {
                continue;
            }
            for (uint32_t s = 0; s < sl->n_pinned; s++) {
                if (sl->slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT) {
                    return false;
                }
            }
        }
        return true;
    });
    if (load_failed) {
        throw std::runtime_error("MoE expert pool: reading the permanent experts failed (I/O error)");
    }
    stats.n_reads = 0; // count only the reads made while serving

    LLAMA_LOG_INFO("%s: loaded %zu permanent experts (%.2f MiB) in %.2f s\n",
            __func__, n_pin, nb_pin/1024.0/1024.0, (ggml_time_us() - t0)/1e6);
}

// Permanent + dynamic pool plan. Profile format (text):
//   localcode-expert-profile 1
//   <n_layer> <n_expert>
//   <layer> <count of expert 0> ... <count of expert n_expert-1>     (one line per layer, any order)
// Counts are how often the router picked each expert on calibration traffic (decode tokens). Every
// streamed layer first gets MOE_STREAM_POOL_DYNAMIC x n_expert_used dynamic slots; the rest of the
// budget goes to permanent experts in order of (share of their layer's routing) / (bytes per expert)
// across all layers, so a layer whose routing is concentrated keeps more of its experts.
static const uint32_t MOE_STREAM_POOL_DYNAMIC = 4;

bool llama_moe_stream_plan_pool(const char * path, const std::vector<size_t> & layer_bytes, uint32_t n_expert,
        uint32_t n_expert_used, uint64_t budget, std::vector<uint32_t> & slots, std::vector<std::vector<int32_t>> & pinned) {
    const uint32_t n_layer = (uint32_t) layer_bytes.size();

    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        LLAMA_LOG_WARN("%s: cannot open expert profile %s -- uniform expert cache\n", __func__, path);
        return false;
    }
    std::vector<std::vector<double>> counts(n_layer, std::vector<double>(n_expert, 0.0));
    char magic[64] = {0};
    int version = 0;
    unsigned p_layer = 0, p_expert = 0;
    bool ok = fscanf(f, "%63s %d %u %u", magic, &version, &p_layer, &p_expert) == 4 &&
              strcmp(magic, "localcode-expert-profile") == 0 && version == 1 &&
              p_layer == n_layer && p_expert == n_expert;
    for (uint32_t i = 0; ok && i < n_layer; i++) {
        unsigned il = 0;
        ok = fscanf(f, "%u", &il) == 1 && il < n_layer;
        for (uint32_t e = 0; ok && e < n_expert; e++) {
            double c = 0;
            ok = fscanf(f, "%lf", &c) == 1 && c >= 0;
            if (ok) {
                counts[il][e] = c;
            }
        }
    }
    fclose(f);
    if (!ok) {
        LLAMA_LOG_WARN("%s: expert profile %s does not match this model (%u layers, %u experts) -- uniform expert cache\n",
                __func__, path, n_layer, n_expert);
        return false;
    }

    const uint32_t n_dyn = std::min(MOE_STREAM_POOL_DYNAMIC*n_expert_used, n_expert - 1);
    uint64_t base = 0;
    for (uint32_t il = 0; il < n_layer; il++) {
        base += (uint64_t) n_dyn*layer_bytes[il];
    }
    if (base > budget) {
        LLAMA_LOG_WARN("%s: budget %.2f MiB is below the dynamic pools (%.2f MiB) -- uniform expert cache\n",
                __func__, budget/1024.0/1024.0, base/1024.0/1024.0);
        return false;
    }
    uint64_t left = budget - base;

    struct cand { double value; uint32_t il; int32_t e; };
    std::vector<cand> cands;
    for (uint32_t il = 0; il < n_layer; il++) {
        if (layer_bytes[il] == 0) {
            continue;
        }
        double total = 0;
        for (double c : counts[il]) {
            total += c;
        }
        for (uint32_t e = 0; e < n_expert; e++) {
            const double share = total > 0 ? counts[il][e]/total : 0.0;
            cands.push_back({ share/(double) layer_bytes[il], il, (int32_t) e });
        }
    }
    std::stable_sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) { return a.value > b.value; });

    slots.assign(n_layer, 0);
    pinned.assign(n_layer, {});
    for (const auto & c : cands) {
        auto & pin = pinned[c.il];
        if (pin.size() + n_dyn + 1 >= n_expert || layer_bytes[c.il] > left) {
            continue;
        }
        pin.push_back(c.e);
        left -= layer_bytes[c.il];
    }
    for (uint32_t il = 0; il < n_layer; il++) {
        slots[il] = layer_bytes[il] == 0 ? 0 : (uint32_t) pinned[il].size() + n_dyn;
    }
    return true;
}

size_t llama_moe_stream::size_bufs() const {
    size_t size = 0;
    for (const auto & buf : bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }
    return size;
}

void llama_moe_stream::print_stats() const {
    std::lock_guard<std::mutex> lock(mtx);

    const int64_t n_touched = stats.n_hit + stats.n_miss + stats.n_waiting;
    LLAMA_LOG_INFO("%s: moe stream: remap calls = %" PRId64 ", expert hits = %" PRId64 ", misses = %" PRId64 " (%" PRId64 " cold), hit rate = %.2f%%\n",
            __func__, stats.n_calls, stats.n_hit, stats.n_miss, stats.n_miss_cold,
            n_touched > 0 ? 100.0*stats.n_hit/n_touched : 0.0);
    LLAMA_LOG_INFO("%s: moe stream: in-flight hits = %" PRId64 ", expert reads = %" PRId64 "\n",
            __func__, stats.n_waiting, stats.n_reads);
    LLAMA_LOG_INFO("%s: moe stream: single-pass load stall = %.2f ms total (%.3f ms per single-pass call)\n",
            __func__, stats.t_stall_us/1000.0, stats.n_single > 0 ? stats.t_stall_us/1000.0/stats.n_single : 0.0);
    LLAMA_LOG_INFO("%s: moe stream: read %.1f MiB, %.1f ms reading summed over %d I/O threads, %.1f ms with a read in flight (%.1f MiB/s)\n",
            __func__, stats.bytes_read/1048576.0, stats.t_read_us/1000.0, n_io_threads, stats.t_io_wall_us/1000.0,
            stats.t_io_wall_us > 0 ? stats.bytes_read/1048576.0/(stats.t_io_wall_us/1e6) : 0.0);
    if (stats.n_early > 0) {
        LLAMA_LOG_INFO("%s: moe stream: early issues = %" PRId64 " (%" PRId64 " late), loads queued early = %" PRId64 ", still loading at the expert GEMMs = %" PRId64 "\n",
                __func__, stats.n_early, stats.n_early_late, stats.n_early_loads, stats.n_early_pending);
    }
    if (stats.n_wave_calls > 0) {
        LLAMA_LOG_INFO("%s: moe stream: waves = %" PRId64 " (%" PRId64 " non-empty), preloads issued = %" PRId64 " (ready on arrival = %" PRId64 "), lookahead prefetches = %" PRId64 ", wave stall = %.2f ms\n",
                __func__, stats.n_wave_calls, stats.n_waves_run, stats.n_preload_issued, stats.n_preload_ready, stats.n_prefetch, stats.t_stall_wave_us/1000.0);
    }
}

// the first half of a single-pass remap (under mgr->mtx): reserve cache slots for the experts in ids that are not
// resident and queue their demand loads, in deterministic order. sl->demand_slots lists the slots to wait on;
// returns the number of them that are not resident yet
static int64_t llama_moe_stream_reserve_locked(llama_moe_stream * mgr, llama_moe_stream_layer * sl,
        std::unique_lock<std::mutex> & lk, const int32_t * ids, int64_t n) {
    if (mgr->load_failed) {
        GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
    }

    mgr->stats.n_calls++;
    mgr->start_workers_locked();

    // distinct experts touched by this ubatch, in first-use order
    sl->touched.assign(sl->n_expert, 0);
    sl->uniq.clear();
    for (int64_t i = 0; i < n; i++) {
        const int32_t e = ids[i];
        GGML_ASSERT(e >= 0 && (uint32_t) e < sl->n_expert);
        if (!sl->touched[e]) {
            sl->touched[e] = 1;
            sl->uniq.push_back(e);
        }
    }

    // permanent experts are always resident; the others must fit the dynamic slots at once
    size_t n_unpinned = 0;
    for (const int32_t e : sl->uniq) {
        n_unpinned += !sl->is_pinned(e);
    }
    if (n_unpinned > sl->n_dynamic()) {
        GGML_ABORT("MoE expert streaming: layer %d needs %zu distinct experts but the cache has only %u dynamic slots; "
                   "increase --moe-stream-cache or reduce the ubatch size (-ub)",
                sl->il, n_unpinned, sl->n_dynamic());
    }

    mgr->stats.n_single++;
    mgr->update_routes_locked(*sl);

    // classify the touched experts; reserve and enqueue demand loads in deterministic order
    std::fill(sl->keep.begin(), sl->keep.end(), 0);
    sl->demand_slots.clear();
    for (const int32_t e : sl->uniq) {
        const auto it = sl->expert_slot.find(e);
        if (it != sl->expert_slot.end()) {
            sl->keep[it->second] = 1;
        }
    }

    int64_t n_loading = 0;
    for (const int32_t e : sl->uniq) {
        const auto it = sl->expert_slot.find(e);
        if (it != sl->expert_slot.end()) {
            const int32_t s = it->second;
            sl->slot_origin[s] = llama_moe_stream_layer::demand;
            if (sl->slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
                mgr->stats.n_waiting++;
                mgr->q_demand.push_back({ sl, e, s, sl->slot_gen[s] });
                mgr->cv_work.notify_one();
                n_loading++;
            } else {
                mgr->stats.n_hit++;
            }
            sl->keep[s] = 1;
            sl->demand_slots.push_back(s);
        } else {
            int32_t v;
            while ((v = mgr->pick_victim_locked(*sl, sl->keep.data())) < 0) {
                // every allowed slot is loading; wait for a commit and retry
                const int64_t start = ggml_time_us();
                mgr->cv_done.wait(lk);
                mgr->stats.t_stall_us += ggml_time_us() - start;
                if (mgr->load_failed) {
                    GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
                }
            }
            if (!sl->seen[e]) {
                mgr->stats.n_miss_cold++;
            }
            mgr->reserve_slot_locked(*sl, e, v);
            mgr->q_demand.push_back({ sl, e, v, sl->slot_gen[v] });
            mgr->cv_work.notify_one();
            mgr->stats.n_miss++;
            n_loading++;
            sl->keep[v] = 1;
            sl->demand_slots.push_back(v);
        }
        sl->seen[e] = 1;
    }

    return n_loading;
}

// the second half: wait until every slot of sl->demand_slots is resident, then rewrite each id to its cache slot
static void llama_moe_stream_finish_locked(llama_moe_stream * mgr, llama_moe_stream_layer * sl,
        std::unique_lock<std::mutex> & lk, const int32_t * ids, int32_t * out, int64_t n, bool wait) {
    if (wait) {
        const int64_t t0 = ggml_time_us();
        mgr->cv_done.wait(lk, [&]{
            if (mgr->load_failed) {
                return true;
            }
            for (const int32_t s : sl->demand_slots) {
                if (sl->slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT) {
                    return false;
                }
            }
            return true;
        });
        if (mgr->load_failed) {
            GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
        }
        mgr->stats.t_stall_us += ggml_time_us() - t0;
    }

    for (int64_t i = 0; i < n; i++) {
        const int32_t s = sl->expert_slot.at(ids[i]);
        sl->slot_last_use[s] = ++sl->use_counter;
        out[i] = s;
    }
}

// custom-op callback (single-threaded on ith 0): given the router's expert ids, ensure every touched
// expert is resident - reserving cache slots and demand-loading misses, stalling until they commit -
// then rewrite each id to its cache slot. this only relabels ids, so the same experts are computed
// in the same order; the result matches a non-streamed run (bit-exact when both paths use the same
// kernels, as on CUDA; a CPU build that repacks the non-streamed weights can differ in the last bits).
void llama_moe_stream_remap(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * sl  = (llama_moe_stream_layer *) userdata;
    auto * mgr = sl->mgr;

    GGML_ASSERT(a->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_are_same_shape(a, dst));

    const int64_t n = ggml_nelements(a);

    const int32_t * ids = (const int32_t *) a->data;
          int32_t * out = (int32_t *) dst->data;

    std::unique_lock<std::mutex> lk(mgr->mtx);

    const bool waited = llama_moe_stream_reserve_locked(mgr, sl, lk, ids, n) > 0;
    llama_moe_stream_finish_locked(mgr, sl, lk, ids, out, n, waited);
}

// early issue (LocalCode): llama_moe_stream_remap's reservation and reads, without the wait. the slots it reserves
// are this layer's own and nothing else reserves on this layer before its llama_moe_stream_wait runs, so the slot
// ids the wait writes are the ones a plain remap would have written at the same point
void llama_moe_stream_issue(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    GGML_UNUSED(dst);
    if (ith != 0) {
        return;
    }

    auto * sl  = (llama_moe_stream_layer *) userdata;
    auto * mgr = sl->mgr;

    GGML_ASSERT(a->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(a));

    std::unique_lock<std::mutex> lk(mgr->mtx);

    if (sl->n_issue_seq < sl->n_wait_seq) {
        sl->n_issue_seq++; // its wait already ran and issued the reads itself
        return;
    }
    sl->n_issue_seq++;

    mgr->stats.n_early++;
    mgr->stats.n_early_loads += llama_moe_stream_reserve_locked(mgr, sl, lk, (const int32_t *) a->data, ggml_nelements(a));
}

void llama_moe_stream_wait(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * sl  = (llama_moe_stream_layer *) userdata;
    auto * mgr = sl->mgr;

    const ggml_tensor * a = dst->src[0]; // the router's ids, as the issue read them
    GGML_ASSERT(a->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(a) == ggml_nelements(dst));

    const int64_t n = ggml_nelements(a);

    const int32_t * ids = (const int32_t *) a->data;
          int32_t * out = (int32_t *) dst->data;

    std::unique_lock<std::mutex> lk(mgr->mtx);

    sl->n_wait_seq++;
    if (sl->n_issue_seq < sl->n_wait_seq) {
        // the issue has not run yet (host callbacks out of order): do its work here, it will skip itself
        mgr->stats.n_early_late++;
        llama_moe_stream_reserve_locked(mgr, sl, lk, ids, n);
    }

    int64_t n_pending = 0;
    for (const int32_t s : sl->demand_slots) {
        n_pending += sl->slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT;
    }
    mgr->stats.n_early_pending += n_pending;

    llama_moe_stream_finish_locked(mgr, sl, lk, ids, out, n, n_pending > 0);
}

// stable per-wave userdata; grows lazily and records the per-wave expert capacity (set at build)
llama_moe_stream_wave * llama_moe_stream_layer::wave_userdata(int32_t wave, uint32_t capacity) {
    GGML_ASSERT(capacity >= 1 && capacity <= n_slots);
    plan_capacity = capacity;
    while ((size_t) wave >= wave_ud.size()) {
        auto ud = std::make_unique<llama_moe_stream_wave>();
        ud->sl   = this;
        ud->wave = (int32_t) wave_ud.size();
        wave_ud.push_back(std::move(ud));
    }
    return wave_ud[wave].get();
}

void llama_moe_stream::update_routes_locked(llama_moe_stream_layer & sl) {
    // route hotness for eviction; halved periodically so a formerly-hot expert ages out
    for (const int32_t e : sl.uniq) {
        sat_inc(sl.route_hotness[e]);
    }
    if (hot_decay_interval > 0 && stats.n_calls % hot_decay_interval == 0) {
        for (auto & sl2 : layers) {
            if (sl2) {
                for (auto & h : sl2->route_hotness) {
                    h >>= 1;
                }
            }
        }
    }
}

void llama_moe_stream::plan_waves_locked(llama_moe_stream_layer & sl, const int32_t * ids, int64_t n) {
    stats.n_calls++;
    start_workers_locked();

    sl.touched.assign(sl.n_expert, 0);
    sl.uniq.clear();
    for (int64_t i = 0; i < n; i++) {
        const int32_t e = ids[i];
        GGML_ASSERT(e >= 0 && (uint32_t) e < sl.n_expert);
        if (!sl.touched[e]) {
            sl.touched[e] = 1;
            sl.uniq.push_back(e);
        }
    }

    update_routes_locked(sl);

    // permanent experts are resident for good: they all run in wave 0, outside the wave capacity
    sl.expert_wave.assign(sl.n_expert, -1);
    sl.plan_n_touched = (uint32_t) sl.uniq.size();
    sl.plan_n_pinned  = 0;
    if (sl.n_pinned > 0) {
        for (const int32_t e : sl.uniq) {
            if (sl.is_pinned(e)) {
                sl.expert_wave[e] = 0;
                sl.plan_n_pinned++;
            }
        }
        sl.uniq.erase(std::remove_if(sl.uniq.begin(), sl.uniq.end(), [&](int32_t e) { return sl.is_pinned(e); }), sl.uniq.end());
    }

    // order the waves resident-first: the experts already in the cache run in the first waves (no
    //   stall), the misses in the last ones, so their loads overlap the earlier waves' compute and
    //   evict experts this ubatch has already consumed. stable, so the order is deterministic
    std::stable_partition(sl.uniq.begin(), sl.uniq.end(), [&](int32_t e) {
        const auto it = sl.expert_slot.find(e);
        return it != sl.expert_slot.end() && sl.slot_state[it->second] == LLAMA_MOE_STREAM_SLOT_RESIDENT;
    });

    GGML_ASSERT(sl.plan_capacity > 0);
    for (size_t i = 0; i < sl.uniq.size(); i++) {
        sl.expert_wave[sl.uniq[i]] = (int32_t) (i/sl.plan_capacity);
    }
    sl.plan_n_waves   = std::max<uint32_t>(1, (uint32_t) ((sl.uniq.size() + sl.plan_capacity - 1)/sl.plan_capacity));
    sl.plan_next_wave = 0;
}

// lookahead for multi-pass prefill: while layer il computes, fill the EMPTY cache slots of the next
// MOE_STREAM_PREFETCH_LAYERS streamed layers. a prefill ubatch that needs waves touches (nearly) every
// expert of every layer, so whatever lands in an empty slot is used by that layer's waves; slots that
// already hold an expert are never evicted here, so a warm cache is left alone (no-op). the loads go
// to a low-priority queue the workers serve only when no demand load is waiting
static const int32_t MOE_STREAM_PREFETCH_LAYERS = 4;

void llama_moe_stream::prefetch_ahead_locked(int32_t il) {
    int32_t n_layers = 0;
    for (size_t jl = (size_t) il + 1; jl < layers.size() && n_layers < MOE_STREAM_PREFETCH_LAYERS; jl++) {
        llama_moe_stream_layer * nl = layers[jl].get();
        if (!nl) {
            continue;
        }
        n_layers++;

        std::vector<int32_t> empty;
        for (uint32_t s = 0; s < nl->n_slots; s++) {
            if (nl->slot_state[s] == LLAMA_MOE_STREAM_SLOT_EMPTY) {
                empty.push_back((int32_t) s);
            }
        }
        if (empty.empty()) {
            continue;
        }

        // candidates: experts not in the cache, hottest first (ties by id, deterministic)
        std::vector<int32_t> cand;
        for (uint32_t e = 0; e < nl->n_expert; e++) {
            if (nl->expert_slot.find((int32_t) e) == nl->expert_slot.end()) {
                cand.push_back((int32_t) e);
            }
        }
        std::stable_sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
            return nl->route_hotness[a] > nl->route_hotness[b];
        });

        const size_t n = std::min(empty.size(), cand.size());
        for (size_t i = 0; i < n; i++) {
            reserve_slot_locked(*nl, cand[i], empty[i]);
            nl->slot_origin[empty[i]] = llama_moe_stream_layer::lookahead;
            q_prefetch.push_back({ nl, cand[i], empty[i], nl->slot_gen[empty[i]] });
            stats.n_prefetch++;
        }
        cv_work.notify_all();
    }
}

// make wave w's expert slice (uniq[w*cap .. +count)) resident, waiting for its loads, and best-effort
// preload the next wave so its loads overlap this wave's compute. leaves sl.demand_slots = this wave's slots
void llama_moe_stream::stage_wave_locked(std::unique_lock<std::mutex> & lk, llama_moe_stream_layer & sl, int32_t w) {
    const size_t first = (size_t) w*sl.plan_capacity;
    const size_t count = first < sl.uniq.size() ? std::min<size_t>(sl.plan_capacity, sl.uniq.size() - first) : 0;

    std::fill(sl.keep.begin(), sl.keep.end(), 0);
    sl.demand_slots.clear();

    // protect the next wave's already-resident experts so this wave's victims do not evict them
    const size_t nfirst = first + sl.plan_capacity;
    const size_t ncount = nfirst < sl.uniq.size() ? std::min<size_t>(sl.plan_capacity, sl.uniq.size() - nfirst) : 0;
    for (size_t i = nfirst; i < nfirst + ncount; i++) {
        const auto it = sl.expert_slot.find(sl.uniq[i]);
        if (it != sl.expert_slot.end()) {
            sl.keep[it->second] = 1;
        }
    }

    // reserve and demand-load this wave's experts (per-expert, same path as the decode remap)
    bool waited = false;
    if (w == 0) {
        stats.n_hit += sl.plan_n_pinned; // permanent experts, resident since load
    }
    if (count > 0) {
        stats.n_waves_run++;
        for (size_t i = first; i < first + count; i++) {
            const int32_t e  = sl.uniq[i];
            const auto    it = sl.expert_slot.find(e);
            if (it != sl.expert_slot.end()) {
                // already in the cache (resident, or still loading from the previous wave's preload)
                const int32_t s = it->second;
                if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
                    stats.n_waiting++;
                    q_demand.push_back({ &sl, e, s, sl.slot_gen[s] }); // promote to demand, wait for it
                    cv_work.notify_one();
                    waited = true;
                } else {
                    stats.n_hit++;
                    if (sl.slot_origin[s] == llama_moe_stream_layer::preload) {
                        stats.n_preload_ready++;
                    }
                }
                sl.slot_origin[s] = llama_moe_stream_layer::demand;
                sl.keep[s] = 1;
                sl.demand_slots.push_back(s);
            } else {
                // miss: evict a non-kept slot and queue the load
                int32_t v;
                while ((v = pick_victim_locked(sl, sl.keep.data())) < 0) {
                    const int64_t start = ggml_time_us();
                    cv_done.wait(lk);
                    stats.t_stall_wave_us += ggml_time_us() - start;
                    if (load_failed) {
                        GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
                    }
                }
                if (!sl.seen[e]) {
                    stats.n_miss_cold++;
                }
                reserve_slot_locked(sl, e, v);
                q_demand.push_back({ &sl, e, v, sl.slot_gen[v] });
                cv_work.notify_one();
                stats.n_miss++;
                waited = true;
                sl.keep[v] = 1;
                sl.demand_slots.push_back(v);
            }
            sl.seen[e] = 1;
        }
    }

    // best-effort preload of the next wave so its loads overlap this wave's compute; never waits,
    //   whatever cannot be reserved now simply becomes the next wave's demand load
    if (std::getenv("LLAMA_MOE_STREAM_NO_PRELOAD") == nullptr) {
        for (size_t i = nfirst; i < nfirst + ncount; i++) {
            const int32_t e = sl.uniq[i];
            if (sl.expert_slot.find(e) != sl.expert_slot.end()) {
                continue;
            }
            const int32_t v = pick_victim_locked(sl, sl.keep.data());
            if (v < 0) {
                continue;
            }
            reserve_slot_locked(sl, e, v);
            sl.slot_origin[v] = llama_moe_stream_layer::preload;
            sl.keep[v] = 1;
            q_demand.push_back({ &sl, e, v, sl.slot_gen[v] });
            cv_work.notify_one();
            stats.n_preload_issued++;
        }
    }

    if (waited) {
        const int64_t t0 = ggml_time_us();
        cv_done.wait(lk, [&]{
            if (load_failed) {
                return true;
            }
            for (const int32_t s : sl.demand_slots) {
                if (sl.slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT) {
                    return false;
                }
            }
            return true;
        });
        if (load_failed) {
            GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
        }
        stats.t_stall_wave_us += ggml_time_us() - t0;
    }
}

// write out[i] = the cache slot the GEMM should index for each (token, expert) pair of wave w: pairs whose
// expert is in this wave get its real (resident) slot, the rest get -1, which mul_mat_id skips
void llama_moe_stream::emit_wave_slots(llama_moe_stream_layer & sl, const int32_t * ids, int32_t * out, int32_t w, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        const int32_t e = ids[i];
        GGML_ASSERT(sl.expert_wave[e] >= 0);
        if (sl.expert_wave[e] == w) {
            const int32_t s = sl.expert_slot.at(e);
            GGML_ASSERT(sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_RESIDENT);
            sl.slot_last_use[s] = ++sl.use_counter;
            out[i] = s;
        } else {
            out[i] = -1;
        }
    }
}

// Custom-op callback for one pass of multi-pass prefill. When a ubatch touches more experts than the
// cache holds, build_moe_ffn runs the expert GEMMs in several waves; this runs once per wave (single-
// threaded on ith 0), in wave order. For wave w it makes that wave's expert slice resident (preloading
// the next wave), then writes the slot ids the GEMM indexes - see plan_waves_locked / stage_wave_locked
// / emit_wave_slots. The router's expert choice is untouched, so the output matches a non-streamed run.
void llama_moe_stream_wave_ids(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * ud  = (llama_moe_stream_wave *) userdata;
    auto * sl  = ud->sl;
    auto * mgr = sl->mgr;

    const int32_t w = ud->wave;

    const ggml_tensor * a = dst->src[0]; // contiguous selected ids
    GGML_ASSERT(a->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(a));
    GGML_ASSERT(dst->data != a->data); // the emit must not clobber the ids other waves read

    const int64_t   n   = ggml_nelements(a);
    const int32_t * ids = (const int32_t *) a->data;
          int32_t * out = (int32_t *) dst->data;

    std::unique_lock<std::mutex> lk(mgr->mtx);

    if (mgr->load_failed) {
        GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
    }

    mgr->stats.n_wave_calls++;

    if (w == 0) {
        mgr->plan_waves_locked(*sl, ids, n);
        // Avoid speculative full-layer reads on sparse microbatches.
        if (sl->plan_n_touched * 10 >= sl->n_expert * 9) {
            mgr->prefetch_ahead_locked(sl->il);
        }
    }
    GGML_ASSERT(sl->plan_next_wave == w); // waves must run in order (enforced by the graph ordering token)

    mgr->stage_wave_locked(lk, *sl, w); // make this wave resident, preload the next
    sl->plan_next_wave = w + 1;

    mgr->emit_wave_slots(*sl, ids, out, w, n);
}
