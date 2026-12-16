#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

void server_prompt_cache::evict_front() {
    if (on_evict) {
        on_evict(std::move(states.front()));
    }
    states.pop_front();
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    last_too_big = false;

    // a state on disk that holds it is enough, the tier keeps it across restarts
    if (disk.enabled() && lora_get_enabled_ids(prompt.lora).empty() && disk.contains(prompt.tokens)) {
        SRV_TRC("%s", " - prompt is already in the disk cache, skipping\n");
        return nullptr;
    }

    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    if (ram_off) {
        last_too_big = true;
        return nullptr;
    }

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        last_too_big = true;
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            evict_front();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    if (find_better(prompt, tokens_new, lora_new, lcp) != states.cend()) {
        return true;
    }

    if (!disk.enabled() || !lora_get_enabled_ids(lora_new).empty()) {
        return false;
    }

    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);
    const int lcp_base  = is_empty ? 0 : (int) prompt.tokens.get_common_prefix(tokens_new);

    return disk.find_better(lcp_base, tokens_new, lcp) != disk.entries.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;

    const auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best);

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            evict_front();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            evict_front();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_prompt_disk_cache
//

static constexpr uint32_t DISK_STATE_MAGIC = 0x67677371u; // LLAMA_STATE_SEQ_MAGIC, 'ggsq'
static const char * const DISK_STATE_EXT = ".state";

size_t server_prompt_disk_cache::size() const {
    size_t res = 0;
    for (const auto & e : entries) {
        res += e.size;
    }
    return res;
}

static uint64_t disk_free_bytes(const std::string & dir) {
    std::error_code ec;
    const auto info = std::filesystem::space(dir, ec);
    return ec ? 0 : (uint64_t) info.available;
}

static void disk_remove_file(const std::string & path) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// the tokens at the head of a state file, false if it is not a complete header
static bool disk_read_tokens(const std::string & path, size_t file_size, llama_tokens & packed) {
    std::ifstream ifs(path, std::ios::binary);
    uint32_t head[3] = { 0, 0, 0 };
    if (!ifs.read((char *) head, sizeof(head))) {
        return false;
    }
    if (head[0] != DISK_STATE_MAGIC || head[1] != LLAMA_STATE_SEQ_VERSION) {
        return false;
    }
    const uint64_t n = head[2];
    if (n == 0 || sizeof(head) + n*sizeof(llama_token) >= file_size) {
        return false; // no tokens, or no state after them
    }
    packed.resize(n);
    return (bool) ifs.read((char *) packed.data(), n*sizeof(llama_token));
}

static constexpr uint32_t DISK_FOOTER_MAGIC = 0x4350434cu; // "LCPC"

bool server_prompt_disk_cache::seal(const std::string & path) {
    std::error_code ec;
    const uint64_t n = std::filesystem::file_size(path, ec);
    if (ec) {
        return false;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::app);
    ofs.write((const char *) &DISK_FOOTER_MAGIC, sizeof(DISK_FOOTER_MAGIC));
    ofs.write((const char *) &n, sizeof(n));
    ofs.flush();
    return (bool) ofs;
}

bool server_prompt_disk_cache::sealed(const std::string & path) {
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(path, ec);
    const uint64_t n_footer = sizeof(uint32_t) + sizeof(uint64_t);
    if (ec || size < n_footer) {
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    uint32_t magic = 0;
    uint64_t n = 0;
    if (!ifs.seekg(size - n_footer) || !ifs.read((char *) &magic, sizeof(magic)) || !ifs.read((char *) &n, sizeof(n))) {
        return false;
    }
    return magic == DISK_FOOTER_MAGIC && n == size - n_footer;
}

void server_prompt_disk_cache::scan(bool has_mtmd) {
    entries.clear();
    if (dir.empty()) {
        return;
    }

    struct found {
        std::filesystem::file_time_type t;
        server_prompt_disk_entry entry;
    };
    std::vector<found> files;

    std::error_code ec;
    for (const auto & it : std::filesystem::directory_iterator(dir, ec)) {
        if (!it.is_regular_file(ec)) {
            continue;
        }
        const std::string path = it.path().string();
        if (it.path().extension() != DISK_STATE_EXT) {
            if (it.path().extension() == ".tmp") {
                disk_remove_file(path); // a write that did not finish
            }
            continue;
        }
        const size_t file_size = (size_t) it.file_size(ec);
        llama_tokens packed;
        bool ok = !ec && sealed(path) && disk_read_tokens(path, file_size, packed);
        server_tokens tokens;
        if (ok) {
            try {
                tokens = server_tokens::deserialize(packed, has_mtmd);
            } catch (const std::exception &) {
                ok = false;
            }
        }
        if (!ok || tokens.empty()) {
            SRV_WRN("prompt disk cache: deleting unreadable state file %s\n", path.c_str());
            disk_remove_file(path);
            continue;
        }
        files.push_back({ it.last_write_time(ec), { path, std::move(tokens), file_size } });
    }

    std::sort(files.begin(), files.end(), [](const found & a, const found & b) { return a.t < b.t; });
    for (auto & f : files) {
        entries.push_back(std::move(f.entry));
    }

    // the limit or the free space may be smaller than at the last run
    reserve(0);

    SRV_INF("prompt disk cache: %zu state(s), %.1f MiB in %s (limit %.1f MiB, keeps %.1f MiB free)\n",
            entries.size(), size() / (1024.0*1024.0), dir.c_str(), limit_size / (1024.0*1024.0), keep_free / (1024.0*1024.0));
}

bool server_prompt_disk_cache::reserve(size_t n_bytes) {
    if (!enabled() || n_bytes > limit_size) {
        return false;
    }
    const auto available = [&]() { return free_space ? free_space() : disk_free_bytes(dir); };
    size_t cur = size();
    uint64_t avail = available();
    // Do not evict other chats for a write that cannot fit even after reclaiming every file.
    if (n_bytes) {
        const uint64_t deficit = avail < keep_free ? keep_free - avail : 0;
        const uint64_t room = avail > keep_free ? avail - keep_free : 0;
        const uint64_t extra = n_bytes > room ? n_bytes - room : 0;
        if (deficit > cur || extra > cur - deficit) {
            return false;
        }
    }
    while (cur > limit_size - n_bytes || (n_bytes && (avail < keep_free || avail - keep_free < n_bytes))) {
        if (entries.empty()) {
            return false;
        }
        const auto & e = entries.front();
        std::error_code ec;
        std::filesystem::remove(e.path, ec);
        if (ec) {
            return false;
        }
        cur -= e.size;
        entries.pop_front();
        // APFS snapshots, open handles and concurrent writers can keep deleted space unavailable.
        avail = available();
    }
    return true;
}

std::string server_prompt_disk_cache::new_path() {
    static std::atomic<uint64_t> counter { 0 };
    char name[64];
    snprintf(name, sizeof(name), "%016llx-%llu", (unsigned long long) ggml_time_us(), (unsigned long long) counter++);
    return (std::filesystem::path(dir) / (std::string(name) + DISK_STATE_EXT)).string();
}

void server_prompt_disk_cache::add(const std::string & path, server_tokens && tokens) {
    std::error_code ec;
    const size_t file_size = (size_t) std::filesystem::file_size(path, ec);
    if (ec) {
        return;
    }
    // an entry whose tokens are a prefix of the new one is obsolete: the new state continues it
    for (auto it = entries.begin(); it != entries.end();) {
        if (it->path != path && it->tokens.size() <= tokens.size() && tokens.get_common_prefix(it->tokens) == it->tokens.size()) {
            disk_remove_file(it->path);
            it = entries.erase(it);
        } else {
            ++it;
        }
    }
    entries.push_back({ path, std::move(tokens), file_size });
    reserve(0);
}

bool server_prompt_disk_cache::contains(const server_tokens & tokens) const {
    if (tokens.empty()) {
        return true;
    }
    for (const auto & e : entries) {
        if (e.tokens.size() >= tokens.size() && e.tokens.get_common_prefix(tokens) == tokens.size()) {
            return true;
        }
    }
    return false;
}

std::list<server_prompt_disk_entry>::const_iterator server_prompt_disk_cache::find_better(int lcp_base, const server_tokens & tokens_new, int & lcp) const {
    auto it_best = entries.cend();
    int lcp_best = lcp_base;
    for (auto it = entries.cbegin(); it != entries.cend(); ++it) {
        const int lcp_cur = (int) it->tokens.get_common_prefix(tokens_new);
        if (lcp_cur <= lcp_best) {
            continue;
        }
        // don't trash large prompts: most of the state would be thrown away
        if (float(lcp_cur) / it->tokens.size() < 0.25f) {
            continue;
        }
        // read it only when reading is faster than processing the extra tokens; until both are measured, read it
        if (read_bps > 0.0 && pp_tps > 0.0) {
            const double t_read   = it->size / read_bps;
            const double t_reread = (lcp_cur - lcp_base) / pp_tps;
            if (t_read >= t_reread) {
                continue;
            }
        }
        lcp_best = lcp_cur;
        it_best  = it;
    }
    lcp = lcp_best;
    return it_best;
}

void server_prompt_disk_cache::touch(std::list<server_prompt_disk_entry>::const_iterator it) {
    std::error_code ec;
    std::filesystem::last_write_time(it->path, std::filesystem::file_time_type::clock::now(), ec);
    entries.splice(entries.end(), entries, it);
}

void server_prompt_disk_cache::remove(std::list<server_prompt_disk_entry>::const_iterator it) {
    disk_remove_file(it->path);
    entries.erase(it);
}

void server_prompt_disk_cache::note_read(size_t n_bytes, int64_t t_us) {
    if (t_us <= 0 || n_bytes == 0) {
        return;
    }
    const double bps = n_bytes / (t_us / 1e6);
    read_bps = read_bps > 0.0 ? 0.5*read_bps + 0.5*bps : bps;
}

void server_prompt_disk_cache::note_prefill(uint64_t n_tokens, double t_ms) {
    if (t_ms <= 0.0 || n_tokens == 0) {
        return;
    }
    // over every prompt so far, weighted by tokens: a long prompt says more about the speed of a re-read than a short one
    pp_n  += n_tokens;
    pp_ms += t_ms;
    pp_tps = pp_n / (pp_ms / 1e3);
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}
