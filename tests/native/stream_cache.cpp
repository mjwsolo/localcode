// Run against the static llama and ggml libraries. Uses a synthetic CPU tensor and a temporary file.
#include "llama-moe-stream.h"
#include "ggml-cpu.h"
#include <cassert>
#include <chrono>
#include <numeric>

int main() {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, false}));
    auto * meta = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, 1, 384);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
    auto * out = ggml_dup_tensor(ctx.get(), ids);
    std::unique_ptr<FILE, decltype(&fclose)> file(tmpfile(), fclose);
    assert(file);
    for (float value : {1.f, 2.f, 3.f, 4.f}) {
        assert(fwrite(&value, sizeof(value), 1, file.get()) == 1);
    }
    fflush(file.get());
    rewind(file.get());
    llama_moe_stream cache(1, 2, 1, false);
    auto * weights = cache.create_cache_tensor(0, ggml_backend_cpu_buffer_type(), meta, 0, 0);
    cache.alloc_bufs(false);
    cache.files.emplace_back(new llama_file(file.get()));
    auto & layer = *cache.layer(0);
    auto route = [&](int a, int b) {
        auto * in = static_cast<int32_t *>(ids->data);
        in[0] = a;
        in[1] = b;
        llama_moe_stream_remap(out, ids, 0, 1, &layer);
        auto * slots = static_cast<int32_t *>(out->data);
        auto * data = static_cast<float *>(weights->data);
        assert(data[slots[0]] == a + 1 && data[slots[1]] == b + 1);
    };
    route(0, 1);
    layer.route_hotness[1] = 100;
    route(2, 0);
    assert(cache.stats.n_reads == 3 && cache.stats.n_hit == 1);
    std::unique_lock<std::mutex> lock(cache.mtx);
    int32_t all[384];
    std::iota(all, all + 384, 0);
    layer.plan_capacity = 1;
    cache.plan_waves_locked(layer, all, 384);
    assert(layer.expert_wave[383] == 383 && layer.route_hotness[383] == 1);
    cache.stage_wave_locked(lock, layer, 0);
    assert(cache.stats.n_preload_ready == 0);
    // Expert 383 points beyond EOF. An optional read must release its slot.
    cache.reserve_slot_locked(layer, 383, 0);
    layer.slot_origin[0] = llama_moe_stream_layer::lookahead;
    cache.q_prefetch.push_back({&layer, 383, 0, layer.slot_gen[0]});
    cache.cv_work.notify_one();
    assert(cache.cv_done.wait_for(lock, std::chrono::seconds(3), [&] {
        return cache.load_failed || layer.slot_state[0] == LLAMA_MOE_STREAM_SLOT_EMPTY;
    }));
    assert(!cache.load_failed && !layer.expert_slot.count(383));
    lock.unlock();
    route(1, 3);
}
