#pragma once

#include "server-common.h"
#include "server-task.h"

#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <string>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

// the disk tier of the prompt cache (LocalCode patch 0025)
// a state too big for the RAM limit, evicted from RAM, or held by a slot when the server stops is written to a file in
// `dir` instead of being dropped: a slot save file (tokens, llama state, context checkpoints, draft state). The files are
// matched by their tokens like the RAM states, so a state comes back for any client and after a restart. `dir` must be
// private to one model file and launch configuration: a file that does not load is deleted.
struct server_prompt_disk_entry {
    std::string   path;
    server_tokens tokens;
    size_t        size = 0; // bytes on disk
};

struct server_prompt_disk_cache {
    std::string dir;          // empty: no disk tier
    size_t limit_size = 0;    // bytes the tier may hold
    size_t keep_free  = 0;    // bytes of free space always left on the volume of `dir`

    std::list<server_prompt_disk_entry> entries; // least recently used first

    // measured on this machine, 0 until known: restore speed in bytes/s and prompt processing speed in tokens/s
    double read_bps = 0.0;
    double pp_tps   = 0.0;
    uint64_t pp_n   = 0;   // prompt tokens processed so far
    double   pp_ms  = 0.0; // and the time they took

    // free bytes on the volume of `dir`, replaceable in tests
    std::function<uint64_t()> free_space;

    bool enabled() const {
        return !dir.empty() && limit_size > 0;
    }

    size_t size() const;

    // index the state files in `dir`, least recently used first, and delete partial writes and unreadable files
    void scan(bool has_mtmd);

    // make room for `n_bytes` by deleting the least recently used entries
    // false if it cannot fit under limit_size or without going below keep_free
    bool reserve(size_t n_bytes);

    // a new file name in `dir`, write to `<path>.tmp` and rename
    std::string new_path();

    // index a written file as the most recently used entry, and delete the entries whose tokens are a prefix of it
    void add(const std::string & path, server_tokens && tokens);

    // an entry holds `tokens` as a prefix of its own tokens
    bool contains(const server_tokens & tokens) const;

    // the entry that is worth reading instead of starting from `lcp_base` cached tokens: more tokens in common with
    // `tokens_new`, and (once both speeds are measured) faster to read than processing the extra tokens
    // entries.end() if none; lcp: the common prefix of that entry with `tokens_new`
    std::list<server_prompt_disk_entry>::const_iterator find_better(int lcp_base, const server_tokens & tokens_new, int & lcp) const;

    void touch(std::list<server_prompt_disk_entry>::const_iterator it);
    void remove(std::list<server_prompt_disk_entry>::const_iterator it);

    // a complete file ends with a footer that records its size: a cut file is never read (the llama state reader asserts)
    static bool seal(const std::string & path);
    static bool sealed(const std::string & path);

    void note_read(size_t n_bytes, int64_t t_us);
    void note_prefill(uint64_t n_tokens, double t_ms);
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
        this->ram_off      = limit_size_mib == 0; // only the disk tier
    }

    std::list<server_prompt_cache_state> states;

    // no RAM states, every save goes to the disk tier
    bool ram_off = false;

    // the last alloc() declined because the state does not fit in RAM (not because it is cached already)
    bool last_too_big = false;

    server_prompt_disk_cache disk;

    // receives the states evicted from RAM, for the disk tier; they are dropped without it
    std::function<void(server_prompt_cache_state &&)> on_evict;

    void evict_front();

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void update();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
