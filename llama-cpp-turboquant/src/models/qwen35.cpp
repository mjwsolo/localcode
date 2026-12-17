#include "models.h"
#include "llama-memory-recurrent.h"

void llama_model_qwen35::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // LoopRes (optional): the layers [loop_start, loop_end) run num_loops times per token, with a router before each pass-2+ super-block
    ml.get_key(LLM_KV_LOOPRES_NUM_LOOPS,       hparams.loopres_num_loops,       false);
    ml.get_key(LLM_KV_LOOPRES_MAX_LOOPS,       hparams.loopres_max_loops,       false);
    ml.get_key(LLM_KV_LOOPRES_LOOP_START,      hparams.loopres_loop_start,      false);
    ml.get_key(LLM_KV_LOOPRES_LOOP_END,        hparams.loopres_loop_end,        false);
    ml.get_key(LLM_KV_LOOPRES_WINDOW,          hparams.loopres_window,          false);
    ml.get_key(LLM_KV_LOOPRES_INCLUDE_PRELUDE, hparams.loopres_include_prelude, false);
    ml.get_key(LLM_KV_LOOPRES_QUERY_RANK,      hparams.loopres_query_rank,      false);
    ml.get_key(LLM_KV_LOOPRES_EXIT_ATTN,       hparams.loopres_exit_attn,       false);
    ml.get_key(LLM_KV_LOOPRES_NUM_HEADS,       hparams.loopres_num_heads,       false);
    std::string loopres_granularity;
    if (ml.get_key(LLM_KV_LOOPRES_GRANULARITY, loopres_granularity, false)) {
        if (loopres_granularity == "loop") {
            hparams.loopres_granularity_loop = true;
        } else if (loopres_granularity == "superblock") {
            hparams.loopres_granularity_loop = false;
        } else {
            throw std::runtime_error("unsupported loopres.granularity: " + loopres_granularity);
        }
    }
    if (hparams.loopres_num_loops >= 2) {
        hparams.loopres_max_loops = std::max(hparams.loopres_max_loops, hparams.loopres_num_loops);
        // the last layer must stay outside the loop: it is where the output rows are selected
        if (hparams.loopres_loop_start >= hparams.loopres_loop_end || hparams.loopres_loop_end >= hparams.n_layer() ||
            (hparams.loopres_loop_end - hparams.loopres_loop_start) % 4 != 0 ||
            hparams.loopres_num_heads < 1 || hparams.n_embd % hparams.loopres_num_heads != 0) {
            throw std::runtime_error("invalid loopres parameters");
        }
    }

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_8B : LLM_TYPE_2B; break;
        case 32: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_9B; break;
        case 64: type = LLM_TYPE_27B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);

    if (has_lm_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

        // if output is NULL, init from the input tok embed
        if (output == NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // optional projection of the embeddings output
    cls_out   = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), { n_embd, hparams.n_embd_out() }, TENSOR_NOT_REQUIRED);
    cls_out_b = create_tensor(tn(LLM_TENSOR_CLS_OUT, "bias"),   { hparams.n_embd_out() },         TENSOR_NOT_REQUIRED);

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            const int separate_flags = flags & TENSOR_SKIP ? flags | TENSOR_NOT_REQUIRED : flags;
            layer.wqkv_z = create_tensor(tn(LLM_TENSOR_ATTN_QKV_GATE, "weight", il), { n_embd, key_dim * 2 + value_dim * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.wqkv_z) {
                layer.wqkv      = create_tensor(tn(LLM_TENSOR_ATTN_QKV,  "weight", il), { n_embd, key_dim * 2 + value_dim }, separate_flags);
                layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", il), { n_embd, value_dim }, separate_flags);
            }
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta_alpha_cat = create_tensor(tn(LLM_TENSOR_SSM_BETA_ALPHA_CAT, "weight", il), { n_embd, n_v_heads * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.ssm_beta_alpha_cat) {
                layer.ssm_beta  = create_tensor(tn(LLM_TENSOR_SSM_BETA,  "weight", il), { n_embd, n_v_heads }, separate_flags);
                layer.ssm_alpha = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "weight", il), { n_embd, n_v_heads }, separate_flags);
            }
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        // MTP block looks like a full-attention Qwen3.5 decoder block.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, mtp_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, mtp_flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, mtp_flags);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }

    if (hparams.has_loopres()) {
        const int64_t num_sb      = (hparams.loopres_loop_end - hparams.loopres_loop_start) / 4;
        const int64_t num_sites   = num_sb + (hparams.loopres_exit_attn ? 1 : 0);
        const int64_t num_passes  = std::max<int64_t>(1, (int64_t) hparams.loopres_max_loops - 1);
        const int64_t num_key_ids = 1 + (int64_t) hparams.loopres_max_loops * num_sb;
        const int64_t num_heads   = hparams.loopres_num_heads;
        const int64_t query_rank  = hparams.loopres_query_rank;

        loopres_norm_key = create_tensor(tn(LLM_TENSOR_LOOPRES_NORM_KEY, "weight"), { n_embd }, 0);
        loopres_k_loop   = create_tensor(tn(LLM_TENSOR_LOOPRES_K_LOOP,   "weight"), { n_embd, num_key_ids }, 0);
        loopres_w_pseudo = create_tensor(tn(LLM_TENSOR_LOOPRES_W_PSEUDO, "weight"), { n_embd, num_sites, num_passes }, 0);
        loopres_rel_bias = create_tensor(tn(LLM_TENSOR_LOOPRES_REL_BIAS, "weight"), { num_key_ids, num_heads, num_sites }, 0);

        if (query_rank > 0) {
            loopres_norm_query = create_tensor(tn(LLM_TENSOR_LOOPRES_NORM_QUERY, "weight"), { n_embd }, 0);
            loopres_a_q        = create_tensor(tn(LLM_TENSOR_LOOPRES_A_Q,        "weight"), { n_embd, query_rank, num_sites }, 0);
            loopres_b_q        = create_tensor(tn(LLM_TENSOR_LOOPRES_B_Q,        "weight"), { query_rank, n_embd, num_sites }, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llama_model_qwen35::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    if (!hparams.has_loopres()) {
        // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
        for (int il = 0; il < n_layer; ++il) {
            res->t_layer_inp[il] = inpL;
            const bool crop_before = il == n_layer - 1 && crop_before_nextn(inp_out_ids);
            inpL = build_decoder_layer(inp, inp_pos, inpL, il, il, crop_before, inp_out_ids);
        }
    } else {
        const uint32_t loop_start = hparams.loopres_loop_start;
        const uint32_t loop_end   = hparams.loopres_loop_end;
        const uint32_t n_loops    = hparams.loopres_num_loops;
        const uint32_t num_sb     = (loop_end - loop_start) / 4;

        // router sources: slot 0 = prelude output, then one slot per (pass, super-block) output
        std::vector<ggml_tensor *> bank_v (1 + n_loops * num_sb, nullptr);
        std::vector<ggml_tensor *> bank_kn(1 + n_loops * num_sb, nullptr);

        auto store_bank = [&](size_t slot, ggml_tensor * v) {
            bank_v [slot] = v;
            bank_kn[slot] = build_norm(v, model.loopres_norm_key, nullptr, LLM_NORM_RMS, -1);
        };

        // prelude
        for (uint32_t il = 0; il < loop_start; ++il) {
            res->t_layer_inp[il] = inpL;
            inpL = build_decoder_layer(inp, inp_pos, inpL, il, il, false, inp_out_ids);
        }
        store_bank(0, inpL);

        // pass 1: the plain layers and their own state slots
        for (uint32_t sb = 0; sb < num_sb; ++sb) {
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t il = loop_start + 4*sb + k;
                res->t_layer_inp[il] = inpL;
                inpL = build_decoder_layer(inp, inp_pos, inpL, il, il, false, inp_out_ids);
            }
            store_bank(1 + sb, inpL);
        }

        // passes 2..R: routed input, same weights, separate state slots
        for (uint32_t r = 2; r <= n_loops; ++r) {
            for (uint32_t sb = 0; sb < num_sb; ++sb) {
                if (!hparams.loopres_granularity_loop || sb == 0) {
                    inpL = build_loopres_route(bank_v, bank_kn, r, sb);
                }
                for (uint32_t k = 0; k < 4; ++k) {
                    const uint32_t il = loop_start + 4*sb + k;
                    inpL = build_decoder_layer(inp, inp_pos, inpL, il, hparams.loopres_mem_layer(il, r), false, inp_out_ids);
                }
                store_bank(1 + (r - 1)*num_sb + sb, inpL);
            }
            if (r == n_loops && hparams.loopres_exit_attn) {
                inpL = build_loopres_route(bank_v, bank_kn, r, num_sb);
            }
        }

        // coda
        for (uint32_t il = loop_end; il < (uint32_t) n_layer; ++il) {
            res->t_layer_inp[il] = inpL;
            const bool crop_before = (int) il == n_layer - 1 && crop_before_nextn(inp_out_ids);
            inpL = build_decoder_layer(inp, inp_pos, inpL, il, il, crop_before, inp_out_ids);
        }
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.cls_out) {
        ggml_tensor * embd = build_lora_mm(model.cls_out, cur);
        if (model.cls_out_b) {
            embd = ggml_add(ctx0, embd, model.cls_out_b);
        }
        cb(embd, "result_embd_proj", -1);
        res->t_embd = embd;
        ggml_build_forward_expand(gf, embd);
    }

    // LM head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

ggml_tensor * llama_model_qwen35::graph::build_decoder_layer(
        llm_graph_input_mem_hybrid * inp,
        ggml_tensor *                inp_pos,
        ggml_tensor *                inpL,
        int                          il,
        int                          il_mem,
        bool                         crop_before,
        ggml_tensor *                inp_out_ids) {
    ggml_tensor * inpSA = inpL;

    ggml_tensor * cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "attn_norm", il);

    ggml_build_forward_expand(gf, cur);

    // Determine layer type and build appropriate attention mechanism
    if (hparams.is_recr(il)) {
        // Linear attention layer (gated delta net)
        cur = build_layer_attn_linear(inp->get_recr(), cur, il, il_mem);
    } else {
        // Full attention layer
        cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il, il_mem);
    }

    if (crop_before) {
        cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
        inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
    }

    // Residual connection
    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "attn_residual", il);

    // Save the tensor before post-attention norm for residual connection
    ggml_tensor * ffn_residual = cur;

    // Post-attention norm
    ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(attn_post_norm, "attn_post_norm", il);

    // Dense FFN layer - without residual connection
    cur = build_layer_ffn(attn_post_norm, il);
    cb(cur, "ffn_out", il);

    // Residual connection for FFN - add to the tensor from before post_attention_layernorm
    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "post_ffn", il);

    cur = build_cvec(cur, il);
    cb(cur, "l_out", il);

    return cur;
}

// LoopRes router (Sabi-Noema 1.5, arXiv:2611.31094): per head, a softmax over the earlier super-block outputs,
// keyed by their RMS-normed values plus a learned key per slot and a relative-lag bias, queried by a per-site
// pseudo-query (plus a low-rank query of the current state when query_rank > 0). Returns the convex mix of the values.
ggml_tensor * llama_model_qwen35::graph::build_loopres_route(
        const std::vector<ggml_tensor *> & bank_v,
        const std::vector<ggml_tensor *> & bank_kn,
        uint32_t                           pass_idx,
        uint32_t                           site_idx) {
    const uint32_t S           = (hparams.loopres_loop_end - hparams.loopres_loop_start) / 4;
    const uint32_t num_passes  = std::max<uint32_t>(1, hparams.loopres_max_loops - 1);
    const uint32_t num_key_ids = 1 + hparams.loopres_max_loops * S;
    const uint32_t p_idx       = std::min<uint32_t>(pass_idx - 2, num_passes - 1);
    const int64_t  H           = hparams.loopres_num_heads;
    const int64_t  d_h         = n_embd / H;
    const int64_t  query_rank  = hparams.loopres_query_rank;

    std::vector<ggml_tensor *> src_v;
    std::vector<ggml_tensor *> src_kn;
    std::vector<uint32_t>      key_ids;
    std::vector<uint32_t>      rel_ids;

    auto add_src = [&](size_t slot, uint32_t kid, uint32_t rid) {
        if (slot < bank_v.size() && bank_v[slot] != nullptr) {
            src_v.push_back(bank_v[slot]);
            src_kn.push_back(bank_kn[slot]);
            key_ids.push_back(std::min<uint32_t>(kid, num_key_ids - 1));
            rel_ids.push_back(std::min<uint32_t>(rid, num_key_ids - 1));
        }
    };

    // the prelude output
    if (hparams.loopres_include_prelude) {
        add_src(0, 0, 0);
    }

    // super-blocks of the previous passes inside the window
    const uint32_t r_start = hparams.loopres_window == 0 ? 1 : (pass_idx > hparams.loopres_window ? pass_idx - hparams.loopres_window : 1);
    for (uint32_t r_prev = r_start; r_prev < pass_idx; ++r_prev) {
        const uint32_t lag = pass_idx - r_prev;
        for (uint32_t s_prev = hparams.loopres_granularity_loop ? S - 1 : 0; s_prev < S; ++s_prev) {
            const uint32_t slot = 1 + (r_prev - 1)*S + s_prev;
            add_src(slot, slot, 1 + lag*S + s_prev);
        }
    }

    // super-blocks already done in this pass
    if (site_idx > 0) {
        const uint32_t s_upper = std::min(site_idx, S);
        for (uint32_t s_cur = hparams.loopres_granularity_loop ? S - 1 : 0; s_cur < s_upper; ++s_cur) {
            const uint32_t slot = 1 + (pass_idx - 1)*S + s_cur;
            add_src(slot, slot, 1 + s_cur);
        }
    }

    const size_t K = src_v.size();
    GGML_ASSERT(K > 0 && "LoopRes router has no source");

    auto concat_list = [&](std::vector<ggml_tensor *> list, int dim) -> ggml_tensor * {
        while (list.size() > 1) {
            std::vector<ggml_tensor *> next;
            next.reserve((list.size() + 1) / 2);
            for (size_t i = 0; i < list.size(); i += 2) {
                next.push_back(i + 1 < list.size() ? ggml_concat(ctx0, list[i], list[i + 1], dim) : list[i]);
            }
            list = std::move(next);
        }
        return list[0];
    };

    // query: the pseudo-query of this site and pass, plus the low-rank token query
    ggml_tensor * h_curr = src_v.back();
    ggml_tensor * w_ps = ggml_view_1d(ctx0, model.loopres_w_pseudo, n_embd,
            site_idx*model.loopres_w_pseudo->nb[1] + p_idx*model.loopres_w_pseudo->nb[2]);
    ggml_tensor * q;
    if (query_rank > 0) {
        ggml_tensor * hc_norm = build_norm(h_curr, model.loopres_norm_query, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * a_q = ggml_view_2d(ctx0, model.loopres_a_q, n_embd, query_rank, model.loopres_a_q->nb[1], site_idx*model.loopres_a_q->nb[2]);
        ggml_tensor * b_q = ggml_view_2d(ctx0, model.loopres_b_q, query_rank, n_embd, model.loopres_b_q->nb[1], site_idx*model.loopres_b_q->nb[2]);
        ggml_tensor * q_tok = ggml_mul_mat(ctx0, a_q, hc_norm);
        ggml_prec_set_acc(q_tok, GGML_PREC_F32);
        q_tok = ggml_silu(ctx0, q_tok);
        q_tok = ggml_mul_mat(ctx0, b_q, q_tok);
        ggml_prec_set_acc(q_tok, GGML_PREC_F32);
        q = ggml_add(ctx0, q_tok, w_ps);
    } else {
        q = ggml_repeat(ctx0, w_ps, h_curr);
    }
    ggml_tensor * q_h = ggml_reshape_4d(ctx0, q, d_h, 1, H, n_tokens);

    // keys { d_h, K, H, n_tokens }
    std::vector<ggml_tensor *> k_list;
    k_list.reserve(K);
    for (size_t j = 0; j < K; ++j) {
        ggml_tensor * k_loop_j = ggml_view_1d(ctx0, model.loopres_k_loop, n_embd, key_ids[j]*model.loopres_k_loop->nb[1]);
        ggml_tensor * k_j = ggml_add(ctx0, src_kn[j], k_loop_j);
        k_list.push_back(ggml_reshape_4d(ctx0, k_j, d_h, 1, H, n_tokens));
    }
    ggml_tensor * k_all  = concat_list(std::move(k_list), 1);
    ggml_tensor * logits = ggml_mul_mat(ctx0, k_all, q_h); // { K, 1, H, n_tokens }
    ggml_prec_set_acc(logits, GGML_PREC_F32);
    logits = ggml_scale(ctx0, logits, 1.0f / sqrtf((float) d_h));

    // relative-lag bias { K, 1, H, 1 }
    ggml_tensor * bias_site = ggml_view_2d(ctx0, model.loopres_rel_bias, num_key_ids, H, model.loopres_rel_bias->nb[1], site_idx*model.loopres_rel_bias->nb[2]);
    ggml_tensor * bias_t = ggml_cont(ctx0, ggml_transpose(ctx0, bias_site)); // { H, num_key_ids }
    std::vector<ggml_tensor *> b_list;
    b_list.reserve(K);
    for (size_t j = 0; j < K; ++j) {
        b_list.push_back(ggml_view_2d(ctx0, bias_t, H, 1, bias_t->nb[1], rel_ids[j]*bias_t->nb[1]));
    }
    ggml_tensor * bias_hk = concat_list(std::move(b_list), 1);                // { H, K }
    ggml_tensor * bias_kh = ggml_cont(ctx0, ggml_transpose(ctx0, bias_hk));   // { K, H }
    logits = ggml_add(ctx0, logits, ggml_reshape_4d(ctx0, bias_kh, (int64_t) K, 1, H, 1));

    ggml_tensor * alpha = ggml_soft_max(ctx0, logits); // { K, 1, H, n_tokens }

    // convex mix of the values
    std::vector<ggml_tensor *> v_list;
    v_list.reserve(K);
    for (size_t j = 0; j < K; ++j) {
        v_list.push_back(ggml_reshape_4d(ctx0, src_v[j], d_h, 1, H, n_tokens));
    }
    ggml_tensor * v_all   = concat_list(std::move(v_list), 1);                // { d_h, K, H, n_tokens }
    ggml_tensor * v_all_t = ggml_cont(ctx0, ggml_transpose(ctx0, v_all));     // { K, d_h, H, n_tokens }
    ggml_tensor * out     = ggml_mul_mat(ctx0, v_all_t, alpha);               // { d_h, 1, H, n_tokens }
    ggml_prec_set_acc(out, GGML_PREC_F32);
    out = ggml_reshape_2d(ctx0, out, n_embd, n_tokens);
    cb(out, "loopres_route", (int) (pass_idx*100 + site_idx));
    return out;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il,
        int                       il_mem) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply MRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il_mem);
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il,
        int                  il_mem) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il_mem);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il_mem);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il_mem);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il_mem);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * head_dim , n_tokens * n_seqs ]
    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

    cur = build_ffn(cur,
        model.layers[il].ffn_up, NULL,
        model.layers[il].ffn_gate, NULL,
        model.layers[il].ffn_down, NULL,
        NULL,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "ffn_out", il);

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 dense series
llama_model_qwen35::graph_mtp::graph_mtp(const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35 MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // hparams.n_layer includes both main model layers and MTP layers. The MTP
    // layer is stored immediately after the main layers in model.layers[].
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);

        // a Hadamard-latent table stores rotated rows; restore the primal basis
        if (hdmd) {
            if (const auto it = hdmd->inv.find(tok_embd_w); it != hdmd->inv.end()) {
                tok_embd = llama_mul_mat_hadamard(ctx0, tok_embd, it->second.rot);
                if (it->second.signs) {
                    tok_embd = ggml_mul(ctx0, tok_embd, it->second.signs);
                }
            }
        }
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    auto [Qcur_full, Kcur, Vcur] = build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur);
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = build_ffn(cur,
            layer.ffn_up,   nullptr,
            layer.ffn_gate, nullptr,
            layer.ffn_down, nullptr,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35 MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    GGML_ASSERT(head_w && "QWEN35 MTP: missing LM head (nextn.shared_head_head or model.output)");
    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
}
