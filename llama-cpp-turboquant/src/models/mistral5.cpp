#include "models.h"

#include "llama-memory-recurrent.h"
#include "llama-memory-hybrid-idx.h"

#include <algorithm>
#include <cstring>

//
// Mistral 5 (NemoChonk Nano / Flash), read from the ds4-format GGUF (general.architecture = mistral5).
//
// mistral5.hybrid_layer_pattern spells the sublayers: 'M' Gated DeltaProduct mixer, '*' NoPE MQA with a
// DSA top-k indexer, 'E' latent shortcut MoE (attached to the mixer before it), '-' dense FFN-only block.
// A block is a mixer with an optional 'E', or a lone '-'.
//
// Wide residual: the hidden state is n_wide streams R_k. A sublayer reads x = sum_k sigmoid(r_k) R_k and
// writes R_k = (1 - max_forget * sigmoid(-retain_k)) R_k + 2 sigmoid(w_k) u.
// The MoE router and experts read the block input (shortcut), the shared expert reads after the mixer.
// GDP with n_h Householder steps per token runs as the gated delta rule over n_h sub-steps: the decay
// is applied on the first one and the query is read on the last one.
// Reference: the ds4 CPU forward (antirez/ds4 PR 1421, mistral5_ref_forward_token), MIT.
//

void llama_model_mistral5::load_arch_hparams(llama_model_loader & ml) {
    const std::string arch = "mistral5.";

    std::string pattern;
    ml.get_key(arch + "hybrid_layer_pattern", pattern);

    // block_count counts the trunk only; the MTP head (mtp.*, nextn_predict_layers) becomes a trailing block
    const uint32_t n_trunk = hparams.n_layer_all;
    if (hparams.n_layer_nextn > 1) {
        throw std::runtime_error("mistral5: only a single MTP block is supported");
    }
    hparams.n_layer_all = n_trunk + hparams.n_layer_nextn;
    GGML_ASSERT(hparams.n_layer_all <= LLAMA_MAX_LAYERS);

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    // the DSA LayerNorms use 1e-6
    hparams.f_norm_eps = 1e-6f;

    ml.get_key(arch + "wide_residual.count",      hparams.m5_n_wide);
    ml.get_key(arch + "wide_residual.max_forget", hparams.m5_max_forget);
    ml.get_key(arch + "gdp.qk_head_count",        hparams.m5_gdp_qk_heads);
    ml.get_key(arch + "gdp.v_head_count",         hparams.m5_gdp_v_heads);
    ml.get_key(arch + "gdp.qk_head_dim",          hparams.m5_gdp_qk_head_dim);
    ml.get_key(arch + "gdp.v_head_dim",           hparams.m5_gdp_v_head_dim);
    ml.get_key(arch + "gdp.num_householder",      hparams.m5_gdp_householder);
    ml.get_key(arch + "gdp.decay_lower_bound",    hparams.m5_gdp_decay_lb, false);
    ml.get_key(arch + "squared_relu_tanh_clamp_scale", hparams.m5_sqrelu_clamp, false);

    uint32_t conv_kernel = 0;
    ml.get_key(arch + "gdp.conv_kernel", conv_kernel);
    hparams.ssm_d_conv = conv_kernel;

    ml.get_key(arch + "expert_latent_dim", hparams.n_expert_latent);
    ml.get_key(arch + "expert_weight_scale", hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT, hparams.n_expert_shared, false);
    hparams.expert_weights_norm = true;
    hparams.expert_gating_func  = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;

    std::string bias_space = "score";
    ml.get_key(arch + "router_bias_space", bias_space, false);
    if (bias_space != "score") {
        throw std::runtime_error("mistral5: only router_bias_space = score is supported, got " + bias_space);
    }

    uint32_t n_ff_exp = 0;
    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff_exp);

    ml.get_key(arch + "dsa.head_count", hparams.indexer_n_head,    false);
    ml.get_key(arch + "dsa.head_dim",   hparams.indexer_head_size, false);
    ml.get_key(arch + "dsa.top_k",      hparams.indexer_top_k,     false);
    if (hparams.indexer_top_k > 0) {
        GGML_ASSERT(hparams.indexer_n_head > 0 && hparams.indexer_head_size > 0);
    }

    if (hparams.m5_n_wide == 0 || hparams.m5_gdp_householder == 0) {
        throw std::runtime_error("mistral5: wide_residual.count and gdp.num_householder must be set");
    }

    // parse the block pattern into per-layer flags
    const uint32_t n_ff_dense = hparams.n_ff_arr[0];
    const uint32_t n_head     = hparams.n_head_arr[0];
    const uint32_t n_head_kv  = hparams.n_head_kv_arr[0];
    uint32_t il = 0;
    for (size_t pos = 0; pos < pattern.size();) {
        if (il >= n_trunk) {
            throw std::runtime_error("mistral5: hybrid_layer_pattern has more blocks than block_count");
        }
        const char ch = pattern[pos];
        uint8_t ffn = 0;
        if (ch == 'M' || ch == '*') {
            hparams.is_recr_impl[il]  = ch == 'M';
            hparams.n_head_arr[il]    = n_head;
            hparams.n_head_kv_arr[il] = ch == '*' ? n_head_kv : 0;
            if (pos + 1 < pattern.size() && pattern[pos + 1] == 'E') {
                ffn = 2;
                pos += 2;
            } else {
                pos += 1;
            }
        } else if (ch == '-') {
            hparams.is_recr_impl[il]  = false;
            hparams.n_head_arr[il]    = n_head;
            hparams.n_head_kv_arr[il] = 0;
            ffn = 1;
            pos += 1;
        } else {
            throw std::runtime_error(format("mistral5: invalid char '%c' in hybrid_layer_pattern", ch));
        }
        hparams.m5_ffn_type[il]  = ffn;
        hparams.n_ff_arr[il]     = ffn == 1 ? n_ff_dense : 0;
        // expert sizes and counts stay set on every layer: layer 0 has no MoE and the global getters read it
        hparams.n_ff_exp_arr[il] = n_ff_exp;
        il++;
    }
    if (il != n_trunk) {
        throw std::runtime_error(format("mistral5: hybrid_layer_pattern gives %u blocks, block_count is %u", il, n_trunk));
    }
    // the MTP block: NoPE MQA attention with its own indexer, then a shortcut latent MoE
    for (; il < hparams.n_layer_all; ++il) {
        hparams.is_recr_impl[il]      = false;
        hparams.n_head_arr[il]        = n_head;
        hparams.n_head_kv_arr[il]     = n_head_kv;
        hparams.n_ff_arr[il]          = 0;
        hparams.n_ff_exp_arr[il]      = n_ff_exp;
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[0];
        hparams.m5_ffn_type[il]       = 2;
    }

    switch (hparams.n_layer()) {
        case 44: type = LLM_TYPE_UNKNOWN; break; // Nano 95B-A7B
        default: type = LLM_TYPE_UNKNOWN;
    }
}

// the ds4 GGUF stores the MTP block as mtp.<name>; give it the names of a trailing block so it loads like one
static void mistral5_rename_mtp(llama_model_loader & ml, int il) {
    static const std::pair<const char *, const char *> nextn[] = {
        { "mtp.enorm.",            "nextn.enorm."            },
        { "mtp.hnorm.",            "nextn.hnorm."            },
        { "mtp.eh_proj.",          "nextn.eh_proj."          },
        { "mtp.shared_head_norm.", "nextn.shared_head_norm." },
    };
    std::vector<std::string> names;
    for (const auto & [name, w] : ml.weights_map) {
        if (name.rfind("mtp.", 0) == 0) {
            names.push_back(name);
        }
    }
    const std::string blk = "blk." + std::to_string(il) + ".";
    for (const auto & name : names) {
        std::string to = blk + name.substr(4);
        for (const auto & [from, repl] : nextn) {
            if (name.rfind(from, 0) == 0) {
                to = blk + repl + name.substr(strlen(from));
            }
        }
        auto node = ml.weights_map.extract(name);
        ggml_set_name(node.mapped().tensor, to.c_str());
        node.key() = to;
        ml.weights_map.insert(std::move(node));
    }
}

void llama_model_mistral5::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t W      = hparams.m5_n_wide;
    const int64_t qk_h   = hparams.m5_gdp_qk_heads;
    const int64_t v_h    = hparams.m5_gdp_v_heads;
    const int64_t qk_d   = hparams.m5_gdp_qk_head_dim;
    const int64_t v_d    = hparams.m5_gdp_v_head_dim;
    const int64_t nh     = hparams.m5_gdp_householder;
    const int64_t d_conv = hparams.ssm_d_conv;
    const int64_t n_lat  = hparams.n_expert_latent;

    for (int il = n_layer; il < n_layer_all; ++il) {
        mistral5_rename_mtp(ml, il);
    }
    const auto nf = nextn_flags(ml, LLM_TENSOR_ATTN_NORM);
    const int  trunk_flags = nf.trunk;
    const int  mtp_flags   = nf.mtp;

    tok_embd         = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    output_wide_read = create_tensor(tn(LLM_TENSOR_M5_OUTPUT_WIDE_READ, "weight"), {W}, trunk_flags);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, trunk_flags);
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, 0);

    auto load_attn = [&](int i, int flags) {
        auto & layer = layers[i];
        const int64_t n_head_i = hparams.n_head(i);
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k * n_head_i}, flags);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v * n_head_i, n_embd}, flags);

        if (hparams.indexer_top_k > 0) {
            const int64_t ih = hparams.indexer_n_head;
            const int64_t id = hparams.indexer_head_size;
            layer.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_M5_IDX_Q_NORM,  "weight", i), {n_embd}, flags);
            layer.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_M5_IDX_Q_NORM,  "bias",   i), {n_embd}, flags);
            layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_M5_IDX_WQ_B,    "weight", i), {n_embd, ih*id}, flags);
            layer.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_M5_IDX_WK,      "weight", i), {n_embd, id}, flags);
            layer.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_M5_IDX_K_NORM,  "weight", i), {id}, flags);
            layer.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_M5_IDX_K_NORM,  "bias",   i), {id}, flags);
            layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_M5_IDX_WEIGHTS, "weight", i), {n_embd, ih}, flags);
        }
    };

    auto load_moe = [&](int i, int flags) {
        auto & layer = layers[i];
        const int64_t n_ff_exp = hparams.n_ff_exp(i);
        layer.m5_moe_sc_norm  = create_tensor(tn(LLM_TENSOR_M5_MOE_SC_NORM,     "weight", i), {n_embd}, flags);
        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,       "weight", i), {n_embd, n_expert}, flags);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_M5_FFN_EXP_PROBS_B, i), {n_expert}, flags);
        layer.ffn_routed_down = create_tensor(tn(LLM_TENSOR_M5_MOE_DOWN_PROJ,   "weight", i), {n_embd, n_lat}, flags);
        layer.ffn_routed_norm = create_tensor(tn(LLM_TENSOR_M5_MOE_UP_NORM,     "weight", i), {n_lat}, flags);
        layer.ffn_routed_up   = create_tensor(tn(LLM_TENSOR_M5_MOE_UP_PROJ,     "weight", i), {n_lat, n_embd}, flags);
        layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,        "weight", i), {n_lat, n_ff_exp, n_expert}, flags);
        layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,      "weight", i), {n_ff_exp, n_lat, n_expert}, flags);
        layer.ffn_up_shexp    = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", i), {n_embd, n_ff_exp}, flags);
        layer.ffn_down_shexp  = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", i), {n_ff_exp, n_embd}, flags);
    };

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const int     flags     = trunk_flags;
        const uint8_t ffn       = hparams.m5_ffn_type[i];
        const bool    has_mixer = ffn != 1;

        if (has_mixer) {
            layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, flags);
            layer.m5_attn_read   = create_tensor(tn(LLM_TENSOR_M5_ATTN_READ,   "weight", i), {W}, flags);
            layer.m5_attn_write  = create_tensor(tn(LLM_TENSOR_M5_ATTN_WRITE,  "weight", i), {W}, flags);
            layer.m5_attn_retain = create_tensor(tn(LLM_TENSOR_M5_ATTN_RETAIN, "weight", i), {W}, flags);
        }

        if (has_mixer && hparams.is_recr(i)) {
            layer.m5_gdp_q      = create_tensor(tn(LLM_TENSOR_M5_GDP_Q,      "weight", i), {n_embd, qk_h*qk_d}, flags);
            layer.m5_gdp_k      = create_tensor(tn(LLM_TENSOR_M5_GDP_K,      "weight", i), {n_embd, nh*qk_h*qk_d}, flags);
            layer.m5_gdp_v      = create_tensor(tn(LLM_TENSOR_M5_GDP_V,      "weight", i), {n_embd, nh*v_h*v_d}, flags);
            layer.m5_gdp_decay  = create_tensor(tn(LLM_TENSOR_M5_GDP_DECAY,  "weight", i), {n_embd, v_h}, flags);
            layer.m5_gdp_beta   = create_tensor(tn(LLM_TENSOR_M5_GDP_BETA,   "weight", i), {n_embd, nh*v_h}, flags);
            layer.m5_gdp_gate   = create_tensor(tn(LLM_TENSOR_M5_GDP_GATE,   "weight", i), {n_embd, v_h*v_d}, flags);
            layer.ssm_out       = create_tensor(tn(LLM_TENSOR_M5_GDP_OUT,    "weight", i), {v_h*v_d, n_embd}, flags);
            layer.m5_gdp_q_conv = create_tensor(tn(LLM_TENSOR_M5_GDP_Q_CONV, "weight", i), {d_conv, qk_h*qk_d}, flags);
            layer.m5_gdp_k_conv = create_tensor(tn(LLM_TENSOR_M5_GDP_K_CONV, "weight", i), {d_conv, nh*qk_h*qk_d}, flags);
            layer.m5_gdp_v_conv = create_tensor(tn(LLM_TENSOR_M5_GDP_V_CONV, "weight", i), {d_conv, nh*v_h*v_d}, flags);
            layer.ssm_a         = create_tensor(tn(LLM_TENSOR_M5_GDP_A_LOG,  "weight", i), {v_h}, flags);
            layer.ssm_dt_b      = create_tensor(tn(LLM_TENSOR_M5_GDP_DT_BIAS,"weight", i), {v_h}, flags);
            layer.ssm_norm      = create_tensor(tn(LLM_TENSOR_M5_GDP_O_NORM, "weight", i), {v_h*v_d}, flags);
        } else if (has_mixer) {
            load_attn(i, flags);
        }

        if (ffn != 0) {
            layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, flags);
            layer.m5_ffn_read   = create_tensor(tn(LLM_TENSOR_M5_FFN_READ,   "weight", i), {W}, flags);
            layer.m5_ffn_write  = create_tensor(tn(LLM_TENSOR_M5_FFN_WRITE,  "weight", i), {W}, flags);
            layer.m5_ffn_retain = create_tensor(tn(LLM_TENSOR_M5_FFN_RETAIN, "weight", i), {W}, flags);
        }

        if (ffn == 1) {
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, flags);
        } else if (ffn == 2) {
            layer.m5_moe_sc_read = create_tensor(tn(LLM_TENSOR_M5_MOE_SC_READ, "weight", i), {W}, flags);
            load_moe(i, flags);
        }
    }

    // the MTP block: [enorm(e) ; hnorm(h)] -> eh_proj, attention with its own indexer, shortcut MoE, shared head norm
    for (int i = n_layer; i < n_layer_all; ++i) {
        auto & layer = layers[i];
        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, mtp_flags);
        load_attn(i, mtp_flags);
        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, mtp_flags);
        load_moe(i, mtp_flags);

        auto & nextn = layer.nextn;
        nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, mtp_flags);
        nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, mtp_flags);
        nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, mtp_flags);
        nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, mtp_flags);
    }
}

std::unique_ptr<llm_graph_context> llama_model_mistral5::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

ggml_tensor * llama_model_mistral5::graph::wide_read(ggml_tensor * R, ggml_tensor * read_logits) {
    // [W, E, T] * sigmoid(r)[W] summed over the streams -> [E, T]
    ggml_tensor * w = ggml_sigmoid(ctx0, read_logits);
    ggml_tensor * x = ggml_sum_rows(ctx0, ggml_mul(ctx0, R, w));
    return ggml_reshape_2d(ctx0, x, R->ne[1], R->ne[2]);
}

ggml_tensor * llama_model_mistral5::graph::wide_write(ggml_tensor * R, ggml_tensor * u,
        ggml_tensor * write_logits, ggml_tensor * retain_logits) {
    // gamma = 1 - max_forget * sigmoid(-retain), w = 2 sigmoid(write)
    ggml_tensor * gamma = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, ggml_scale(ctx0, retain_logits, -1.0f)),
                                          -hparams.m5_max_forget, 1.0f);
    ggml_tensor * w = ggml_scale(ctx0, ggml_sigmoid(ctx0, write_logits), 2.0f);

    ggml_tensor * u3 = ggml_reshape_3d(ctx0, u, 1, u->ne[0], u->ne[1]);
    ggml_tensor * uw = ggml_mul(ctx0, ggml_repeat(ctx0, u3, R), w);
    return ggml_add(ctx0, ggml_mul(ctx0, R, gamma), uw);
}

ggml_tensor * llama_model_mistral5::graph::build_sqrelu_ffn(ggml_tensor * cur, ggml_tensor * up, ggml_tensor * down, int il) {
    return build_ffn(cur, up, nullptr, nullptr, nullptr, down, nullptr, nullptr,
                     LLM_FFN_RELU_SQR_TANH, LLM_FFN_SEQ, il);
}

ggml_tensor * llama_model_mistral5::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * cur, const llama_layer & layer, int il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t qk_h = hparams.m5_gdp_qk_heads;
    const int64_t v_h  = hparams.m5_gdp_v_heads;
    const int64_t qk_d = hparams.m5_gdp_qk_head_dim;
    const int64_t v_d  = hparams.m5_gdp_v_head_dim;
    const int64_t nh   = hparams.m5_gdp_householder;
    const int64_t S    = std::max(qk_d, v_d);

    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0 && ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(qk_h == v_h && "mistral5 GDP: grouped query heads are not implemented");
    GGML_ASSERT(qk_d == S && "mistral5 GDP: the key head must be the wider one");

    const int64_t d_q  = qk_h*qk_d;
    const int64_t d_k  = nh*qk_h*qk_d;
    const int64_t d_v  = nh*v_h*v_d;
    const int64_t d_ch = d_q + d_k + d_v;

    ggml_tensor * q_raw = build_lora_mm(layer.m5_gdp_q, cur);
    ggml_tensor * k_raw = build_lora_mm(layer.m5_gdp_k, cur);
    ggml_tensor * v_raw = build_lora_mm(layer.m5_gdp_v, cur);

    ggml_tensor * qkv = ggml_concat(ctx0, ggml_concat(ctx0, q_raw, k_raw, 0), v_raw, 0);
    qkv = ggml_reshape_3d(ctx0, qkv, d_ch, n_seq_tokens, n_seqs);
    cb(qkv, "gdp_qkv", il);

    ggml_tensor * conv_w = ggml_concat(ctx0, ggml_concat(ctx0, layer.m5_gdp_q_conv, layer.m5_gdp_k_conv, 1), layer.m5_gdp_v_conv, 1);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv, hparams.ssm_d_conv, d_ch, il);
    ggml_tensor * conv_out   = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_input, conv_w)); // [d_ch, n_seq_tokens, n_seqs]
    cb(conv_out, "gdp_conv", il);

    const int64_t T   = n_seq_tokens*n_seqs;
    const size_t  esz = ggml_element_size(conv_out);
    const size_t  row = d_ch*esz;

    // q [qk_d, qk_h, T]
    ggml_tensor * q = ggml_view_3d(ctx0, conv_out, qk_d, qk_h, T, qk_d*esz, row, 0);
    q = ggml_l2_norm(ctx0, ggml_cont(ctx0, q), 1e-6f);

    // k per token is [qk_h][nh][qk_d]: view [qk_d, nh, qk_h, T], step-major [qk_d, qk_h, nh, T]
    ggml_tensor * k = ggml_view_4d(ctx0, conv_out, qk_d, nh, qk_h, T, qk_d*esz, nh*qk_d*esz, row, d_q*esz);
    k = ggml_cont(ctx0, ggml_permute(ctx0, k, 0, 2, 1, 3));
    k = ggml_l2_norm(ctx0, k, 1e-6f);

    // v likewise, zero-padded to the key size so the gdn op keeps a square state
    ggml_tensor * v = ggml_view_4d(ctx0, conv_out, v_d, nh, v_h, T, v_d*esz, nh*v_d*esz, row, (d_q + d_k)*esz);
    v = ggml_cont(ctx0, ggml_permute(ctx0, v, 0, 2, 1, 3));
    if (v_d < S) {
        v = ggml_pad(ctx0, v, S - v_d, 0, 0, 0);
    }

    // beta per token is [v_h][nh] -> [v_h, nh, T]
    ggml_tensor * beta = build_lora_mm(layer.m5_gdp_beta, cur);
    beta = ggml_reshape_3d(ctx0, beta, nh, v_h, T);
    beta = ggml_cont(ctx0, ggml_permute(ctx0, ggml_sigmoid(ctx0, beta), 1, 0, 2, 3));

    // log decay -exp(A_log) * softplus(x + dt_bias), applied on the first sub-step only
    ggml_tensor * dec = build_lora_mm(layer.m5_gdp_decay, cur); // [v_h, T]
    dec = ggml_softplus(ctx0, ggml_add(ctx0, dec, layer.ssm_dt_b));
    ggml_tensor * g = ggml_mul(ctx0, dec, ggml_scale(ctx0, ggml_exp(ctx0, layer.ssm_a), -1.0f));
    if (hparams.m5_gdp_decay_lb < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.m5_gdp_decay_lb, INFINITY);
    }
    g = ggml_reshape_3d(ctx0, g, v_h, 1, T);
    if (nh > 1) {
        g = ggml_pad(ctx0, g, 0, nh - 1, 0, 0);
    }

    // the query is read on the last sub-step, the other outputs are dropped
    ggml_tensor * qr = ggml_repeat_4d(ctx0, ggml_reshape_4d(ctx0, q, qk_d, qk_h, 1, T), qk_d, qk_h, nh, T);

    const int64_t n_steps = nh*n_seq_tokens;
    qr   = ggml_reshape_4d(ctx0, qr,   S, qk_h, n_steps, n_seqs);
    k    = ggml_reshape_4d(ctx0, k,    S, qk_h, n_steps, n_seqs);
    v    = ggml_reshape_4d(ctx0, v,    S, v_h,  n_steps, n_seqs);
    g    = ggml_reshape_4d(ctx0, g,    1, v_h,  n_steps, n_seqs);
    beta = ggml_reshape_4d(ctx0, beta, 1, v_h,  n_steps, n_seqs);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, S, S, v_h, n_seqs);

    ggml_tensor * o_all = build_recurrent_attn(inp, ssm_states_all, qr, k, v, g, beta, state, il); // [S, v_h, n_steps, n_seqs]

    const size_t oesz = ggml_element_size(o_all);
    ggml_tensor * o = ggml_view_3d(ctx0, o_all, v_d, v_h, T,
            S*oesz, nh*v_h*S*oesz, (nh - 1)*v_h*S*oesz);
    o = ggml_cont(ctx0, o);
    cb(o, "gdp_out", il);

    // Mamba2 gated RMSNorm per head: norm(o * silu(gate))
    ggml_tensor * gate = build_lora_mm(layer.m5_gdp_gate, cur);
    gate = ggml_reshape_3d(ctx0, gate, v_d, v_h, T);
    o = ggml_mul(ctx0, o, ggml_silu(ctx0, gate));
    o = ggml_rms_norm(ctx0, o, hparams.f_norm_rms_eps);
    o = ggml_mul(ctx0, o, ggml_reshape_2d(ctx0, layer.ssm_norm, v_d, v_h));

    o = ggml_reshape_2d(ctx0, o, v_d*v_h, T);
    return build_lora_mm(layer.ssm_out, o);
}

ggml_tensor * llama_model_mistral5::graph::build_mqa_dsa(llm_graph_input_attn_kv * inp, const llama_kv_cache_context * mctx_idx,
        ggml_tensor * cur, const llama_layer & layer, int il) {
    const int64_t n_embd_head = hparams.n_embd_head_k();
    const int64_t n_head_i    = hparams.n_head(il);
    const int64_t n_head_kv_i = hparams.n_head_kv(il);

    ggml_tensor * Qcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, cur), n_embd_head, n_head_i,    n_tokens);
    ggml_tensor * Kcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, cur), n_embd_head, n_head_kv_i, n_tokens);
    ggml_tensor * Vcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, cur), n_embd_head, n_head_kv_i, n_tokens);

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    if (hparams.indexer_top_k == 0 || mctx_idx == nullptr || layer.indexer_attn_q_b == nullptr) {
        return build_attn(inp, layer.wo, nullptr, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }

    // DSA: score = sum_h w_h relu(q_h . k), keep the top_k cells (all of them while the cache is smaller)
    const int64_t ih = hparams.indexer_n_head;
    const int64_t id = hparams.indexer_head_size;

    ggml_tensor * qin = build_norm(cur, layer.indexer_q_norm, layer.indexer_q_norm_b, LLM_NORM, il);
    ggml_tensor * iq  = ggml_reshape_3d(ctx0, build_lora_mm(layer.indexer_attn_q_b, qin), id, ih, n_tokens);

    ggml_tensor * ik = build_lora_mm(layer.indexer_attn_k, cur);
    ik = build_norm(ik, layer.indexer_k_norm, layer.indexer_k_norm_b, LLM_NORM, il);
    ik = ggml_reshape_3d(ctx0, ik, id, 1, n_tokens);
    cb(ik, "indexer_k", il);

    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, ik, inp->get_k_idxs(), il));

    ggml_tensor * iw = build_lora_mm(layer.indexer_proj, cur);
    iw = ggml_scale(ctx0, iw, 1.0f / sqrtf(float(id * ih)));

    ik = mctx_idx->get_k(ctx0, il);

    const int64_t n_stream = ik->ne[3];
    iq = ggml_view_4d(ctx0, iq, id, ih, n_tokens/n_stream, n_stream, iq->nb[1], iq->nb[2], iq->nb[3]/n_stream, 0);
    iw = ggml_view_4d(ctx0, iw, ih, n_tokens/n_stream, 1, n_stream, iw->nb[1], iw->nb[2]/n_stream, iw->nb[2]/n_stream, 0);

    ggml_tensor * kq_mask = inp->self_attn_mask.raw;
    ggml_tensor * kq_mask_f16 = kq_mask->type == GGML_TYPE_F16 ? kq_mask : ggml_cast(ctx0, kq_mask, GGML_TYPE_F16);

    ggml_tensor * score = ggml_lightning_indexer(ctx0, iq, ik, iw, kq_mask_f16);
    cb(score, "indexer_score", il);

    const int64_t n_top_k = std::min<int64_t>(score->ne[0], hparams.indexer_top_k);
    ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_top_k));
    cb(top_k, "indexer_top_k", il);

    ggml_tensor * sel = build_top_k_mask(kq_mask, top_k, il);
    cb(sel, "kq_mask_dsa", il);

    // store K/V and attend over the selected cells
    ggml_build_forward_expand(gf, Qcur);
    ggml_build_forward_expand(gf, Vcur);
    ggml_build_forward_expand(gf, Kcur);

    const auto * mctx_cur = inp->mctx;
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));

    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    const int64_t n_stream_kv = k->ne[3];
    sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream_kv, 1, n_stream_kv);

    ggml_tensor * out = build_attn_mha(Qcur, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_top_k, kq_scale, il);
    cb(out, "kqv_out", il);

    return build_lora_mm(layer.wo, out);
}

ggml_tensor * llama_model_mistral5::graph::build_latent_moe(ggml_tensor * rx, ggml_tensor * sx, const llama_layer & layer, int il) {
    // the router and the experts read the shortcut input, the experts in the latent space
    ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, rx);
    cb(logits, "ffn_moe_logits", il);

    ggml_tensor * latent = build_lora_mm(layer.ffn_routed_down, rx);

    ggml_tensor * moe_out = build_moe_ffn(latent,
        nullptr,
        layer.ffn_up_exps,
        nullptr,
        layer.ffn_down_exps,
        layer.ffn_exp_probs_b,
        n_expert, n_expert_used,
        LLM_FFN_RELU_SQR_TANH, hparams.expert_weights_norm,
        hparams.expert_weights_scale,
        LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
        il,
        logits);
    cb(moe_out, "ffn_moe_out", il);

    moe_out = build_norm(moe_out, layer.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    moe_out = build_lora_mm(layer.ffn_routed_up, moe_out);

    ggml_tensor * sh = build_sqrelu_ffn(sx, layer.ffn_up_shexp, layer.ffn_down_shexp, il);
    cb(sh, "ffn_shexp", il);

    return ggml_add(ctx0, moe_out, sh);
}

llama_model_mistral5::graph::graph(const llm_graph_params & params) : graph(params, true) {}

llama_model_mistral5::graph::graph(const llm_graph_params & params, bool build) :
    llm_build_delta_net_base(params) {
    if (!build) {
        return;
    }
    const int64_t W = hparams.m5_n_wide;

    auto * inp = build_inp_mem_hybrid();

    // mistral5 always builds llama_memory_hybrid_idx; the indexer cache is absent without DSA tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "inp_embd", -1);

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as W copies of the embedding: [W, E, T]
    ggml_tensor * R = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inpL, 1, n_embd, n_tokens), W, n_embd, n_tokens, 1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const uint8_t ffn = hparams.m5_ffn_type[il];

        ggml_tensor * R_in = R;

        if (ffn != 1) {
            ggml_tensor * x = wide_read(R, layer.m5_attn_read);
            x = build_norm(x, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(x, "attn_norm", il);

            ggml_tensor * u = hparams.is_recr(il)
                ? build_gdp(inp->get_recr(), x, layer, il)
                : build_mqa_dsa(inp->get_attn(), mctx_idx, x, layer, il);
            cb(u, "mixer_out", il);

            R = wide_write(R, u, layer.m5_attn_write, layer.m5_attn_retain);
        }

        if (ffn == 1) {
            ggml_tensor * x = wide_read(R, layer.m5_ffn_read);
            x = build_norm(x, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
            ggml_tensor * u = build_sqrelu_ffn(x, layer.ffn_up, layer.ffn_down, il);
            cb(u, "ffn_out", il);
            R = wide_write(R, u, layer.m5_ffn_write, layer.m5_ffn_retain);
        } else if (ffn == 2) {
            ggml_tensor * rx = wide_read(R_in, layer.m5_moe_sc_read);
            rx = build_norm(rx, layer.m5_moe_sc_norm, nullptr, LLM_NORM_RMS, il);
            ggml_tensor * sx = wide_read(R, layer.m5_ffn_read);
            sx = build_norm(sx, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
            ggml_tensor * u = build_latent_moe(rx, sx, layer, il);
            cb(u, "ffn_out", il);
            R = wide_write(R, u, layer.m5_ffn_write, layer.m5_ffn_retain);
        }

        cb(R, "wide_residual", il);
    }

    ggml_tensor * cur = wide_read(R, model.output_wide_read);
    if (crop_before_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    // the MTP head reads the normed trunk output
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

llama_model_mistral5::graph_mtp::graph_mtp(const llm_graph_params & params) : graph(params, false) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "mistral5 MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.shared_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * tok_embd = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, inp->tokens) : inp->embd;
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * h_norm = build_norm(h,        layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * x = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0));
    cb(x, "mtp_eh_proj", il);

    // the router and the experts read the block input (shortcut), as in the trunk
    ggml_tensor * rx = build_norm(x, layer.m5_moe_sc_norm, nullptr, LLM_NORM_RMS, il);

    ggml_tensor * cur = build_norm(x, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cur = build_mqa_dsa(inp_hyb->get_attn(), mctx_hyb->get_idx(), cur, layer, il);
    x = ggml_add(ctx0, x, cur);
    cb(x, "mtp_attn_residual", il);

    ggml_tensor * sx = build_norm(x, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
    cur = build_latent_moe(rx, sx, layer, il);
    x = ggml_add(ctx0, x, cur);
    cb(x, "mtp_ffn_residual", il);

    cur = build_norm(x, layer.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, -1);

    // the next draft step reads this as its h
    ggml_tensor * out = inp_out_ids ? ggml_get_rows(ctx0, cur, inp_out_ids) : cur;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? out : cur;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    cb(out, "result_norm", -1);
    res->t_embd = out;

    out = build_lora_mm(model.output, out);
    cb(out, "result_output", -1);
    res->t_logits = out;

    ggml_build_forward_expand(gf, out);
}
