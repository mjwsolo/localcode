"""KV sizing reads the per-layer layout: Gemma 4 sliding windows, Qwen 3.5+ hybrids."""
from localcode.runtime import LocalCodeRuntimeGateway, RuntimeConfig, _kv_layers


def gateway_with(meta):
    g = LocalCodeRuntimeGateway(RuntimeConfig())
    g._gguf_kv_meta = lambda *_a, **_k: meta
    g._effective_kv_dtypes = lambda *_a, **_k: ("q8_0", "q8_0")
    return g


def test_gemma4_only_full_attention_layers_grow_with_context():
    # Gemma 4 12B: 48 layers, 5 sliding (8 heads x 256) then 1 global (1 head x 512).
    found = {"kv_heads_list": [8, 8, 8, 8, 8, 1], "swa_pattern": [True] * 5 + [False],
             "sliding_window": 1024, "head_dim_swa": 256, "value_head_dim_swa": 256}
    layers = _kv_layers(48, 8, 512, 512, found)
    assert len(layers) == 48
    assert sum(1 for *_x, sliding in layers if not sliding) == 8
    meta = {"n_layers": 48, "n_kv_heads": 8, "head_dim": 512, "value_head_dim": 512, "layers": layers, "sliding_window": 1024}
    g = gateway_with(meta)
    q8 = g._KV_DTYPE_BYTES["q8_0"]
    assert g._kv_bytes_per_token("m.gguf") == 8 * 1 * (512 * q8 + 512 * q8)
    # Sliding layers are a fixed block: window plus a batch, with a copy per checkpoint.
    fixed = g._kv_fixed_bytes("m.gguf")
    assert fixed == int(40 * 8 * (256 * q8 + 256 * q8) * (1024 + 2048) * 5)
    # Far below the old estimate: all 48 layers as full attention with 16 heads.
    assert g._kv_bytes_per_token("m.gguf") < 48 * 16 * 1024 * q8 / 50


def test_qwen_hybrid_keeps_kv_on_every_fourth_layer_and_counts_its_state():
    found = {"full_attention_interval": 4}
    layers = _kv_layers(40, 2, 256, 256, found)
    assert len(layers) == 10 and all(not sliding for *_x, sliding in layers)
    meta = {"n_layers": 40, "n_kv_heads": 2, "head_dim": 256, "value_head_dim": 256, "layers": layers,
            "recurrent_state_bytes": 30 * 4096 * (128 + 4) * 4}
    g = gateway_with(meta)
    q8 = g._KV_DTYPE_BYTES["q8_0"]
    assert g._kv_bytes_per_token("m.gguf") == 10 * 2 * (256 * q8 + 256 * q8)
    assert g._kv_fixed_bytes("m.gguf") == 30 * 4096 * 132 * 4 * 5


def test_plain_models_are_unchanged():
    layers = _kv_layers(32, 8, 128, 128, {})
    assert len(layers) == 32
    meta = {"n_layers": 32, "n_kv_heads": 8, "head_dim": 128, "value_head_dim": 128}
    g = gateway_with(meta)
    q8 = g._KV_DTYPE_BYTES["q8_0"]
    assert g._kv_bytes_per_token("m.gguf") == 8 * (32 * 128 * q8 + 32 * 128 * q8)
    assert g._kv_fixed_bytes("m.gguf") == 0


def _write_gguf_header(path, kvs):
    """A GGUF with metadata only (no tensors): enough for the header reader."""
    import struct
    out = [b"GGUF", struct.pack("<I", 3), struct.pack("<Q", 0), struct.pack("<Q", len(kvs))]
    for key, (vtype, value) in kvs.items():
        kb = key.encode()
        out += [struct.pack("<Q", len(kb)), kb, struct.pack("<I", vtype)]
        if vtype == 8:
            vb = value.encode()
            out += [struct.pack("<Q", len(vb)), vb]
        else:
            out.append(struct.pack({4: "<I", 7: "<?"}[vtype], value))
    path.write_bytes(b"".join(out))


def _qwen38_like(path, loopres):
    kvs = {
        "general.architecture": (8, "qwen35"),
        "qwen35.block_count": (4, 64),
        "qwen35.embedding_length": (4, 5120),
        "qwen35.attention.head_count": (4, 24),
        "qwen35.attention.head_count_kv": (4, 4),
        "qwen35.attention.key_length": (4, 256),
        "qwen35.attention.value_length": (4, 256),
        "qwen35.ssm.conv_kernel": (4, 4),
        "qwen35.ssm.state_size": (4, 128),
        "qwen35.ssm.inner_size": (4, 6144),
        "qwen35.full_attention_interval": (4, 4),
    }
    if loopres:
        # Sabi-Noema 1.5: the middle 32 layers run twice, each pass with its own cache and state
        kvs.update({"qwen35.loopres.num_loops": (4, 2), "qwen35.loopres.max_loops": (4, 3),
                    "qwen35.loopres.loop_start": (4, 16), "qwen35.loopres.loop_end": (4, 48),
                    "qwen35.loopres.exit_attn": (7, True)})
    _write_gguf_header(path, kvs)
    return LocalCodeRuntimeGateway(RuntimeConfig())._gguf_kv_meta(str(path))


def test_loopres_passes_keep_their_own_cache_and_state(tmp_path):
    plain = _qwen38_like(tmp_path / "qwen.gguf", loopres=False)
    looped = _qwen38_like(tmp_path / "sabi.gguf", loopres=True)
    assert len(plain["layers"]) == 16
    # 8 of the 16 attention layers sit in [16, 48): llama.cpp logs 24 KV layers for Sabi
    assert len(looped["layers"]) == 24
    per_layer_state = 6144 * (128 + 4) * 4
    assert plain["recurrent_state_bytes"] == 48 * per_layer_state
    assert looped["recurrent_state_bytes"] == (48 + 24) * per_layer_state
    g = LocalCodeRuntimeGateway(RuntimeConfig())
    g._effective_kv_dtypes = lambda *_a, **_k: ("f16", "f16")
    assert g._kv_bytes_per_token(str(tmp_path / "sabi.gguf")) == 1.5 * g._kv_bytes_per_token(str(tmp_path / "qwen.gguf"))


def test_loopres_with_one_pass_is_plain():
    found = {"full_attention_interval": 4, "loopres_num_loops": 1, "loopres_loop_start": 16, "loopres_loop_end": 48}
    assert len(_kv_layers(64, 4, 256, 256, found)) == 16
