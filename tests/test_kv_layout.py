"""KV sizing reads the per-layer layout: Gemma 4 sliding windows, Qwen 3.5+ hybrids."""
import platform

import pytest

from localcode.runtime import LocalCodeRuntimeGateway, RuntimeConfig, _kv_layers


def gateway_with(meta):
    g = LocalCodeRuntimeGateway(RuntimeConfig())
    g._gguf_kv_meta = lambda *_a, **_k: meta
    g._effective_kv_dtypes = lambda *_a, **_k: ("q8_0", "q8_0")
    g._system_ram_gb = lambda: 16
    return g


@pytest.mark.parametrize("system, rows", [("Darwin", 1536), ("Linux", 1280)])
def test_gemma4_only_full_attention_layers_grow_with_context(monkeypatch, system, rows):
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.delenv("LOCALCODE_CTX_CHECKPOINTS", raising=False)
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
    # Window + physical batch (512 on Mac, 128 on Linux), padded to 256 rows, plus four copies.
    fixed = g._kv_fixed_bytes("m.gguf")
    assert fixed == int(40 * 8 * (256 * q8 + 256 * q8) * rows * 5)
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


def test_checkpoint_copies_scale_with_ram_and_are_counted():
    # Qwen 4 35B: one checkpoint is 86.5 MiB. 4 copies were evicted constantly; bigger
    # Macs keep about 2% of RAM worth, 4 to 16, and the memory budget counts them.
    state = int(86.5 * 1024**2)
    meta = {"n_layers": 40, "n_kv_heads": 2, "head_dim": 256, "value_head_dim": 256,
            "layers": _kv_layers(40, 2, 256, 256, {"full_attention_interval": 4}), "recurrent_state_bytes": state}
    g = gateway_with(meta)
    expected = {16: 4, 36: 4, 48: 11, 64: 15, 128: 16}
    for ram, copies in expected.items():
        g._system_ram_gb = lambda ram=ram: ram
        assert g._checkpoint_copies("m.gguf") == copies, ram
        assert g._kv_fixed_bytes("m.gguf") == state * (1 + copies)


def test_plain_models_have_no_checkpoint_cost():
    g = gateway_with({"n_layers": 32, "n_kv_heads": 8, "head_dim": 128, "value_head_dim": 128})
    g._system_ram_gb = lambda: 128
    assert g._checkpoint_bytes("m.gguf") == 0
    assert g._kv_fixed_bytes("m.gguf") == 0


def test_integer_pattern_matches_muse_and_dense_first():
    found = {"sliding_window": 2048, "swa_pattern": 4}
    layers = _kv_layers(52, 2, 128, 128, found)
    assert sum(sliding for *_, sliding in layers) == 39
    assert [row[3] for row in layers[:4]] == [True, True, True, False]
    found["dense_first"] = True
    assert [row[3] for row in _kv_layers(4, 1, 128, 128, found)] == [False, True, True, True]
    found["swa_pattern"] = 0
    assert all(row[3] for row in _kv_layers(5, 1, 128, 128, found))


def test_swa_uses_padded_ubatch_and_checkpoint_override(monkeypatch):
    g = gateway_with({"layers": [(1, 256, 256, True)], "sliding_window": 513})
    g._launch_ubatch = 512
    row = 512 * g._KV_DTYPE_BYTES["q8_0"]
    assert g._checkpoint_bytes("flint") == 1280 * row
    g._launch_ubatch = 2048
    assert g._checkpoint_bytes("flint") == 2816 * row
    monkeypatch.setenv("LOCALCODE_CTX_CHECKPOINTS", "0")
    assert g._kv_fixed_bytes("flint") == 2816 * row


def test_checkpoint_count_tracks_resized_context(monkeypatch):
    monkeypatch.delenv("LOCALCODE_CTX_CHECKPOINTS", raising=False)
    g = gateway_with({})
    g._system_ram_gb = lambda: 128
    cmd = ["server", "--ctx-size", "262144", "--ctx-checkpoints", "4", "--checkpoint-min-step", "2048"]
    g._apply_checkpoints(cmd, "dense")
    assert cmd[-2:] == ["--ctx-checkpoints", "0"] and "--checkpoint-min-step" not in cmd
    cmd[2] = "65536"
    g._apply_checkpoints(cmd, "dense")
    assert cmd.count("--ctx-checkpoints") == 1
    assert cmd[cmd.index("--ctx-checkpoints")+1] == "8"
    assert cmd.count("--checkpoint-min-step") == 1


def test_prompt_cache_scales_with_ram():
    from localcode.runtime import prompt_cache_mib
    # 1/16 of RAM, never above the server's own 8 GiB default.
    assert prompt_cache_mib(16) == 1024
    assert prompt_cache_mib(24) == 1536
    assert prompt_cache_mib(64) == 4096
    assert prompt_cache_mib(128) == 8192
    assert prompt_cache_mib(512) == 8192


def test_kv_shift_only_where_the_server_keeps_it():
    from localcode.runtime import kv_shift_supported
    assert kv_shift_supported(["server"], 0)
    assert not kv_shift_supported(["server", "--mmproj", "p.gguf"], 0)       # multimodal
    assert not kv_shift_supported(["server"], 86 * 1024**2)                  # hybrid / sliding window
