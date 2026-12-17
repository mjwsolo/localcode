"""Where a model's weights go: all on the GPU, experts split onto the CPU, or too big (localcode.placement)."""
from __future__ import annotations

import struct
from pathlib import Path

import pytest

from localcode import placement
from localcode.placement import Layout, estimate_layout, layout_from_headers, plan

GB = 1_000_000_000


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, tensors: list[tuple[str, int]], arch: str = "qwen4exp") -> None:
    """A GGUF whose tensors have the given byte sizes (data is sparse zeros)."""
    kvs = _s("general.architecture") + struct.pack("<I", 8) + _s(arch)
    infos = b""
    offset = 0
    for name, size in tensors:
        infos += _s(name) + struct.pack("<I", 1) + struct.pack("<Q", size) + struct.pack("<I", 0) + struct.pack("<Q", offset)
        offset += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + kvs + infos
    head += b"\0" * (-len(head) % 32)
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(len(head) + offset)


def test_headers_separate_experts_and_on_demand_tables(tmp_path):
    first = tmp_path / "Qwen4-35B-A3B-X-IQ2_S-00001-of-00002.gguf"
    write_gguf(first, [("token_embd.weight", 1000), ("blk.0.attn_q.weight", 500),
                       ("blk.0.ffn_gate_exps.weight", 3000), ("blk.0.ffn_down_exps.weight", 3000),
                       ("blk.1.ffn_up_exps.weight", 4000), ("blk.1.ffn_gate_shexp.weight", 200)])
    # A per-layer embedding table over 4 GiB is read from disk on demand (--lazy-mode auto).
    write_gguf(first.with_name("Qwen4-35B-A3B-X-IQ2_S-00002-of-00002.gguf"),
               [("per_layer_token_embd.weight", 5 << 30)])
    lay = layout_from_headers(first)
    assert lay.exact and lay.lazy == 5 << 30
    assert lay.experts == (6000, 4000)          # shared experts stay with the layer
    assert lay.resident == lay.total - (5 << 30)


def test_small_per_layer_table_stays_resident(tmp_path):
    f = tmp_path / "m.gguf"
    write_gguf(f, [("per_layer_token_embd.weight", 1 << 20), ("blk.0.ffn_up_exps.weight", 100)])
    assert layout_from_headers(f).lazy == 0


def test_estimate_counts_the_qwen4_last_shard_as_on_demand():
    lay = estimate_layout("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 35 * GB, (13 * GB, 22 * GB))
    assert lay.lazy == 22 * GB and not lay.exact
    assert sum(lay.experts) == pytest.approx(13 * GB * 0.78, rel=1e-3)
    # Dense or unmeasured families get no experts, so they never split.
    assert estimate_layout("gemma-4-12b-it-Q4_K_M.gguf", 7 * GB).experts == ()


def _qwen4(resident_gb=13.4, lazy_gb=21.8, layers=41, expert_share=0.787):
    per = int(resident_gb * GB * expert_share / layers)
    return Layout(total=int((resident_gb + lazy_gb) * GB), lazy=int(lazy_gb * GB), experts=(per,) * layers, exact=True)


NAME = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"


def test_fits_the_gpu_when_it_can_and_never_counts_the_on_demand_table():
    # 13.4 GB + 0.9 image + 2.0 drafter + 4.5 run time = 20.8 <= 21.33 - 0.5 on 32 GB.
    p = plan(_qwen4(), 32, NAME, extras_gb=0.9, drafter_gb=2.0)
    assert p.where == "gpu" and p.n_cpu_moe == 0


def test_16_gb_streams_qwen4_experts_into_a_pool_sized_from_the_mac(monkeypatch):
    monkeypatch.setattr(placement, "pool_supported", lambda *a: True)
    lay = _qwen4()
    p = plan(lay, 16, NAME, extras_gb=0.9, drafter_gb=2.0)
    assert p.where == "split" and p.pool_mib > 0 and p.n_cpu_moe == 0 and p.stream_gib == 0
    from localcode.fit import FIT_MARGIN_GB, gpu_budget_gb
    # Weights outside the experts, the projector, the split overhead and the pool fill the 16 GB budget.
    base = lay.resident / GB + 0.9 - sum(lay.experts) / GB
    used = base + 2.0 + p.pool_mib * (1 << 20) / GB
    assert used <= gpu_budget_gb(16) - FIT_MARGIN_GB < used + 0.01
    assert p.cpu_bytes == sum(lay.experts) - p.pool_mib * (1 << 20)
    # A bigger Mac gets a bigger pool, never past the experts themselves.
    bigger = plan(lay, 24, NAME, extras_gb=0.9)
    assert bigger.pool_mib > p.pool_mib and bigger.pool_mib * (1 << 20) <= sum(lay.experts)
    from localcode.ui.server_cmd import split_experts
    profile = placement.pool_profile(NAME)
    assert profile is not None and profile.is_file()
    out = split_experts(["llama-server", "-b", "2048", "-ub", "512", "--spec-type", "draft-mtp"], 0, None,
                        0, p.pool_mib, profile)
    assert out[out.index("--moe-stream-cache") + 1] == f"{p.pool_mib}M"
    assert out[out.index("--moe-stream-hot") + 1] == str(profile)
    assert "--moe-stream-direct" in out and "--n-cpu-moe" not in out and "--spec-type" not in out


# (layers incl. MTP, experts per layer) of each family's GGUFs, from their headers
PROFILE_SHAPES = {"Qwen4-35B-A3B": (41, 256), "Qwen3.6-35B-A3B": (40, 256), "gemma-4-26B-A4B": (30, 128)}


@pytest.mark.parametrize("family", placement.POOL)
def test_expert_profile_matches_the_family(family):
    path = placement.pool_profile(f"{family}-UD-Q4_K_XL.gguf")
    assert path is not None and path.name == f"{family}.txt"
    text = path.read_text().split("\n")
    assert text[0] == "localcode-expert-profile 1"
    n_layer, n_expert = map(int, text[1].split())
    assert (n_layer, n_expert) == PROFILE_SHAPES[family]
    rows = [r.split() for r in text[2:] if r.strip()]
    assert len(rows) == n_layer and all(len(r) == n_expert + 1 and int(r[0]) < n_layer for r in rows)
    assert sum(int(x) for r in rows for x in r[1:]) > 0


def test_families_without_a_profile_have_none():
    assert placement.pool_profile("diffusiongemma-26B-A4B-it-Q4_K_M.gguf") is None
    assert placement.pool_profile("North-Mini-Code-1.0-UD-Q4_K_M.gguf") is None


def test_pool_refused_when_it_would_hold_too_few_experts():
    # 10 GB of weights outside the experts leaves no useful pool on 16 GB.
    lay = Layout(total=30 * GB, lazy=0, experts=(GB // 2,) * 40, exact=True)
    assert plan(lay, 16, NAME).where == "too_big"


def test_16_gb_splits_the_first_layers_experts_without_the_drafter(monkeypatch):
    monkeypatch.setattr(placement, "POOL", ())        # a family without a routing profile
    p = plan(_qwen4(), 16, NAME, extras_gb=0.9, drafter_gb=2.0)
    assert p.where == "split"
    lay = _qwen4()
    # The GPU part (files less the CPU experts, plus 2.0 GB split overhead) fits 16 GB's budget.
    gpu = lay.resident / GB + 0.9 + 2.0 - p.cpu_bytes / GB
    from localcode.fit import FIT_MARGIN_GB, gpu_budget_gb
    room = gpu_budget_gb(16) - FIT_MARGIN_GB        # 12 GiB in GB, the unit of the files
    assert gpu <= room
    # ...and one layer fewer would not: as many layers as fit stay on the GPU.
    assert gpu + lay.experts[0] / GB > room
    assert p.cpu_bytes == sum(lay.experts[: p.n_cpu_moe])


def test_too_big_when_even_all_experts_off_do_not_fit_or_the_file_dwarfs_ram():
    assert plan(_qwen4(resident_gb=24.7, expert_share=0.888), 16, "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                extras_gb=0.9).where == "too_big"          # 25.6 GB > 1.3 x 16
    dense = Layout(total=30 * GB, lazy=0)
    assert plan(dense, 16, "Qwen3.8-27B-Q8_0.gguf").where == "too_big"


def test_unmeasured_families_never_split():
    lay = Layout(total=20 * GB, lazy=0, experts=(GB // 2,) * 30, exact=True)
    assert plan(lay, 24, "diffusiongemma-26B-A4B-it-Q4_K_M.gguf").where == "too_big"
    assert plan(lay, 24, "Some-Community-MoE-Q4_K_M.gguf").where == "too_big"
    assert plan(lay, 24, "gemma-4-26B-A4B-it-Q4_K_M.gguf").where == "split"


def test_split_command_drops_drafting_and_keeps_experts_file_backed():
    from localcode.ui.server_cmd import split_experts
    cmd = ["llama-server", "--model", "m.gguf", "--model-draft", "d.gguf", "--spec-type", "draft-mtp,ngram-mod",
           "--spec-draft-n-max", "4", "--ctx-size", "65536"]
    out = split_experts(cmd, 26)
    assert out == ["llama-server", "--model", "m.gguf", "--ctx-size", "65536", "--n-cpu-moe", "26", "--no-repack"]


def test_layout_cache_follows_the_file(tmp_path):
    f = tmp_path / "gemma-4-26B-A4B-it-Q4_K_M.gguf"
    write_gguf(f, [("blk.0.ffn_up_exps.weight", 100)])
    assert placement.layout_for_file(f).experts == (100,)
    write_gguf(f, [("blk.0.ffn_up_exps.weight", 300), ("blk.1.ffn_up_exps.weight", 300)])
    assert placement.layout_for_file(f).experts == (300, 300)
    assert placement.layout_for_file(tmp_path / "missing.gguf") is None


def test_split_deepseek_reads_prompts_in_2048_token_batches():
    # Measured 2026-12-15: -ub 512 -> 12.5 tok/s prompt reading, 2048 -> 31.1, replies unchanged.
    from localcode.placement import split_ubatch
    from localcode.ui.server_cmd import split_experts
    assert split_ubatch("DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf") == 2048
    assert split_ubatch("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf") is None
    out = split_experts(["llama-server", "-b", "2048", "-ub", "512"], 22, 2048)
    assert out[out.index("-b") + 1] == "2048" and out[out.index("-ub") + 1] == "2048"
    assert split_experts(["llama-server", "-b", "2048", "-ub", "512"], 22)[4] == "512"


DS = "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf"
# The 1214 1-bit quant: 115.2 GB of routed experts over 43 layers, 7.2 GB outside them, 110.6 GB Engram.
DS_LAYOUT = Layout(total=233 * GB, lazy=int(110.6 * GB), experts=(int(115.2 * GB / 43),) * 43, exact=True)


def test_deepseek_streams_its_experts_on_128_gb():
    # Measured 2026-12-15: a 75 GiB stream cache read prompts 3.7x faster than --n-cpu-moe 22.
    p = plan(DS_LAYOUT, 128, DS)
    assert p.where == "split" and p.stream_gib == 75 and p.n_cpu_moe == 0
    assert p.cpu_bytes == sum(DS_LAYOUT.experts) - 75 * (1 << 30)
    from localcode.ui.server_cmd import split_experts
    out = split_experts(["llama-server", "-b", "2048", "-ub", "512", "--spec-type", "draft-mtp"], 0, 2048, p.stream_gib)
    assert out[out.index("--moe-stream-cache") + 1] == "75" and "--moe-stream-direct" in out
    assert "--n-cpu-moe" not in out and "--spec-type" not in out
    assert out[out.index("-ub") + 1] == "2048"


def test_streaming_is_only_used_where_it_was_measured():
    assert placement.stream_cache_gib(DS_LAYOUT, 96, DS) == 0      # smaller Macs are unmeasured
    assert plan(DS_LAYOUT, 96, DS).stream_gib == 0
    lay = Layout(total=20 * GB, lazy=0, experts=(GB // 2,) * 30, exact=True)
    assert placement.stream_cache_gib(lay, 128, "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf") == 0


def test_cpu_cutoff_counts_dense_leading_blocks(tmp_path):
    # A two-expert-layer model with a dense first block, like North and Laguna.
    f = tmp_path / "North-Mini-Code-Q4.gguf"
    write_gguf(f, [("blk.0.attn_q.weight", 100), ("blk.1.ffn_up_exps.weight", 300),
                   ("blk.2.ffn_down_exps.weight", 500)])
    assert layout_from_headers(f).experts == (0, 300, 500)
    for name in ("North-Mini-Code-Q4.gguf", "Laguna-XS-Q4.gguf"):
        assert estimate_layout(name, 12 * GB).experts[0] == 0
        lay = Layout(12*GB, 0, (0, 9*GB, GB), True)
        result = plan(lay, 16, name)
        assert result.where == "split" and result.n_cpu_moe == 2
        assert result.cpu_bytes == 9 * GB


def test_reject_definite_overflow_before_command_creation():
    from localcode.ui.server_cmd import validate_model_memory
    with pytest.raises(ValueError, match="Insufficient RAM"):
        validate_model_memory("does-not-exist.gguf", 16, placement.Plan("too_big"))


def test_pool_too_small_keeps_the_cpu_split(monkeypatch):
    from localcode import fit
    monkeypatch.setattr(fit, "gpu_budget_gb", lambda ram_gb: 10.0)
    # A family with a profile whose pool would hold under POOL_MIN_SHARE of its experts still loads, split.
    lay = Layout(total=int(17.6 * GB), lazy=0, experts=(int(15.8 * GB / 24),) * 24, exact=True)
    name = "Qwen4-35B-A3B-test-Q4_K_XL-00001-of-00002.gguf"
    assert placement.pool_plan(lay, 16, name, extras_gb=3.0) is None
    p = plan(lay, 16, name, extras_gb=3.0)
    assert p.where == "split" and p.pool_mib == 0 and p.n_cpu_moe > 0


def test_pool_only_family_does_not_split(monkeypatch):
    from localcode import fit
    monkeypatch.setattr(fit, "gpu_budget_gb", lambda ram_gb: 10.0)
    lay = Layout(total=int(17.6 * GB), lazy=0, experts=(int(15.8 * GB / 24),) * 24, exact=True)
    name = "Qwen4-35B-A3B-test-Q4_K_XL-00001-of-00002.gguf"
    monkeypatch.setattr(placement, "POOL_ONLY", ("Qwen4-35B-A3B",))
    assert plan(lay, 16, name, extras_gb=3.0).where == "too_big"


def test_scaled_families_need_a_server_that_streams_scales(monkeypatch, tmp_path):
    # Gemma 4's experts carry per-expert scales: a server with the pool but without patch 0046 would
    # keep them off the stream and load every expert onto the GPU.
    import localcode.bootstrap as bootstrap
    pool_only, both = tmp_path / "pool-server", tmp_path / "scales-server"
    pool_only.write_bytes(b"\0--moe-stream-hot FILE\0" * 1000)
    both.write_bytes(b"\0--moe-stream-hot FILE\0moe-stream-scales: %s\0" * 1000)
    monkeypatch.setattr(bootstrap, "_turboquant_binary_path", lambda: pool_only)
    assert placement.pool_supported("Qwen3.6-35B-A3B-UD-IQ2_M.gguf") is True
    assert placement.pool_supported("gemma-4-26B-A4B-it-UD-IQ3_S.gguf") is False
    monkeypatch.setattr(bootstrap, "_turboquant_binary_path", lambda: both)
    assert placement.pool_supported("gemma-4-26B-A4B-it-UD-IQ3_S.gguf") is True
