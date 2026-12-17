"""The 16 GB default: Gemma 4 26B-A4B UD-IQ2_M with its drafter, the image projector on the CPU.

Evidence (2026-12-16/17, a 16 GB M4 whose Metal working set is 12 GiB): the 14-task regression set
passed 28/28 in 7.6-8.6 min on this quant against 27 min for Qwen 3.8 27B IQ2_XXS. With projector,
drafter and model all on the GPU, Metal ran out of memory mid-request at 32K and 64K windows; with
the projector on the CPU everything ran (12.56 GB in use at a 57K prompt, image read correctly).
"""
from __future__ import annotations

import pytest

from localcode import fit, models_catalog as catalog
from localcode.chip import parse_chip
from localcode.placement import Layout, estimate_layout, plan

GEMMA_Q2 = "gemma-4-26B-A4B-it-UD-IQ2_M.gguf"
# Bytes measured from the GGUF headers of the published file.
Q2_BYTES = 10_014_755_296
DRAFTER_GB, PROJECTOR_GB = 0.46, 1.2

EXPECTED = {8: "gemma-12b", 16: "gemma-q2", 18: "gemma-q2", 24: "qwen", 32: "qwen",
            48: "gemma-q8", 64: "qwen-q8", 128: "qwen-q8"}


@pytest.fixture(autouse=True)
def _emulated(monkeypatch):
    # Every size here is emulated: never this Mac's own Metal value.
    monkeypatch.setattr(fit, "_physical_ram_gb", lambda: None)


@pytest.mark.parametrize("ram,key", sorted(EXPECTED.items()))
def test_recommendation_per_mac_size(ram, key):
    assert catalog.recommend(ram, chip=parse_chip("")).key == key


@pytest.mark.parametrize("ram,key", sorted(EXPECTED.items()))
def test_recommendation_with_tier_emulation(ram, key, monkeypatch):
    # The eval knob: every RAM-derived choice follows LOCALCODE_RAM_GB.
    monkeypatch.setenv("LOCALCODE_RAM_GB", str(ram))
    assert catalog.recommend(chip=parse_chip("")).key == key


@pytest.mark.parametrize("brand,cores", [("Apple M1", 8), ("Apple M2", 10), ("Apple M4", 10), ("Apple M5", 10)])
def test_16_gb_base_chips_get_the_26b(brand, cores):
    # 3.8B active parameters: fast enough on every base chip, unlike the dense models.
    pick = catalog.recommend(16, chip=parse_chip(brand, cores, 16))
    assert pick.key == "gemma-q2"
    assert catalog.decode_tok_s(pick.size_gb, pick.name, parse_chip(brand, cores, 16).bandwidth_gbps) >= catalog.MIN_USABLE_DECODE_TOK_S


def test_16_gb_mac_with_the_smaller_working_set_keeps_the_12b(monkeypatch):
    # A Mac whose Metal working set is 2/3 of 16 GB (10.67 GiB) cannot hold the 26B on the GPU even
    # without its projector, so it is not recommended there.
    monkeypatch.setattr(fit, "gpu_budget_gib", lambda ram: ram * 2 / 3)
    assert catalog.recommend(16, chip=parse_chip("")).key == "gemma-12b"
    p = plan(estimate_layout(GEMMA_Q2, Q2_BYTES), 16, GEMMA_Q2, extras_gb=PROJECTOR_GB, drafter_gb=DRAFTER_GB)
    assert p.where != "gpu"


def test_16_gb_launch_keeps_model_and_drafter_on_the_gpu_and_the_projector_on_the_cpu():
    lay = Layout(total=Q2_BYTES, lazy=0, experts=(270_000_000,) * 30, exact=True)
    p = plan(lay, 16, GEMMA_Q2, extras_gb=PROJECTOR_GB, drafter_gb=DRAFTER_GB)
    assert (p.where, p.fit, p.drafter, p.projector_cpu, p.n_cpu_moe) == ("gpu", "fits", True, True, 0)
    # Measured: model + drafter + projector on the GPU ran out of Metal memory. The plan must not
    # put all three there.
    assert fit.fit(Q2_BYTES / 1e9 + DRAFTER_GB + PROJECTOR_GB, 16, GEMMA_Q2) == "too_big"


@pytest.mark.parametrize("ram", [24, 32, 48, 64, 128])
def test_larger_macs_keep_the_projector_on_the_gpu(ram):
    lay = Layout(total=Q2_BYTES, lazy=0, experts=(270_000_000,) * 30, exact=True)
    p = plan(lay, ram, GEMMA_Q2, extras_gb=PROJECTOR_GB, drafter_gb=DRAFTER_GB)
    assert (p.where, p.drafter, p.projector_cpu) == ("gpu", True, False)


def test_projector_moves_to_the_cpu_before_experts_do():
    # A model that fits without its projector never splits experts for it.
    lay = Layout(total=Q2_BYTES, lazy=0, experts=(270_000_000,) * 30, exact=True)
    p = plan(lay, 16, GEMMA_Q2, extras_gb=PROJECTOR_GB)
    assert p.where == "gpu" and p.projector_cpu and p.n_cpu_moe == 0


def test_launch_command_keeps_the_projector_on_the_cpu(tmp_path, monkeypatch):
    from localcode.placement import Plan
    from localcode.ui import server_cmd
    gguf = tmp_path / GEMMA_Q2
    gguf.write_bytes(b"")
    projector = tmp_path / "mmproj-gemma-4-26B-A4B-F16.gguf"
    projector.write_bytes(b"")
    monkeypatch.setattr(server_cmd, "launch_plan", lambda g, ram: Plan("gpu", fit="fits", projector_cpu=True))
    monkeypatch.setattr(server_cmd, "validate_model_memory", lambda *a, **k: None)
    monkeypatch.setattr(server_cmd, "mmproj_for", lambda g: projector)
    cmd = server_cmd.server_command(str(gguf), 8080)
    assert cmd[cmd.index("--mmproj") + 1] == str(projector)
    assert "--no-mmproj-offload" in cmd
    monkeypatch.setattr(server_cmd, "launch_plan", lambda g, ram: Plan("gpu", fit="fits"))
    assert "--no-mmproj-offload" not in server_cmd.server_command(str(gguf), 8080)


def test_measured_gemma_26b_overhead_is_below_the_old_figure():
    # 2026-12-17 Metal allocation log at 64K: KV 839 + compute 424 + drafter compute 413 + projector
    # compute 151 MiB = 1.9 GB. Larger windows on larger Macs add per token.
    assert fit.runtime_overhead_gb(GEMMA_Q2, 10.0) == pytest.approx(1.9)
    assert fit._launch_overhead_gb(GEMMA_Q2, 10.0, 16) == pytest.approx(1.9)
    assert fit._launch_overhead_gb(GEMMA_Q2, 10.0, 128) > fit._launch_overhead_gb(GEMMA_Q2, 10.0, 48) > 1.9


def test_curated_entry_matches_the_published_file():
    c = catalog.by_key("gemma-q2")
    assert c.filename == GEMMA_Q2 and c.size_bytes == Q2_BYTES
    assert c.drafter is catalog.DRAFTER_GEMMA_26B and c.mmproj_filename
