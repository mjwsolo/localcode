"""recommend() weighs the Mac's chip speed, not only its RAM.

Chips are emulated with localcode.chip.parse_chip (pure), never by reading
the machine, so these run the same on any Mac or on CI.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from localcode import chip as chipmod
from localcode import models_catalog as catalog
from localcode.chip import parse_chip


# ── chip parsing ────────────────────────────────────────────────────

@pytest.mark.parametrize("brand,cores,ram,gen,tier,bw", [
    ("Apple M1", 8, 16, "m1", "base", 68.0),
    ("Apple M2 Pro", 19, 32, "m2", "pro", 200.0),
    ("Apple M3 Pro", 18, 36, "m3", "pro", 150.0),
    ("Apple M3 Max", 30, 36, "m3", "max", 300.0),
    ("Apple M3 Max", 40, 48, "m3", "max", 400.0),
    ("Apple M4 Max", 32, 36, "m4", "max", 410.0),
    ("Apple M4 Max", 40, 64, "m4", "max", 546.0),
    ("Apple M5 Max", 32, 36, "m5", "max", 460.0),
    ("Apple M5 Max", 40, 128, "m5", "max", 614.0),
    ("Apple M5 Ultra", 64, 96, "m5", "ultra", 1228.0),
    ("Apple M6", 12, 16, "m6", "base", 153.0),   # 16 GB M6 keeps M5's bus
    ("Apple M6", 12, 24, "m6", "base", 170.0),
])
def test_parse_known_chips(brand, cores, ram, gen, tier, bw):
    c = parse_chip(brand, cores, ram)
    assert (c.generation, c.tier, c.bandwidth_gbps) == (gen, tier, bw)


def test_binned_max_assumed_when_cores_unknown():
    assert parse_chip("Apple M4 Max").bandwidth_gbps == 410.0
    # M1/M2 Max bins share the full bus
    assert parse_chip("Apple M1 Max").bandwidth_gbps == 400.0


def test_unknown_chips_degrade_to_nearest_known():
    # A pro/max tier the newest generation lacks borrows the previous one's.
    assert parse_chip("Apple M6 Pro", None, 48).bandwidth_gbps == 307.0
    assert parse_chip("Apple M6 Max", 40, 64).bandwidth_gbps == 614.0
    # A future generation borrows the latest known figures for its tier.
    assert parse_chip("Apple M9 Pro", None, 48).generation == "m6"
    assert parse_chip("Apple M9 Pro", None, 48).bandwidth_gbps == 307.0
    # An Ultra with no figure is two Max dies.
    assert parse_chip("Apple M4 Ultra", 80, 128).bandwidth_gbps == 2 * 546.0


def test_non_apple_gets_fallback():
    for brand in ("", "Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz", "AMD Ryzen 9 7950X"):
        c = parse_chip(brand)
        assert c.generation == "" and c.bandwidth_gbps == 150.0


def test_gpu_core_count_read_from_ioreg(monkeypatch):
    out = '+-o AGXAcceleratorG17X  <class AGXAccelerator>\n    "gpu-core-count" = 40\n'
    monkeypatch.setattr(chipmod.subprocess, "run",
                        lambda *a, **k: type("R", (), {"stdout": out})())
    assert chipmod._read_gpu_cores() == 40


def test_the_chip_is_read_once(monkeypatch):
    reads = []
    monkeypatch.setattr(chipmod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(chipmod, "_read_brand", lambda: reads.append(1) or "Apple M4 Pro")
    monkeypatch.setattr(chipmod, "_read_gpu_cores", lambda: 20)
    chipmod._this_chip.cache_clear()
    try:
        assert [chipmod.detect_chip(48).generation for _ in range(3)] == ["m4"] * 3
        assert reads == [1]
    finally:
        chipmod._this_chip.cache_clear()


# ── estimator calibration against recorded measurements ─────────────
# llama-bench on an M5 Max (40-core GPU, 614 GB/s), drafter off:
#   Qwen 3.8 27B Q4_K_XL 17.66 GB   28.5 tok/s
#   Gemma 4 12B Q4_K_XL   7.37 GB   59.0 tok/s  
#   Qwen 3.6 35B-A3B Q4  22.36 GB   95-100 tok/s (moe-engine/q4-32gb)
#   Qwen 3.6 35B-A3B Q8  38.45 GB   77-87 tok/s  (llama-rt bench)
# and llama.cpp discussion #4167 (Llama 7B, 6.74 B params) on other chips.

@pytest.mark.parametrize("size_gb,name,bw,measured", [
    (17.66, "Qwen 3.8 27B", 614.0, 28.5),
    (7.37, "Gemma 4 12B", 614.0, 59.0),
    (22.36, "Qwen 3.6 35B-A3B", 614.0, 97.0),
    (38.45, "Qwen 3.6 35B-A3B", 614.0, 82.0),
    (3.83, "Llama 7B", 68.0, 14.15),     # M1, Q4_0
    (7.16, "Llama 7B", 100.0, 12.21),    # M2, Q8_0
    (13.48, "Llama 7B", 150.0, 9.89),    # M3 Pro, F16
    (7.16, "Llama 7B", 273.0, 30.69),    # M4 Pro, Q8_0
    (13.48, "Llama 7B", 546.0, 31.64),   # M4 Max, F16
])
def test_decode_estimate_within_15_percent(size_gb, name, bw, measured):
    est = catalog.decode_tok_s(size_gb, name, bw)
    assert abs(est / measured - 1) <= 0.15, f"{name} {size_gb} GB @ {bw}: est {est:.1f} vs {measured}"


def test_prefill_estimate_matches_m5_max_measurements():
    m5max = parse_chip("Apple M5 Max", 40, 128)
    dense = catalog.prefill_tok_s("Qwen 3.8 27B", m5max)       # measured ~868
    moe = catalog.prefill_tok_s("Qwen 3.6 35B-A3B", m5max)     # measured 2036-2106
    assert 700 <= dense <= 1000
    assert 1700 <= moe <= 2500


# ── recommend() ─────────────────────────────────────────────────────

def _dense_first(monkeypatch):
    """Rank the dense Qwen 3.8 27B above the MoEs, as a future catalog might;
    today's order already puts fast MoEs first wherever they fit."""
    monkeypatch.setattr(catalog, "_RECOMMEND_ORDER",
                        ["qwen38-q8", "qwen38"] + list(catalog._RECOMMEND_ORDER))


def test_slow_chip_gets_the_faster_model(monkeypatch):
    _dense_first(monkeypatch)
    slow = parse_chip("Apple M4 Pro", 20, 48)   # 273 GB/s: dense 27B ~13 tok/s
    pick = catalog.recommend(48, chip=slow)
    assert not pick.key.startswith("qwen38")
    assert catalog.decode_tok_s(pick.size_gb, pick.name, slow.bandwidth_gbps) >= catalog.MIN_USABLE_DECODE_TOK_S


def test_fast_chip_gets_the_more_capable_model(monkeypatch):
    _dense_first(monkeypatch)
    fast = parse_chip("Apple M5 Max", 40, 48)
    assert catalog.recommend(48, chip=fast).key == "qwen38"


def test_fast_chip_drops_to_faster_quant_of_same_model(monkeypatch):
    _dense_first(monkeypatch)
    m4max = parse_chip("Apple M4 Max", 40, 128)  # Q8 ~14 tok/s, Q4 ~25
    assert catalog.recommend(128, chip=m4max).key == "qwen38"


def test_nothing_fast_enough_returns_fastest(monkeypatch):
    m1 = parse_chip("Apple M1", 8, 16)
    # Gemma 4 26B Q2 (3.8B active) is the 16 GB pick and reaches the floor even on an M1.
    assert catalog.recommend(16, chip=m1).key == "gemma-q2"
    monkeypatch.setattr(catalog, "MIN_USABLE_DECODE_TOK_S", 10_000.0)
    m2 = parse_chip("Apple M2", 10, 24)
    pick = catalog.recommend(24, chip=m2)
    speeds = {c.key: catalog.decode_tok_s(c.size_gb, c.name, m2.bandwidth_gbps)
              for c in catalog.CHOICES if c.key in ("qwen", "gemma", "gemma-12b")}
    assert pick.key == max(speeds, key=speeds.get)


def test_non_apple_machine_keeps_ram_only_choice(monkeypatch):
    _dense_first(monkeypatch)
    assert catalog.recommend(48, chip=parse_chip("")).key == "qwen38"


REPRESENTATIVE = [
    ("Apple M1", 8, 16), ("Apple M2", 10, 16), ("Apple M2", 10, 24),
    ("Apple M3 Pro", 18, 18), ("Apple M3 Pro", 18, 36),
    ("Apple M4", 10, 16), ("Apple M4", 10, 24), ("Apple M4", 10, 32),
    ("Apple M4 Pro", 20, 24), ("Apple M4 Pro", 20, 48), ("Apple M4 Pro", 20, 64),
    ("Apple M3 Max", 30, 36), ("Apple M3 Max", 40, 48), ("Apple M3 Max", 40, 64), ("Apple M3 Max", 40, 128),
    ("Apple M4 Max", 32, 36), ("Apple M4 Max", 40, 64), ("Apple M4 Max", 40, 128),
    ("Apple M2 Ultra", 76, 64), ("Apple M2 Ultra", 76, 128), ("Apple M2 Ultra", 76, 192),
    ("Apple M5", 10, 16), ("Apple M5", 10, 24), ("Apple M5", 10, 32),
]


@pytest.mark.parametrize("brand,cores,ram", REPRESENTATIVE)
def test_representative_macs_get_usable_or_only_choice(brand, cores, ram):
    """Every pick reaches the floor, except where nothing fitting can (16 GB
    base chips, where Gemma 12B is the only model that fits)."""
    c = parse_chip(brand, cores, ram)
    pick = catalog.recommend(ram, chip=c)
    speed = catalog.decode_tok_s(pick.size_gb, pick.name, c.bandwidth_gbps)
    assert speed >= catalog.MIN_USABLE_DECODE_TOK_S or (ram <= 18 and pick.key == "gemma-12b")


def test_monotonic_in_ram_on_a_slow_chip():
    c = parse_chip("Apple M4 Pro", 20, None)
    sizes = [catalog.recommend(r, chip=c).size_gb for r in (16, 24, 32, 48, 64, 96, 128)]
    assert sizes == sorted(sizes)
