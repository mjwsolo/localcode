"""Which Apple chip this Mac has, and what that means for model speed.

The CPU brand string ("Apple M3 Max") names the generation and tier; the GPU
core count (from the IORegistry) tells binned Max chips apart, whose narrower
memory bus has less bandwidth (M3 Max 30-core 300 vs 400 GB/s, M4 Max
32-core 410 vs 546, M5 Max 32-core 460 vs 614). Figures live in model_config.

Unknown chips degrade to the nearest known one: a newer generation borrows
the latest known figures for its tier, a missing tier borrows the same tier
of an earlier generation (an Ultra with no figure is two Max dies). Only a
non-Apple or unreadable machine gets the flat fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import platform
import re
import subprocess


@dataclass(frozen=True)
class Chip:
    generation: str          # "m1".."m6", or "" when not Apple Silicon
    tier: str                # "base" | "pro" | "max" | "ultra"
    gpu_cores: int | None    # None when unreadable
    bandwidth_gbps: float


def _known_generation(n: int) -> str:
    from .model_config import APPLE_GENERATIONS
    known = [int(g[1:]) for g in APPLE_GENERATIONS]
    usable = [k for k in known if k <= n] or [min(known)]
    return f"m{max(usable)}"


def _table_bandwidth(gen: str, tier: str) -> float | None:
    """Full-chip figure for (gen, tier), borrowing from the nearest earlier
    generation when this one has no such tier."""
    from .model_config import APPLE_GENERATIONS, APPLE_SILICON_BANDWIDTH_GBPS as T
    order = list(APPLE_GENERATIONS)
    for g in reversed(order[: order.index(gen) + 1]):
        if (g, tier) in T:
            return T[(g, tier)]
        if tier == "ultra" and (g, "max") in T:
            return 2 * T[(g, "max")]
    return None


def parse_chip(brand: str, gpu_cores: int | None = None, ram_gb: int | None = None) -> Chip:
    """Chip from a brand string such as "Apple M4 Max", plus the GPU core
    count and RAM when known. Pure: tests and emulation call this directly."""
    from .model_config import (
        APPLE_SILICON_BINNED_GBPS,
        APPLE_SILICON_SMALL_RAM_GBPS,
        BANDWIDTH_FALLBACK_GBPS,
    )
    b = (brand or "").lower()
    m = re.search(r"\bm(\d+)\b", b)
    if "apple" not in b or not m:
        return Chip("", "base", gpu_cores, BANDWIDTH_FALLBACK_GBPS)
    gen = _known_generation(int(m.group(1)))
    tier = next((t for t in ("ultra", "max", "pro") if t in b), "base")
    bw = _table_bandwidth(gen, tier) or BANDWIDTH_FALLBACK_GBPS
    binned = APPLE_SILICON_BINNED_GBPS.get((gen, tier))
    if binned and (gpu_cores is None or gpu_cores <= binned[0]):
        bw = binned[1]  # unknown core count: assume the bin, so speed errs low
    small = APPLE_SILICON_SMALL_RAM_GBPS.get((gen, tier))
    if small and (ram_gb is None or ram_gb <= small[0]):
        bw = small[1]
    return Chip(gen, tier, gpu_cores, bw)


def gpu_cores_or_min(chip: Chip) -> int | None:
    """The GPU core count, or the smallest sold for this chip when unknown."""
    from .model_config import APPLE_SILICON_MIN_GPU_CORES
    if chip.gpu_cores:
        return chip.gpu_cores
    if not chip.generation:
        return None
    return APPLE_SILICON_MIN_GPU_CORES.get((chip.generation, chip.tier)) or (
        2 * APPLE_SILICON_MIN_GPU_CORES.get((chip.generation, "max"), 0) or None
    )


def _read_brand() -> str:
    try:
        return subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, timeout=2,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def _read_gpu_cores() -> int | None:
    """GPU core count from the IORegistry (the same figure System Information
    shows); about 30 ms, no GPU work."""
    try:
        out = subprocess.run(
            ["/usr/sbin/ioreg", "-rc", "AGXAccelerator", "-d1"],
            capture_output=True, text=True, timeout=3,
        ).stdout
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out or "")
    return int(m.group(1)) if m else None


@lru_cache(maxsize=1)
def _this_chip() -> tuple[str, int | None]:
    """Read once: the chip never changes, and the model list asks for it once per model."""
    brand = _read_brand()
    return brand, _read_gpu_cores() if brand else None


def detect_chip(ram_gb: int | None = None) -> Chip:
    """This Mac's chip. Non-Apple machines get the flat fallback bandwidth."""
    if platform.system().lower() != "darwin":
        return parse_chip("")
    brand, cores = _this_chip()
    if not brand:
        return parse_chip("")
    if ram_gb is None:
        from .models_catalog import _system_ram_gb
        ram_gb = _system_ram_gb()
    return parse_chip(brand, cores, ram_gb)
