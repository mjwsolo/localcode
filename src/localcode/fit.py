"""Does a model fit this Mac? One rule for the picker, the recommendation and launch.

A Mac lets the GPU wire only part of its memory: Metal's
recommendedMaxWorkingSetSize, about 2/3 of RAM on 16-36 GB Macs and about 3/4 or
more on larger ones (84% measured on a 128 GB Mac). Everything the model server
loads has to fit inside it: the GGUF files (weights, vision projector, drafter)
and what the server allocates at run time (KV cache, recurrent state, context
checkpoints, compute buffers). The run-time part was measured per model family
with macOS `footprint` near a full 64K window; formulas from GGUF headers were
off by up to 2.3x in both directions, so measurements win.

Units: file sizes everywhere are decimal GB (bytes / 1e9, Hugging Face's convention),
while a Mac's RAM and Metal's working set are binary (a "16 GB" Mac has 16 GiB). The
budget and the RAM are converted to decimal GB here, once, so every comparison in
this module and its callers is GB against GB.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import subprocess
from functools import lru_cache

# Fallback when Metal cannot be asked, or when another Mac size is being emulated.
GPU_WORKING_SET_SMALL_MAX_GB = 36
GPU_WORKING_SET_SMALL_FRACTION = 2 / 3
GPU_WORKING_SET_LARGE_FRACTION = 0.75
# Metal's own recommendedMaxWorkingSetSize, read on real Macs of these sizes
# (stock settings). Used instead of the fraction when such a Mac is emulated.
# 16: a 16 GB Mac on macOS 15.6 reports 12 GiB (2026-12-17), not the 2/3 (10.67 GiB) once assumed.
# A real Mac always uses its own value; this only sets what an emulated 16 GB Mac gets.
GPU_WORKING_SET_MEASURED_GB = {16: 12.0, 128: 107.52}
# Kept free inside the working set.
FIT_MARGIN_GB = 0.5
# Decimal GB in one GiB: RAM sizes and Metal's working set are binary, file sizes decimal.
GB_PER_GIB = (1 << 30) / 1e9

# Run-time memory beyond the files: (flat GB, fraction of the files' size), at a
# 64K window with 4 context checkpoints. Measured 2026-10-25 on the bundled
# llama-server with macOS `footprint` near a full window. Keyed by filename
# prefix; the first match wins.
RUNTIME_OVERHEAD: tuple[tuple[str, float, float], ...] = (
    ("gemma-4-12b", 2.2, 0.0),
    # Measured 2026-12-17 on a 16 GB Mac with the bundled llama-server's own Metal allocation log, 64K
    # window, q8_0 cache, -ub 512: KV 839 MiB, compute 424 MiB, the MTP drafter's compute 413 MiB
    # (it attends over the whole window), the image projector's compute 151 MiB: 1.9 GB beyond the
    # files. Context checkpoints (106 MiB each) are host memory, not GPU. The earlier 2.9 was over by
    # a gigabyte and labelled the 16 GB quant "split" although it runs whole on the GPU.
    ("gemma-4-26B-A4B", 1.9, 0.0),
    ("Qwen3.6-35B-A3B", 2.35, 0.0),
    # Qwen4: 4.0 GB at a 32K prompt in a 128K window (measured 2026-12-04, q8_0 cache, mmproj
    # loaded), rising about 0.3 GB per 30K tokens; 4.5 covers a full 64K window. The 11 GB per-layer
    # embedding table is a file and stays CPU-mapped, so it counts in the files, not here.
    ("Qwen4-35B-A3B", 4.5, 0.0),
    # 64K ctx, q8_0, projector included in file bytes. IQ2 and Q4 both held
    # 3.2 GB beyond files after a 6.4K prompt. Leave room for further checkpoints.
    ("Qwen3.8-27B", 4.5, 0.0),
    ("North-Mini-Code", 2.8, 0.0),
    # 2.0 GB at an 80K prompt in a 128K window (compressed attention keeps KV small).
    ("DeepSeek-V4-Flash", 2.1, 0.0),
    # V4.1 1214, 131K / ubatch 2048. Compute and compressed KV reserve
    # about 4.9 GB. Engram stays lazy and the expert cache is budgeted separately.
    ("DeepSeek-V4.1-Flash", 6.0, 0.0),
    # 16-bit cache (16 KB/token), 1.2 GB of fixed loop state and compute buffers.
    # Peaks measured 2026-11-25 with each window about 90% full: 4.3 GB at 80K
    # (Q4), 4.6 GB at 90K (Q4), 4.9 GB at 96K with 8 checkpoints (Q8).
    ("Inkling-2-Mini", 5.0, 0.0),
    # Flint and Flint 1.1 (same architecture): 14 of 49 layers keep a full-length
    # cache, the rest a 512-token window. Peaks measured 2026-12-02 with a 55K
    # prompt: 1.9 GB in a 96K window, 2.4 GB in a 128K window, Q4 and Q8 alike.
    ("flint", 2.5, 0.0),
    # NemoChonk Nano (Mistral 5): 8 of 44 blocks keep a cache (one 256-wide KV head) plus a 128-wide
    # indexer key; the 32 recurrent blocks hold 57 MB of state per slot. Measured 2026-12-17 at a
    # 32K window, 16-bit cache, 4 slots: 256 MB KV, 64 MB indexer keys, 217 MB state, 321 MB compute
    # (0.86 GB). 2.0 leaves room for a 64K window and 4 context checkpoints of the state.
    ("NemoChonk-Nano", 2.0, 0.0),
)
RUNTIME_OVERHEAD_DEFAULT = (3.0, 0.3)


@lru_cache(maxsize=1)
def _metal_working_set_bytes() -> int | None:
    try:
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc") or "/usr/lib/libobjc.A.dylib")
        metal = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        device = metal.MTLCreateSystemDefaultDevice()
        if not device:
            return None
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        selector = objc.sel_registerName(b"recommendedMaxWorkingSetSize")
        send = ctypes.cast(objc.objc_msgSend, ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p))
        return int(send(device, selector)) or None
    except Exception:  # noqa: BLE001 - unknown means "use the fallback"
        return None


@lru_cache(maxsize=1)
def _physical_ram_gb() -> int | None:
    try:
        out = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2).stdout
        return int(out.strip()) // (1024 ** 3)
    except Exception:  # noqa: BLE001
        return None


def gpu_budget_gib(ram_gb: float) -> float:
    """GPU memory (GiB) a Mac with ``ram_gb`` (GiB, as sold) may use. This Mac's own Metal
    value when ``ram_gb`` is its real size; the documented fraction otherwise (emulation,
    tests, other hardware)."""
    if not os.environ.get("LOCALCODE_RAM_GB") and _physical_ram_gb() == int(ram_gb):
        real = _metal_working_set_bytes()
        if real:
            return real / (1024 ** 3)
    measured = GPU_WORKING_SET_MEASURED_GB.get(int(ram_gb)) if ram_gb == int(ram_gb) else None
    if measured:
        return measured
    fraction = GPU_WORKING_SET_SMALL_FRACTION if ram_gb <= GPU_WORKING_SET_SMALL_MAX_GB else GPU_WORKING_SET_LARGE_FRACTION
    return ram_gb * fraction


def gpu_budget_gb(ram_gb: float) -> float:
    """The same budget in decimal GB, the unit file sizes are in (see the module docstring)."""
    return gpu_budget_gib(ram_gb) * GB_PER_GIB


def ram_in_gb(ram_gb: float) -> float:
    """A Mac's RAM (GiB, as sold: a "16 GB" Mac) in decimal GB, the unit file sizes are in."""
    return ram_gb * GB_PER_GIB


def runtime_overhead_gb(filename: str | None, files_gb: float) -> float:
    name = filename or ""
    for prefix, flat, frac in RUNTIME_OVERHEAD:
        if name.startswith(prefix):
            return flat + frac * files_gb
    flat, frac = RUNTIME_OVERHEAD_DEFAULT
    return flat + frac * files_gb


# GPU bytes per token of window beyond the 64K the overheads above were measured at, for families
# whose larger Macs get a larger window (model_config.ram_ctx_ceiling).
# Qwen 3.8: a 96K Q8 launch reserved 3264 MiB for q8_0 target KV and 384 MiB for MTP.
# Gemma 4 26B: KV 10,880 B/token (global layers, q8_0) plus the model's and drafter's compute
# buffers, which grew by 5,000 B/token each between 32K and 64K (measured 2026-12-17).
# North: KV only (q8_0, from the header); it has no drafter.
CTX_GROWTH_BYTES_PER_TOKEN: tuple[tuple[str, int], ...] = (
    ("Qwen3.8-27B", 34816 + 4096),
    ("gemma-4-26B-A4B", 10880 + 2 * 5000),
    ("North-Mini-Code", 14144),
)


# fit-params (localcode.mem_profile) counts the model's own KV cache and compute buffers, not the
# image projector's or a drafter's: their files are in ``files_gb`` already, this is their compute.
# Measured on a 16 GB Mac (2026-12-17, Gemma 4 26B, 64K window): projector 151 MiB, MTP drafter
# 413 MiB; rounded up and added whether or not the model has them (the safe side).
SIDECAR_RUNTIME_GB = 0.6


def measured_overhead_gb(filename: str | None, ram_gb: float) -> float | None:
    """Run-time memory beyond the files from this model's own fit-params measurement at the
    window this Mac gives it, or None when it was never measured."""
    if not filename:
        return None
    try:
        from .mem_profile import latest
        from .model_config import ram_ctx_ceiling
        profile = latest(filename)
    except Exception:  # noqa: BLE001 - a bad cache entry means "not measured"
        return None
    if profile is None:
        return None
    return profile.runtime_bytes(ram_ctx_ceiling(int(ram_gb))) / 1e9 + SIDECAR_RUNTIME_GB


def _known_family(filename: str | None) -> bool:
    return any((filename or "").startswith(prefix) for prefix, _, _ in RUNTIME_OVERHEAD)


def _launch_overhead_gb(filename: str | None, files_gb: float, ram_gb: float) -> float:
    measured = measured_overhead_gb(filename, ram_gb)
    if measured is not None and not _known_family(filename):
        # A model nobody measured with `footprint`: llama.cpp's own estimate beats the guess.
        return measured
    overhead = runtime_overhead_gb(filename, files_gb)
    for prefix, per_token in CTX_GROWTH_BYTES_PER_TOKEN:
        if (filename or "").startswith(prefix):
            # 64K is already included; budget the rest before the headers are known.
            from .model_config import cohere_ctx_ceiling, ram_ctx_ceiling
            window = (cohere_ctx_ceiling if prefix == "North-Mini-Code" else ram_ctx_ceiling)(ram_gb)
            overhead += max(0, window - 65536) * per_token / 1e9
            break
    # A family measured with `footprint` keeps that figure unless its fit-params estimate is
    # higher: the estimate can only make the verdict more careful, never less.
    return max(overhead, measured) if measured is not None else overhead


def fit(files_gb: float, ram_gb: float, filename: str | None = None) -> str:
    """"fits" | "tight" | "too_big" for files totalling ``files_gb`` (weights plus
    any projector and drafter) on a Mac with ``ram_gb``."""
    need = files_gb + _launch_overhead_gb(filename, files_gb, ram_gb)
    budget = gpu_budget_gb(ram_gb)
    if need <= budget - FIT_MARGIN_GB:
        return "fits"
    if need <= budget:
        return "tight"
    return "too_big"


HEADROOM_MIN_GB = 8.0
HEADROOM_FRACTION = 0.20


def free_gb(files_gb: float, ram_gb: float, filename: str | None = None) -> float:
    """Physical RAM (decimal GB) left with the files loaded at the default context."""
    return ram_in_gb(ram_gb) - (files_gb + _launch_overhead_gb(filename, files_gb, ram_gb))


def comfortable(files_gb: float, ram_gb: float, filename: str | None = None) -> bool:
    """True when loading leaves max(8 GB, 20% of RAM) of physical memory free."""
    return fit(files_gb, ram_gb, filename) == "fits" and free_gb(files_gb, ram_gb, filename) >= max(HEADROOM_MIN_GB, HEADROOM_FRACTION * ram_in_gb(ram_gb))
