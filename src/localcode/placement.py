"""Where a model's weights go on this Mac: all on the GPU, or experts partly on the CPU.

A Mac lets the GPU use only part of its memory (localcode.fit). A mixture-of-experts
model that does not fit there can still run: each token uses a few of its experts, so
the experts of some layers stay in system memory and run on the CPU while attention,
the cache and the remaining layers stay on the GPU (llama.cpp ``--n-cpu-moe``). It is
slower, so the picker says so, and a model that fits the GPU always loads there.

Two kinds of bytes never count against the GPU:
- tables the server reads from disk on demand (``--lazy-mode auto``: tensors over
  4 GiB such as Qwen 4's per-layer embedding table, 11.5 to 21.8 GB), and
- expert weights placed on the CPU. They stay memory-mapped from the file
  (``--no-repack``), so macOS can drop and re-read them instead of swapping.

Sizes come from the GGUF headers once the files are on disk, and from measured
per-family shares before a download.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

LAZY_MIN_BYTES = 4 << 30          # llama-server --lazy-mode auto: tensors larger than 4 GiB
_LAZY_NAMES = ("per_layer_token_embd",)
_EXPERT = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down|gate_up)_exps\.")

# Families that may split, each with the share of a quant's non-lazy bytes that are routed-expert
# weights, measured from the GGUF headers of the quants on hand (2026-12-14), lowest seen per family.
# The low end keeps the estimate on the safe side: fewer bytes can leave the GPU than the real file
# allows. Each family was loaded split and checked to answer correctly (dev/evals/runs/offload-2026-12-14):
# half the layers' experts on the CPU kept 55-70% of the GPU decode speed. Not listed, so never split:
# Diffusion Gemma (71 -> 17 tok/s: it decodes a whole canvas, so every token runs CPU experts) and
# community models nobody has measured.
EXPERT_SHARE: tuple[tuple[str, float], ...] = (
    ("Qwen4-35B-A3B", 0.78),        # Unsloth UD-IQ2_XS 0.821, Q4_K_XL 0.888 (ISTA IQ2_S 0.787)
    ("Qwen3.6-35B-A3B", 0.84),      # IQ2_M 0.848, Q4_K_XL 0.880, Q8_K_XL 0.930
    ("gemma-4-26B-A4B", 0.81),      # IQ3_S 0.817, Q8_K_XL 0.904
    ("North-Mini-Code", 0.88),      # Q4_K_M 0.915
    ("Inkling-2-Mini", 0.85),       # Q4_K_XL 0.897, Q8_K_XL 0.858
    ("Laguna-XS", 0.88),            # Q4_K_M 0.924
    ("Mellum2", 0.88),              # Q4_K_M 0.917
)
# Families whose quants ship the lazy per-layer table as their last shard.
LAZY_LAST_SHARD: tuple[str, ...] = ("Qwen4-35B-A3B",)


@dataclass(frozen=True)
class Layout:
    """A quant's bytes by where they can live."""
    total: int                       # every shard
    lazy: int                        # read from disk on demand, never resident
    experts: tuple[int, ...] = ()    # routed-expert bytes per layer, layer order; () = dense
    exact: bool = False              # from the headers, not an estimate

    @property
    def resident(self) -> int:
        return self.total - self.lazy

    @property
    def moe(self) -> bool:
        return bool(self.experts)


def _family(filename: str, table) -> object | None:
    for prefix, value in table:
        if filename.startswith(prefix):
            return value
    return None


def layout_from_headers(first: Path) -> Layout:
    """Exact layout of a downloaded quant (every shard's header)."""
    from .gguf_header import read_header
    from .split_gguf import shard_paths
    total = lazy = 0
    per_layer: dict[int, int] = {}
    for path in shard_paths(Path(first)):
        size = path.stat().st_size
        with open(path, "rb") as f:
            def fetch(start: int, end: int, f=f) -> bytes:
                f.seek(start)
                return f.read(end - start)
            header = read_header(fetch, size)
        tensors = sorted(header.tensors, key=lambda t: t.offset)
        data = size - header.data_start
        total += size
        for i, t in enumerate(tensors):
            n = (tensors[i + 1].offset if i + 1 < len(tensors) else data) - t.offset
            if n >= LAZY_MIN_BYTES and any(name in t.name for name in _LAZY_NAMES):
                lazy += n
                continue
            m = _EXPERT.match(t.name)
            if m:
                per_layer[int(m.group(1))] = per_layer.get(int(m.group(1)), 0) + n
    experts = tuple(per_layer[k] for k in sorted(per_layer))
    return Layout(total=total, lazy=lazy, experts=experts, exact=True)


@lru_cache(maxsize=64)
def _cached_layout(first: str, mtime_ns: int, size: int) -> Layout:
    return layout_from_headers(Path(first))


def layout_for_file(first: Path) -> Layout | None:
    """Exact layout of a downloaded quant, or None when its headers cannot be read."""
    try:
        st = Path(first).stat()
        return _cached_layout(str(first), st.st_mtime_ns, st.st_size)
    except Exception:  # noqa: BLE001 - unreadable headers: no layout, the caller falls back
        return None


def estimate_layout(filename: str, total_bytes: int, shard_bytes: tuple[int, ...] = (), layers: int = 40) -> Layout:
    """Layout of a quant not downloaded yet, from its name, total size and shard sizes."""
    lazy = shard_bytes[-1] if len(shard_bytes) > 1 and _family(filename, [(p, True) for p in LAZY_LAST_SHARD]) else 0
    share = _family(filename, EXPERT_SHARE)
    if share is None:
        return Layout(total=total_bytes, lazy=lazy)
    experts = int((total_bytes - lazy) * float(share))
    per = experts // layers
    return Layout(total=total_bytes, lazy=lazy, experts=(per,) * layers)


def layout(filename: str, total_bytes: int, shard_bytes: tuple[int, ...] = (), path: Path | None = None) -> Layout:
    """Exact when the first shard is on disk, estimated otherwise."""
    if path is not None and Path(path).is_file():
        exact = layout_for_file(Path(path))
        if exact is not None:
            return exact
    return estimate_layout(filename, total_bytes, shard_bytes)


# GPU memory beyond the files while experts are split (no drafter: see below), by family. Qwen 4,
# measured 2026-12-14 on the ISTA IQ2_S with 16 layers' experts on the CPU, image support loaded,
# a 26K-token prompt in a 64K window: KV 0.85 GB, compute 0.36, image encoder 0.25, recurrent
# state 0.06, so 1.6 GB; 2.0 leaves room. Other families keep their full-GPU figure (localcode.fit),
# which was measured with their drafter loaded and so overstates this.
SPLIT_OVERHEAD: tuple[tuple[str, float], ...] = (
    ("Qwen4-35B-A3B", 2.0),
)
# Expert weights on the CPU are read from the file through the page cache, so they may exceed the
# memory left for them, but not by much: past that every token waits on the SSD. One 16 GB Mac ran
# a 20.5 GB Qwen 4 quant this way at 98% page-cache hits (github.com/Nandraj/qwen4-35b-a3b-apple-silicon);
# 1.3x RAM is that point, rounded.
SPLIT_MAX_RAM_FACTOR = 1.3


@dataclass(frozen=True)
class Plan:
    """How a quant loads on this Mac.

    ``where``: "gpu" (everything on the GPU, ``fit`` says how snugly), "split" (the experts of
    the first ``n_cpu_moe`` layers stay on the CPU and the drafter is left out), or "too_big".
    A "gpu" plan with ``drafter`` False fits only without the vendor drafter, which then must not
    load (nor a drafting head inside the model: the memory figure for this case was measured without
    drafting). The whole model on the GPU without drafting beats part of it on the CPU.
    """
    where: str
    fit: str = "too_big"
    n_cpu_moe: int = 0
    cpu_bytes: int = 0
    drafter: bool = True
    pool_mib: int = 0                # > 0: every expert streams into a permanent + dynamic GPU pool this size


# Families that ship an expert routing profile (localcode/expert_profiles/<family>.txt: decode routing
# counts per layer and expert from synthetic coding traffic). When such a MoE does not fit the GPU, its
# experts stream from the SSD into a fixed pool on the GPU (llama-server --moe-stream-hot, patch 0042):
# the most used experts load at start and are never evicted, a small dynamic part per layer takes the
# rest, and every expert runs on the GPU. The pool takes the GPU room the weights outside the experts
# leave on this Mac. It replaces the CPU split, which keeps its experts in a page cache a 16 GB Mac
# cannot spare. Measurements: llama-cpp-turboquant/PATCHES.md (0042, 0046).
# Decode routing on held-out synthetic coding prompts, share served by the profile's top quarter of each
# layer's experts (a flat router would give 25%): Qwen 4 78%, Qwen 3.6 68%, Gemma 4 26B 85%.
POOL: tuple[str, ...] = ("Qwen4-35B-A3B", "Qwen3.6-35B-A3B", "gemma-4-26B-A4B")
# Below this share of the expert bytes nearly every token reads experts from the SSD.
POOL_MIN_SHARE = 0.25
# Families that run only on the GPU or with the pool, never with experts on the CPU: the CPU split
# was never measured for them, so when the pool cannot be sized they do not load.
POOL_ONLY: tuple[str, ...] = ()


# The bundled llama-server only understands the pool once it is built with patch 0042. Until then
# a pool launch would fail to start, so the CPU split stays in use (found by the flag's own name in
# the binary, read once per binary file).
POOL_FLAG = b"--moe-stream-hot"
# Families whose expert weights carry per-expert scale vectors (Gemma 4, Inkling 2) also need patch 0046:
# a server without it keeps those experts off the stream and loads them all onto the GPU.
SCALED_POOL: tuple[str, ...] = ("gemma-4-26B-A4B",)
SCALES_FLAG = b"moe-stream-scales"


@lru_cache(maxsize=4)
def _binary_has(path: str, size: int, mtime: float, needle: bytes) -> bool:
    import mmap
    try:
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            return m.find(needle) >= 0
    except (OSError, ValueError):
        return False


def pool_supported(filename: str = "") -> bool:
    """True when the bundled llama-server was built with the expert pool (patch 0042), and with the
    scale streaming (patch 0046) for a family that needs it."""
    from localcode.bootstrap import _turboquant_binary_path
    path = _turboquant_binary_path()
    if path is None:
        return False
    try:
        st = path.stat()
    except OSError:
        return False
    if not _binary_has(str(path), st.st_size, st.st_mtime, POOL_FLAG):
        return False
    return not filename.startswith(SCALED_POOL) or _binary_has(str(path), st.st_size, st.st_mtime, SCALES_FLAG)


def pool_profile(filename: str) -> Path | None:
    """The shipped expert routing profile for this quant's family, or None."""
    for family in POOL:
        if filename.startswith(family):
            path = Path(__file__).parent / "expert_profiles" / f"{family}.txt"
            return path if path.is_file() else None
    return None


def pool_plan(lay: Layout, ram_gb: float, filename: str, extras_gb: float = 0.0) -> Plan | None:
    """The expert pool for this quant on this Mac, or None when its family has no routing profile or
    the room left for the pool would hold under ``POOL_MIN_SHARE`` of the experts (the caller then
    keeps the CPU split, which is slower but still works there)."""
    if pool_profile(filename) is None or not lay.moe or not pool_supported(filename):
        return None
    from .fit import FIT_MARGIN_GB, gpu_budget_gb
    experts = sum(lay.experts) / 1e9
    base = lay.resident / 1e9 + extras_gb - experts
    available = gpu_budget_gb(ram_gb) - FIT_MARGIN_GB - base - split_overhead_gb(filename, base)
    if available < POOL_MIN_SHARE * experts:
        return None
    pool_mib = int(min(available, experts) * 1e9 / (1 << 20))
    return Plan("split", fit="fits", cpu_bytes=max(0, sum(lay.experts) - pool_mib * (1 << 20)), pool_mib=pool_mib)


def split_overhead_gb(filename: str, files_gb: float) -> float:
    measured = _family(filename, SPLIT_OVERHEAD)
    if measured is not None:
        return float(measured)
    from .fit import runtime_overhead_gb
    return runtime_overhead_gb(filename, files_gb)


def _verdict(need_gb: float, ram_gb: float) -> str:
    from .fit import FIT_MARGIN_GB, gpu_budget_gb
    budget = gpu_budget_gb(ram_gb)
    if need_gb <= budget - FIT_MARGIN_GB:
        return "fits"
    if need_gb <= budget:
        return "tight"
    return "too_big"


def plan(lay: Layout, ram_gb: float, filename: str, extras_gb: float = 0.0, drafter_gb: float = 0.0) -> Plan:
    """Where ``lay`` loads on a Mac with ``ram_gb``. ``extras_gb``: image projector; ``drafter_gb``:
    the vendor drafter, loaded only when everything is on the GPU.

    Measured on Qwen 4 (ISTA IQ2_S, 2026-12-14): all on the GPU 96 tok/s; 8 layers' experts on
    the CPU 68; 16 layers 51; every expert on the CPU 18, or 28 with a 7 GB GPU expert cache. So
    as many layers as fit stay on the GPU. The MTP drafter cut the split setup from 51 to 26-33
    tok/s (each drafted token makes the CPU run more experts), so it is left out there and its
    memory goes to expert layers instead.

    Verdicts, best first: everything with the drafter fits; everything without the drafter fits;
    the same two "tight"; then experts split. Checking "fits" without the drafter before "tight"
    with it keeps the verdict monotonic in size: a smaller quant is never rated worse than a
    larger one. Without the drafter the run-time memory is the split figure (measured without
    one), so a quant that fits without it is never reported as a split with no layer moved.
    """
    from .fit import FIT_MARGIN_GB, fit, gpu_budget_gb
    resident = lay.resident / 1e9
    full = fit(resident + extras_gb + drafter_gb, ram_gb, filename)
    need = resident + extras_gb + split_overhead_gb(filename, resident + extras_gb)
    bare = _verdict(need, ram_gb)
    for verdict in ("fits", "tight"):
        if full == verdict:
            return Plan("gpu", fit=verdict)
        if bare == verdict:
            return Plan("gpu", fit=verdict, drafter=False)
    if (not lay.moe or _family(filename, EXPERT_SHARE) is None
            or resident + extras_gb > SPLIT_MAX_RAM_FACTOR * ram_gb):
        return Plan("too_big")
    pool = pool_plan(lay, ram_gb, filename, extras_gb)
    if pool is not None:
        return pool
    if filename.startswith(POOL_ONLY):
        return Plan("too_big")
    room = gpu_budget_gb(ram_gb) - FIT_MARGIN_GB
    moved = 0
    for n, layer_bytes in enumerate(lay.experts):
        if need - moved / 1e9 <= room:
            return Plan("split", fit="fits", n_cpu_moe=n, cpu_bytes=moved)
        moved += layer_bytes
    if need - moved / 1e9 <= room:
        return Plan("split", fit="fits", n_cpu_moe=len(lay.experts), cpu_bytes=moved)
    return Plan("too_big")
