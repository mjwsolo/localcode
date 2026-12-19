"""Measured memory per model: what llama.cpp itself says a model needs at a given context.

``llama-server fit-params -m <model> -c <ctx> -fitp on`` (llama.cpp patch 0049, upstream's
llama-fit-params tool inside the one shipped binary) prints one row per device, without
loading the weights::

    MTL0 2402 2734 517       <device> <model MiB> <context MiB> <compute MiB>
    Host 680 0 538

On a Mac every row draws from the same unified memory, so every number of every row
counts. Two probes, at 4K and 128K tokens, give an affine model

    mem(ctx) = resident + per_token * ctx

Two, not one, because sliding-window models (Gemma) keep a fixed-size local cache at any
context, which shows as an intercept; one probe divided by its context folds that into the
slope and overstates small windows. A negative slope means a broken probe and is rejected.
The same approach as ggml-org's Llama macOS app (MemProfile.swift).

What fit-params does not count is added by the caller (localcode.fit): the image projector
and a drafter model are separate files with their own compute buffers.

Results are cached on disk per model file (path, size and mtime), per binary and per cache
type, with a schema version, so a model is measured once. A binary without the subcommand
(any release before patch 0049) is detected once and nothing is run; the callers then keep
the measured per-family tables in localcode.fit.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

SCHEMA = 1
LO_CTX = 4096
HI_CTX = 131072
PROBE_TIMEOUT_S = 120
MIB = 1 << 20


@dataclass(frozen=True)
class Profile:
    """Bytes a model needs on this Mac: ``resident`` at no context, plus ``per_token`` for each
    token of window. ``model_bytes`` is the weights part (fit-params' model column at the
    small probe), so ``runtime_bytes(ctx)`` is the KV cache and compute beyond the file."""
    resident: int
    per_token: float
    model_bytes: int
    schema: int = SCHEMA

    def bytes_at(self, ctx: int) -> int:
        return int(self.resident + self.per_token * max(0, int(ctx)))

    def runtime_bytes(self, ctx: int) -> int:
        return max(0, self.bytes_at(ctx) - self.model_bytes)


def parse_rows(text: str) -> tuple[int, int] | None:
    """(total MiB, model MiB) summed over every device row of ``-fitp on`` output, or None.
    A row is a non-numeric device name and three integers; anything else is ignored, so a
    stray log line on stdout cannot pass as a device."""
    total = model = rows = 0
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) != 4 or parts[0].lstrip("-").isdigit():
            continue
        try:
            m, c, k = (int(x) for x in parts[1:])
        except ValueError:
            continue
        if min(m, c, k) < 0:
            continue
        total += m + c + k
        model += m
        rows += 1
    return (total, model) if rows else None


def fit(lo: tuple[int, int], hi: tuple[int, int], lo_ctx: int = LO_CTX, hi_ctx: int = HI_CTX) -> Profile | None:
    """Affine fit through two probes (MiB). None for a slope below zero (a broken probe)."""
    (lo_total, lo_model), (hi_total, _) = lo, hi
    if hi_ctx <= lo_ctx:
        return None
    per_token_mib = (hi_total - lo_total) / (hi_ctx - lo_ctx)
    if per_token_mib < 0:
        return None
    # Rounding to whole MiB can push the intercept slightly below zero; over is the safe side.
    resident_mib = max(0.0, lo_total - per_token_mib * lo_ctx)
    return Profile(resident=int(resident_mib * MIB), per_token=per_token_mib * MIB, model_bytes=int(lo_model * MIB))


def _stamp(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_size, st.st_mtime_ns


@lru_cache(maxsize=8)
def _supported(server: str, stamp: tuple[int, int]) -> bool:
    try:
        r = subprocess.run([server, "fit-params", "--help"], capture_output=True, text=True, timeout=20,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and "--fit-print" in (r.stdout + r.stderr)


def supported(server: Path | str | None) -> bool:
    """True when this llama-server can measure (has the fit-params subcommand). Checked once per
    binary file; nothing loads a model."""
    if not server:
        return False
    try:
        return _supported(str(server), _stamp(Path(server)))
    except OSError:
        return False


def _cache_dir() -> Path:
    from .hf_quants import _home_dir
    return _home_dir() / "cache" / "mem_profile"


def _key(model: Path, server: Path, cache_args: tuple[str, ...]) -> str:
    from .split_gguf import shard_paths
    parts = [str(model.resolve()), *(f"{p.name}:{_stamp(p)}" for p in shard_paths(model)),
             f"server:{_stamp(server)}", *cache_args, f"schema:{SCHEMA}"]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:32]


def _read(path: Path) -> Profile | None:
    try:
        data = json.loads(path.read_text())
        if data.get("schema") != SCHEMA:
            return None
        return Profile(resident=int(data["resident"]), per_token=float(data["per_token"]),
                       model_bytes=int(data["model_bytes"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write(path: Path, profile: Profile, model: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({**asdict(profile), "file": model.name}))
    os.replace(tmp, path)


def cached(model: Path, server: Path | None, cache_args: tuple[str, ...] = ()) -> Profile | None:
    """A stored measurement for exactly this file, binary and cache type, or None. Never probes."""
    if server is None:
        return None
    try:
        return _read(_cache_dir() / f"{_key(Path(model), Path(server), tuple(cache_args))}.json")
    except OSError:
        return None


# Parsed measurements by path, kept while the file is unchanged: the picker asks for every row.
_parsed: dict[str, tuple[tuple[int, int, int], str, Profile | None]] = {}


def _parse(entry: os.DirEntry) -> tuple[int, str, Profile | None]:
    """(mtime, model file name, measurement) of one stored file, read again only when it changes."""
    st = entry.stat()
    stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
    hit = _parsed.get(entry.path)
    if hit is None or hit[0] != stamp:
        path = Path(entry.path)
        data = json.loads(path.read_text())
        name = data.get("file") if isinstance(data, dict) else None
        hit = _parsed[entry.path] = (stamp, str(name or ""), _read(path))
    return st.st_mtime_ns, hit[1], hit[2]


def latest(filename: str) -> Profile | None:
    """The newest stored measurement of a model file by name (any cache type), for the picker,
    which knows file names but not the launch flags. None when it was never measured."""
    best: tuple[int, Profile] | None = None
    try:
        entries = [e for e in os.scandir(_cache_dir()) if e.name.endswith(".json")]
    except OSError:
        return None
    for entry in entries:
        try:
            when, name, profile = _parse(entry)
        except (OSError, ValueError):
            continue
        if name == filename and profile is not None and (best is None or when > best[0]):
            best = (when, profile)
    return best[1] if best else None


def probe(server: Path, model: Path, ctx: int, cache_args: tuple[str, ...] = ()) -> tuple[int, int] | None:
    """One fit-params run: (total MiB, model MiB) at ``ctx``, or None."""
    cmd = [str(server), "fit-params", "-m", str(model), "-c", str(int(ctx)), "-fitp", "on", *cache_args]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_rows(r.stdout) if r.returncode == 0 else None


_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def measure(model: Path, server: Path | None, cache_args: tuple[str, ...] = ()) -> Profile | None:
    """The stored measurement, or a new one (two probes, about two seconds) when the binary
    can measure. None when it cannot or a probe fails; callers then use the family tables."""
    model = Path(model)
    if server is None or not model.is_file() or not supported(server):
        return None
    try:
        key = _key(model, Path(server), tuple(cache_args))
    except OSError:
        return None
    with _locks_guard:
        lock = _locks.setdefault(key, threading.Lock())
    with lock:
        path = _cache_dir() / f"{key}.json"
        hit = _read(path)
        if hit is not None:
            return hit
        lo = probe(Path(server), model, LO_CTX, tuple(cache_args))
        hi = probe(Path(server), model, HI_CTX, tuple(cache_args)) if lo else None
        profile = fit(lo, hi) if lo and hi else None
        if profile is not None:
            try:
                _write(path, profile, model)
            except OSError:
                pass
        return profile


def cache_args_from_cmd(cmd: list[str]) -> tuple[str, ...]:
    """The launch flags that change what fit-params counts: KV cache types and batch sizes."""
    keep = {"--cache-type-k", "-ctk", "--cache-type-v", "-ctv", "-b", "--batch-size", "-ub", "--ubatch-size"}
    out: list[str] = []
    for i, tok in enumerate(cmd[:-1]):
        if tok in keep:
            out += [tok, cmd[i + 1]]
    return tuple(out)
