"""List every GGUF quant a HuggingFace repo ships, with sizes + a fit badge.

This module is ADDITIVE — it powers a HuggingFace-style "browse all quants"
picker on top of the curated ``CHOICES`` list. It does NOT touch the existing
download/runtime path (``ModelChoice``, ``download_model``, ``recommend`` …);
it only *reads* a repo's file tree from the public HF API and reports sizes.

Design goals:
  * dependency-light: std-lib + httpx (already a project dependency).
  * never raise on network/HTTP failure — degrade to a stale disk cache, else [].
  * sizes are DECIMAL GB (bytes / 1e9), matching the catalog's HF convention.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from .split_gguf import display_alias, parse_shard

# HF tree API: lists every file in the repo (recursive). LFS files (the .gguf
# weights) carry their real size under entry["lfs"]["size"]; small files use
# entry["size"]. We read both defensively.
_TREE_URL = "https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true"
_INFO_URL = "https://huggingface.co/api/models/{repo}"
_CACHE_TTL_SEC = 24 * 60 * 60  # treat cache fresh for 24h
_TIMEOUT_SEC = 15.0

# Parse the quant tag out of a filename. Unsloth names look like:
#   gemma-4-12b-it-UD-Q4_K_XL.gguf  ->  UD-Q4_K_XL
#   Qwen3.6-35B-A3B-Q8_0.gguf       ->  Q8_0
#   ...-BF16.gguf / ...-IQ2_M.gguf  ->  BF16 / IQ2_M
# We grab the trailing quant token: an optional UD- prefix, then a quant code
# (MXFP/NVFP/Q/IQ/BF/F + digits + optional _K / _XL / _S / _M / _0 / _1 / _MOE suffixes).
# Microscaling 4-bit formats (MXFP4, MXFP4_MOE, NVFP4) are quant codes too.
_QUANT_RE = re.compile(
    # Not inside a longer name: an unknown type ending in Q4_0 is not Q4_0.
    r"(?<![A-Za-z])(UD-)?((?:MXFP|NVFP|PTQ|IQ|Q|BF|F)\d+(?:_[A-Z0-9]+)*(?:-mix)?)\.gguf$", re.IGNORECASE
)


def _home_dir() -> Path:
    """(LOCALCODE_HOME or ~/.localcode) — mirrors config.get_home_dir()."""
    override = os.environ.get("LOCALCODE_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".localcode"


def pinned_revision(hf_repo: str) -> str:
    """The commit downloads of ``hf_repo`` are pinned to, so the listing (file names and sizes)
    describes the files that will really download. Community repos pin to the commit seen when
    the repo was opened; everything else lists ``main``. No network."""
    try:
        from . import hf_community
        g = hf_community._groups.get(hf_community.KEY_PREFIX + hf_repo)
    except Exception:  # noqa: BLE001 - no community module state: list main
        g = None
    rev = str(getattr(g, "revision", "") or "main") if g is not None and getattr(g, "community", False) else "main"
    return rev if re.fullmatch(r"[0-9a-f]{40}|main", rev) else "main"


def _cache_path(hf_repo: str, revision: str = "main") -> Path:
    slug = hf_repo.replace("/", "__")  # "unsloth/foo-GGUF" -> "unsloth__foo-GGUF"
    if revision != "main":
        slug += f"@{revision}"
    return _home_dir() / "cache" / "hf_quants" / f"{slug}.json"


def _parse_label(filename: str) -> str | None:
    """Quant tag from a .gguf filename (e.g. 'UD-Q4_K_XL'), or None when the
    name has no recognizable quant code.

    Returning None is how we DROP non-weight files (MTP drafters, stray
    `…-it.gguf`, etc.) instead of inventing junk labels like 'it' or 'MTP'.
    """
    base = filename.rsplit("/", 1)[-1]  # drop any directory prefix
    if parse_shard(base) is not None:  # split quant: label comes from the stem
        base = display_alias(base) + ".gguf"
    m = _QUANT_RE.search(base)
    if m:
        return (m.group(1) or "") + m.group(2)
    return None


@dataclass(frozen=True)
class Quant:
    filename: str       # repo-relative path of the .gguf, e.g. "gemma-4-12b-it-Q8_0.gguf"
    size_gb: float      # decimal GB (bytes / 1e9)
    label: str          # parsed quant tag, e.g. "UD-Q4_K_XL", "Q8_0", "BF16", "IQ2_M"
    is_mmproj: bool     # True for vision projector sidecars (mmproj-*.gguf)
    # Split (sharded) quant: ((repo_path, bytes), ...) in shard order. Then
    # ``filename`` is the FIRST shard's basename (what llama-server loads, stored
    # flat in the models dir) and ``size_gb`` is the sum of all shards.
    shards: tuple[tuple[str, int], ...] = ()
    unsupported: str = ""
    # sha256 Hugging Face records for the file (the first shard of a split), from the tree
    # listing's LFS pointer. Downloads are checked against it; "" when the listing had none.
    sha256: str = ""


# Vision projectors and speculative drafters (MTP heads, DFlash and DeepSeek's
# DSpark block drafters, EAGLE-3 heads) sit beside the weights; they are never
# pickable quants. A draft head carries the target's quant tag in its name, so an
# unlisted kind would show up as a size of the model.
_SIDECAR_PREFIXES = ("mmproj", "mtp-", "mtp_", "dflash", "dspark", "eagle3-", "ngram-")


def is_sidecar_name(name: str) -> bool:
    """A projector or draft head, never a model: a sidecar prefix, or "mmproj" anywhere in the
    file name (community repos also put it last, e.g. ``Foo-GGUF-mmproj.gguf``)."""
    base = name.rsplit("/", 1)[-1].lower()
    return base.startswith(_SIDECAR_PREFIXES) or "mmproj" in base


def is_mmproj(path: str) -> bool:
    base = path.rsplit("/", 1)[-1].lower()
    return "mmproj" in base and base.endswith(".gguf")


def quant_bits(path: str) -> int:
    """Bits of the quant tag ending a GGUF name (``-Q8_0`` 8, ``-BF16`` 16), 0 when there is none.
    llama.cpp's extract_quant_bits: the last ``-``/``.`` token, its first run of digits."""
    base = path.rsplit("/", 1)[-1]
    if not base.lower().endswith(".gguf"):
        return 0
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", base[:-5])
    m = re.search(r"[-.]([A-Za-z0-9_]+)$", stem)
    return tag_bits(m.group(1)) if m else 0


def tag_bits(tag: str) -> int:
    m = re.search(r"\d+", tag or "")
    return int(m.group(0)) if m else 0


def best_sibling(paths, main_path: str, is_candidate, tag: str | None = None) -> str | None:
    """llama.cpp's find_best_sibling (common/download.cpp), the rule behind ``-hf``'s projector and
    draft-head choice. A sidecar qualifies only in the main file's folder or a parent of it; then
    the deepest folder wins, then an exact ``-<tag>.`` match, then the nearest quant bits (a Q4 or Q8
    model gets the Q8_0 projector, a BF16 model the 16-bit one), then F16 before BF16. Paths are
    tried in sorted order so a tie always resolves the same way."""
    main_dirs = main_path.split("/")[:-1]
    main = tag_bits(tag) if tag else quant_bits(main_path)
    want = f"-{tag.upper()}." if tag else None
    best = None
    for path in sorted(paths):
        if not is_candidate(path):
            continue
        dirs = path.split("/")[:-1]
        if dirs != main_dirs[:len(dirs)]:
            continue
        # Last, at equal bits: F16 over BF16 (what the catalog ships; older GPUs lack BF16 kernels).
        rank = (len(dirs), bool(want and want in path.upper()), -abs(quant_bits(path) - main),
                "BF16" not in path.upper())
        if best is None or rank > best[0]:
            best = (rank, path)
    return best[1] if best else None


# Repos whose root GGUFs use a layout the bundled llama.cpp cannot read, with
# the standard-layout copies in a subfolder. Unsloth's Inkling 2 Mini repo keeps
# its own looped layout at the root and mainline copies in `Mainline_Support/`,
# named `.gguf_file` so other tools do not mix the two. Only that folder is
# listed for such a repo; each file downloads under its `.gguf` name.
MAINLINE_FOLDERS = {"unsloth/Inkling-2-Mini-GGUF": "Mainline_Support"}
MAINLINE_SUFFIX = ".gguf_file"


def local_name(repo_path: str) -> str:
    """The on-disk name of a repo file: its basename, `.gguf_file` -> `.gguf`."""
    base = repo_path.rsplit("/", 1)[-1]
    return base[: -len("_file")] if base.endswith(MAINLINE_SUFFIX) else base


def _mainline_quants(entries: list[dict], folder: str) -> list[Quant]:
    out: list[Quant] = []
    for entry in entries:
        path = entry.get("path", "")
        if not (path.startswith(folder + "/") and path.endswith(MAINLINE_SUFFIX)):
            continue
        name = local_name(path)
        label = _parse_label(name)
        if label is None or is_sidecar_name(name):
            continue
        n = _entry_bytes(entry)
        out.append(Quant(filename=name, size_gb=round(n / 1e9, 3), label=label,
                         is_mmproj=False, shards=((path, n),), sha256=entry_sha256(entry)))
    return out


def _quant_from_entry(entry: dict) -> Quant | None:
    """Build a Quant from one HF tree entry, or None if it's not a selectable
    model-weight quant.

    The browser lists things the user PICKS. It must show only real model-weight
    quants — never sidecar files, which are tiny and confusing next to a
    multi-GB model (a 12B repo showing "BF16 · 0.9 GB" rows is the vision
    projector, not a 12B model). Dropped here:
      - vision projectors (`mmproj-*.gguf`) — auto-paired with the chosen quant
        via the catalog's mmproj fields, never selected directly
      - speculative-decoding draft heads (`mtp-*.gguf`) and anything in a
        subfolder (e.g. `MTP/…`) — not standalone models
      - any file with no recognizable quant code (`…-it.gguf` extras)
    """
    path = entry.get("path", "")
    if not path.lower().endswith(".gguf"):
        return None
    base = path.rsplit("/", 1)[-1]
    lowered = base.lower()
    # Subfolder files (e.g. `MTP/gemma-…-Q4_0.gguf`) are never top-level
    # selectable weights.
    if "/" in path:
        return None
    # Shards are grouped into one split quant by _split_quants.
    if parse_shard(base) is not None:
        return None
    # Vision projectors and speculative drafters (MTP heads, DFlash) are
    # sidecars, not pickable models.
    if is_sidecar_name(lowered):
        return None
    label = _parse_label(path)
    # Real weight quants carry a quant code (Q4_K_M, IQ3_S, BF16, …). Anything
    # else is repo noise — drop it so the picker never shows junk rows.
    if label is None:
        return None
    is_mmproj = False
    # LFS weights store the true size under entry["lfs"]["size"]; fall back to
    # the top-level "size" for non-LFS files.
    lfs = entry.get("lfs") or {}
    size_bytes = lfs.get("size") or entry.get("size") or 0
    return Quant(
        filename=path,
        size_gb=round(size_bytes / 1e9, 3),
        label=label,
        is_mmproj=is_mmproj,
        sha256=entry_sha256(entry),
    )


def entry_sha256(entry: dict | None) -> str:
    """The sha256 Hugging Face's tree listing records for an LFS file ("" when absent)."""
    if not isinstance(entry, dict):
        return ""
    oid = str((entry.get("lfs") or {}).get("oid") or entry.get("sha256") or "").lower()
    return oid if re.fullmatch(r"[0-9a-f]{64}", oid) else ""


def _entry_bytes(entry: dict) -> int:
    lfs = entry.get("lfs") or {}
    return int(lfs.get("size") or entry.get("size") or 0)


def _split_quants(entries: list[dict]) -> list[Quant]:
    """Group shard files (``<stem>-00001-of-00003.gguf``, top level or in a
    subfolder) into one Quant per split. A split is listed only when every shard
    is present. Sidecars (mmproj, mtp, dflash, dspark) are skipped by file or folder name."""
    groups: dict[tuple[str, str, int], dict[int, dict]] = {}
    for entry in entries:
        path = entry.get("path", "")
        if not path.lower().endswith(".gguf"):
            continue
        parts = path.split("/")
        if is_sidecar_name(parts[-1]) or any(
            folder.lower().startswith(("mmproj", "mtp", "dflash", "dspark", "eagle3")) for folder in parts[:-1]
        ):
            continue
        parsed = parse_shard(parts[-1])
        if parsed is None:
            continue
        stem, idx, total = parsed
        groups.setdefault(("/".join(parts[:-1]), stem, total), {})[idx] = entry
    out: list[Quant] = []
    for (_, stem, total), found in groups.items():
        if sorted(found) != list(range(1, total + 1)):
            continue
        label = _parse_label(stem + ".gguf")
        if label is None:
            continue
        shards = tuple((found[i]["path"], _entry_bytes(found[i])) for i in range(1, total + 1))
        out.append(Quant(
            filename=found[1]["path"].rsplit("/", 1)[-1],
            size_gb=round(sum(b for _, b in shards) / 1e9, 3),
            label=label,
            is_mmproj=False,
            shards=shards,
            sha256=entry_sha256(found[1]),
        ))
    return out


def _read_cache(hf_repo: str, revision: str | None = None) -> tuple[list[Quant], float] | None:
    """Return (quants, fetched_at) from disk, or None if no/invalid cache."""
    revision = revision or pinned_revision(hf_repo)
    p = _cache_path(hf_repo, revision)
    try:
        raw = json.loads(p.read_text())
        # Legacy pinned listings could permanently cache an empty result when
        # the weights were named without a quant suffix.
        if raw.get("header_labels") != 4 and (
                not raw["quants"] or any(isinstance(q, dict) and q.get("unsupported") for q in raw["quants"])):
            return None
        quants = [Quant(**{**q, "shards": tuple((str(a), int(b)) for a, b in q.get("shards") or ())})
                  for q in raw["quants"]]
        # A listing saved before hashes were kept is still a fallback, but never fresh.
        return quants, float(raw.get("fetched_at", 0.0)) if raw.get("hashes") else 0.0
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _cached_sha(hf_repo: str, revision: str = "main") -> str:
    """The repo commit the saved listing was taken at, "" when unknown."""
    try:
        return str(json.loads(_cache_path(hf_repo, revision).read_text()).get("sha") or "")
    except (OSError, ValueError, AttributeError):
        return ""


def repo_sha(hf_repo: str) -> str:
    """The repo's current commit on Hugging Face (one small request), "" when it cannot be told."""
    try:
        resp = httpx.get(_INFO_URL.format(repo=hf_repo), params={"expand[]": "sha"}, timeout=_TIMEOUT_SEC,
                         follow_redirects=True, headers={"User-Agent": "localcode/hf_quants"})
        resp.raise_for_status()
        sha = resp.json().get("sha")
        return sha if isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}", sha) else ""
    except (httpx.HTTPError, ValueError, AttributeError):
        return ""


def _write_cache(hf_repo: str, quants: list[Quant], revision: str = "main", sha: str = "") -> None:
    p = _cache_path(hf_repo, revision)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"header_labels": 4, "hashes": 1, "fetched_at": time.time(), "quants": [asdict(q) for q in quants]}
        if sha:
            payload["sha"] = sha
        p.write_text(json.dumps(payload, indent=2))
    except OSError:
        pass  # caching is best-effort; never fail the caller over it


def header_label(h) -> str | None:
    """The quant type most of a model's block weights use (``Q4_K``), read from its GGUF header."""
    from math import prod
    from . import hf_community as hf
    # Mixed quants often keep embeddings at higher precision. Count parameters
    # in transformer block matrices, ignoring norms, embeddings and output heads.
    counts: dict[int, int] = {}
    for t in h.tensors:
        if t.name.startswith("blk.") and t.name.endswith(".weight") and len(t.dims) >= 2:
            counts[t.type_id] = counts.get(t.type_id, 0) + prod(t.dims)
    if not counts:
        return None
    return hf.support()["types"].get(max(counts, key=counts.__getitem__))


def _header_quant(repo: str, revision: str, entry: dict) -> Quant | None:
    """Identify a standalone checkpoint without trusting its filename."""
    from . import hf_community as hf
    from .gguf_header import GGUFError, read_header
    path = entry.get("path", "")
    if (not hf.valid_repo(repo) or not re.fullmatch(r"[0-9a-f]{40}", revision)
            or not hf._safe_repo_file(path) or is_sidecar_name(path)
            or parse_shard(path) or _parse_label(path)):
        return None
    size = _entry_bytes(entry)
    if size <= 0:
        return None
    client, fetch = hf._range_fetch(f"https://huggingface.co/{repo}/resolve/{revision}/{path}")
    try:
        h = read_header(fetch, size, first=min(size, 8 << 20), limit=32 << 20)
    except (GGUFError, httpx.HTTPError):
        return None
    finally:
        client.close()
    if (not h.arch or h.metadata.get("general.type", "model") != "model"
            or h.metadata.get("split.count", 1) != 1):
        return None
    label = header_label(h)
    if not label and any(t.type_id not in hf.support()["types"] for t in h.tensors):
        # A weight type this engine has no name for: listed as unsupported, by the file's own name for it.
        label = path.rsplit("/", 1)[-1][:-len(".gguf")].rsplit("-", 1)[-1]
    if not label:
        return None
    check = hf.judge_header(h)
    reason = check["reason"] if not check["ok"] or check["cpu_types"] else ""
    return Quant(path, round(size / 1e9, 3), label, False, unsupported=reason, sha256=entry_sha256(entry))


_failed: set[str] = set()   # repos whose last listing attempt could not reach Hugging Face


def listing_failed(hf_repo: str) -> bool:
    """The last attempt to list this repo failed (so an empty or old list is not the repo's real content)."""
    return hf_repo in _failed


def fetch_quants(hf_repo: str, revision: str | None = None, revalidate: bool = False) -> list[Quant]:
    """List the GGUF quants of ``hf_repo`` (sorted by size ascending) at ``revision``
    (default: the commit its downloads are pinned to, see pinned_revision).

    Uses a 24h disk cache (a pinned commit never changes, so its listing stays
    fresh). Network/HTTP errors NEVER raise — we fall back to the on-disk cache
    if present, otherwise return []. mmproj-*.gguf sidecars are included and
    flagged via ``Quant.is_mmproj``.
    """
    revision = revision or pinned_revision(hf_repo)
    cached = _read_cache(hf_repo, revision)
    # ``revalidate`` (the picker was opened): a listing of `main` is reused only while the repo's
    # commit is the one it was taken at, so sizes uploaded since show at once. One small request.
    sha = repo_sha(hf_repo) if revalidate and revision == "main" else ""
    if cached and cached[1] and sha and sha == _cached_sha(hf_repo, revision):
        return cached[0]
    # Otherwise a fresh cache wins outright — no network call needed.
    if cached and cached[1] and not sha and (revision != "main" or (time.time() - cached[1]) < _CACHE_TTL_SEC):
        return cached[0]

    try:
        resp = httpx.get(
            _TREE_URL.format(repo=hf_repo, revision=revision),
            timeout=_TIMEOUT_SEC,
            follow_redirects=True,
            headers={"User-Agent": "localcode/hf_quants"},
        )
        resp.raise_for_status()
        entries = resp.json()
    except (httpx.HTTPError, ValueError):
        # Any network/HTTP/JSON failure: serve stale cache if we have one, else [].
        _failed.add(hf_repo)
        return cached[0] if cached else []
    _failed.discard(hf_repo)

    folder = MAINLINE_FOLDERS.get(hf_repo)
    if folder:
        quants = _mainline_quants(entries, folder)
    else:
        quants = [q for e in entries if (q := _quant_from_entry(e)) is not None]
        quants += _split_quants(entries)
        # Reuse the one-part remote path mapping used by Mainline_Support.
        # Keep downloads flat, prefer a root file, and never expose auxiliary folders.
        taken = {q.filename.casefold() for q in quants}
        for entry in entries:
            path = entry.get("path", "")
            if not re.fullmatch(r"(?i:gguf)/[A-Za-z0-9][A-Za-z0-9._-]{0,200}\.gguf", path):
                continue
            name = local_name(path)
            if name.casefold() in taken:
                continue
            nested = _quant_from_entry({**entry, "path": name})
            if nested and _entry_bytes(entry) > 0:
                quants.append(Quant(name, nested.size_gb, nested.label, False,
                                    shards=((path, _entry_bytes(entry)),), sha256=entry_sha256(entry)))
                taken.add(name.casefold())
        # Bound network work for repos containing many unnamed artifacts.
        if not quants and revision != "main":
            candidates = [e for e in entries if isinstance(e, dict)
                          and "/" not in e.get("path", "") and e.get("path", "").endswith(".gguf")
                          and not is_sidecar_name(e["path"])]
            for entry in sorted(candidates, key=_entry_bytes, reverse=True)[:3]:
                q = _header_quant(hf_repo, revision, entry)
                if q is not None:
                    quants.append(q)
            if candidates and not quants:
                return []  # retry a failed header request instead of caching it forever
    quants.sort(key=lambda q: q.size_gb)
    _write_cache(hf_repo, quants, revision, sha)
    return quants


def match_quant(labels: list[str], wanted: str) -> int | None:
    """Index of the label a reference's quant tag names (``Q4_K_M``, ``ud-q4_k_xl``): the same
    label first, then one that differs only by Unsloth's ``UD-`` prefix. Case is ignored."""
    def norm(s: str) -> str:
        return (s or "").strip().upper()

    def bare(s: str) -> str:
        return norm(s)[3:] if norm(s).startswith("UD-") else norm(s)
    w = norm(wanted)
    if not w:
        return None
    for test in (lambda l: norm(l) == w, lambda l: bare(l) == bare(w)):
        hit = next((i for i, l in enumerate(labels) if test(l)), None)
        if hit is not None:
            return hit
    return None


def forget_listing(hf_repo: str) -> None:
    """Drop the saved listing of ``hf_repo`` (every revision), so the next one is fetched
    fresh: a download that failed its hash check may have used a listing the repo moved past."""
    slug = hf_repo.replace("/", "__")
    folder = _home_dir() / "cache" / "hf_quants"
    for p in (folder / f"{slug}.json", *folder.glob(f"{slug}@*.json")):
        try:
            p.unlink()
        except OSError:
            pass


def fit_badge(size_gb: float, ram_gb: int, filename: str | None = None) -> str:
    """Fit badge for a quant whose files total ``size_gb`` on a Mac with ``ram_gb``.

    Same rule as models_catalog.recommend() and the launch check (localcode.fit):
    files plus the model's measured run-time memory must sit inside the GPU's
    working set. Returns "fits" | "tight" | "too_big".
    """
    from .fit import fit
    return fit(size_gb, ram_gb, filename)


# Memory sizes Apple has sold Apple Silicon Macs with, smallest first.
MAC_RAM_TIERS = (16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)


def smallest_mac_gb(runs, above: int = 0) -> int | None:
    """The smallest Mac memory size over ``above`` GB for which ``runs(ram_gb)`` is true,
    or None when not even the largest Mac would do."""
    return next((t for t in MAC_RAM_TIERS if t > above and runs(t)), None)


def needs_mac_gb(size_gb: float, ram_gb: int, filename: str | None = None) -> int | None:
    """For a quant too big for this Mac (fit_badge "too_big"): the smallest Mac it fits,
    e.g. 48 for "Needs a Mac with 48 GB or more". None when it fits here or nowhere."""
    if fit_badge(size_gb, ram_gb, filename) != "too_big":
        return None
    return smallest_mac_gb(lambda ram: fit_badge(size_gb, ram, filename) != "too_big", ram_gb)


def needs_mac_label(gb: int | None) -> str:
    return f"Needs a Mac with {gb} GB or more" if gb else "Too big for any Mac"


if __name__ == "__main__":  # pragma: no cover - tiny self-test
    # Badge logic on a 16 GB Mac (GPU budget 10.67 GiB = 11.45 GB, 0.5 GB margin).
    assert fit_badge(7.0, 16, "gemma-4-12b-it-UD-Q4_K_XL.gguf") == "fits"     # 7.0 + 2.2 <= 10.95
    assert fit_badge(8.7, 16, "Qwen3.8-27B-UD-IQ2_S.gguf") == "too_big"      # 8.7 * 1.47 > 11.45
    assert fit_badge(28.0, 16) == "too_big"
    # Label parsing.
    assert _parse_label("gemma-4-12b-it-UD-Q4_K_XL.gguf") == "UD-Q4_K_XL"
    assert _parse_label("Qwen3.6-35B-A3B-Q8_0.gguf") == "Q8_0"
    assert _parse_label("model-BF16.gguf") == "BF16"
    assert _parse_label("model-IQ2_M.gguf") == "IQ2_M"
    print("self-test ok")
    # Live smoke test (best-effort; offline-safe).
    qs = fetch_quants("unsloth/gemma-4-12b-it-GGUF")
    print(f"fetched {len(qs)} quants")
    for q in qs[:5]:
        print(f"  {q.label:14} {q.size_gb:6.2f} GB  mmproj={q.is_mmproj}  {q.filename}")
