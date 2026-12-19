from __future__ import annotations

from pathlib import Path
import errno
import logging
import urllib.error
import socket
import os
import re
import threading
import json
import time
from typing import Callable

# Legacy hub helpers must not emit progress bars into the terminal UI.
# Model downloads use our resumable range transport; hub versions differ in
# their ability to reuse partial files after process restarts.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

class DownloadCancelled(Exception):
    """Raised inside the download machinery when a cancel Event fires, so the
    aborted transfer is not reported as a network failure."""


def _find_turboquant_source() -> Path | None:
    """Locate the TurboQuant llama.cpp fork source directory."""
    # Check relative to this package (repo checkout)
    pkg_dir = Path(__file__).resolve().parent.parent.parent  # src/localcode -> src -> repo root
    candidate = pkg_dir / "llama-cpp-turboquant"
    if (candidate / "CMakeLists.txt").exists():
        return candidate
    # Check home directory
    home_candidate = Path.home() / "llama-cpp-turboquant"
    if (home_candidate / "CMakeLists.txt").exists():
        return home_candidate
    return None


def _bundled_binary_path(name: str) -> Path | None:
    """Resolve a shipped llama.cpp binary by name, in fixed order:

    1. the copy bundled inside the package (`src/localcode/bin/`, what the
       wheel ships);
    2. the user data dir (`~/.local/share/localcode/`, a manual drop-in);
    3. a developer source build (`llama-cpp-turboquant/build/bin/`).

    Nothing here downloads, clones or compiles. If the binary is not on
    disk the answer is None and the caller reports a broken install.
    """
    bundled = Path(__file__).parent / "bin" / name
    if bundled.exists():
        return bundled
    data_binary = Path.home() / ".local" / "share" / "localcode" / name
    if data_binary.exists():
        return data_binary
    source = _find_turboquant_source()
    if source is None:
        return None
    binary = source / "build" / "bin" / name
    if binary.exists():
        return binary
    return None


def _turboquant_binary_path() -> Path | None:
    """Return path to the bundled llama-server binary."""
    return _bundled_binary_path("llama-server")


def _verified_cache_path() -> Path:
    from .hf_quants import _home_dir
    return _home_dir() / "cache" / "verified_models.json"


_VERIFIED_LOCK = threading.Lock()


def _verified_stamp(path: Path, sha256: str) -> tuple[str, list] | None:
    try:
        st = path.stat()
        return str(path.resolve()), [st.st_size, st.st_mtime_ns, str(sha256).lower()]
    except OSError:
        return None


def _remember_verified(path: Path, sha256: str, ok: bool) -> None:
    """Record a hash check of ``path`` keyed on its path, size and mtime, so it runs once per file."""
    stamp = _verified_stamp(path, sha256)
    if stamp is None:
        return
    cache = _verified_cache_path()
    with _VERIFIED_LOCK:
        try:
            data = json.loads(cache.read_text())
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        data[stamp[0]] = stamp[1] + [bool(ok)]
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(cache.name + ".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(cache)
        except OSError:
            pass


def verified_receipt(path: Path, sha256: str) -> bool | None:
    """Return the cached verification result, never read the weights on a cache miss."""
    stamp = _verified_stamp(path, sha256)
    if stamp is None:
        return False
    try:
        data = json.loads(_verified_cache_path().read_text())
        seen = data.get(stamp[0]) if isinstance(data, dict) else None
    except (OSError, ValueError):
        seen = None
    if isinstance(seen, list) and len(seen) == 4 and seen[:3] == stamp[1]:
        return bool(seen[3])
    return None


def _sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _matches_pinned_sha(path: Path, sha256: str) -> bool:
    """True when ``path`` hashes to ``sha256``. Hashed once per (path, size, mtime); later calls
    read the recorded answer."""
    from .model_files import hf_blob_sha
    blob = hf_blob_sha(path)
    if blob is not None:
        # A Hugging Face cache blob is named by its hash: no need to read 10 GB to know it.
        return blob == str(sha256).lower()
    seen = verified_receipt(path, sha256)
    if seen is not None:
        return seen
    try:
        ok = _sha256_file(path) == str(sha256).lower()
    except OSError:
        return False
    _remember_verified(path, sha256, ok)
    return ok


def _is_complete_download(p: Path, catalog_entry) -> bool:
    """Is ``p`` the whole model file ``catalog_entry`` describes?

    With a pinned exact size (``size_bytes``) the file must be exactly that size, and with a
    pinned sha256 it must hash to it (checked once per file, then remembered): upstream has
    re-published a quant under the same name a few KB apart, and a size tolerance kept the stale
    copy. Without pins, within 3% of the catalog's ``size_gb``. With no catalog entry at all (a
    GGUF the user dropped in), any file of at least 1 MiB.
    """
    sha = getattr(catalog_entry, "sha256", None)
    shards = getattr(catalog_entry, "shards", ())
    if shards:
        # Split quant: p is the first shard; every shard must be beside it at its exact size.
        if not _has_every_shard(p, catalog_entry):
            return False
        # The pinned hash is the first shard's (what _download_split verifies).
        return not sha or _matches_pinned_sha(p, sha)
    try:
        size = p.stat().st_size
    except OSError:
        return False
    if catalog_entry is None:
        return size > 1024 * 1024
    exact = getattr(catalog_entry, "size_bytes", None)
    if exact:
        if size != int(exact):
            from .models_catalog import PREVIOUS_INSTALLS
            previous = PREVIOUS_INSTALLS.get((sha, size))
            return bool(previous and _matches_pinned_sha(p, previous))
        return not sha or _matches_pinned_sha(p, sha)
    # Catalog `size_gb` is DECIMAL GB (HF's convention, e.g. 11.2 GB =
    # 11.2e9 bytes), so compare in 1000**3 — NOT 1024**3. Using binary
    # GiB here over-estimated the expected bytes by ~7% and wrongly
    # rejected complete files (a real 11.29e9-byte model "failed" an
    # expected-12.0e9 check), so the server never started.
    expected = int(catalog_entry.size_gb * 1000 ** 3)
    # Allow 3% tolerance for rounding in the catalog's GB figure.
    return size >= int(expected * 0.97)


def _has_every_shard(p: Path, choice) -> bool:
    """False for a split model with a shard missing or cut short: its first shard alone does not
    load. True for a single file."""
    shards = getattr(choice, "shards", ())
    if not shards:
        return True
    from .split_gguf import shard_names, split_complete
    return split_complete(p, {name: n for name, (_, n) in zip(shard_names(p.name), shards)})


def _verify_download_integrity(choice, path: Path, on_progress=None) -> tuple[bool, str]:
    """Verify a freshly-downloaded model file against its pinned sha256.

    Returns (ok, reason). When the catalog entry has no `sha256` set (the
    default), this is a no-op that returns (True, "") — behavior is unchanged
    for unpinned entries. When a hash IS pinned and the file does not match,
    the file is DELETED (so a poisoned artifact is never loaded or executed)
    and (False, reason) is returned.

    This is the integrity backstop the size-only completeness check is not:
    upstream can swap weights under the same filename, and TLS/host pinning
    alone does not detect a malicious or corrupted artifact served by a
    compromised upstream repo.
    """
    expected = getattr(choice, "sha256", None)
    if not expected:
        return True, ""
    if on_progress:
        on_progress(f"Verifying {path.name}...")
    try:
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        actual = h.hexdigest()
    except Exception as e:
        return False, f"Integrity check could not read {path.name}: {e}"
    if actual.lower() != str(expected).lower():
        try:
            path.unlink()
        except Exception:
            pass
        try:
            from .events import emit as _emit
            _emit("download_integrity_fail", filename=choice.filename, expected=str(expected)[:16], actual=actual[:16])
        except Exception:
            pass
        try:
            # The listing the digest came from may be out of date: list the repo afresh next time.
            from .hf_quants import forget_listing
            forget_listing(choice.hf_repo)
        except Exception:
            pass
        return False, (
            f"Integrity check FAILED for {choice.filename}: it does not match the file on "
            f"Hugging Face (expected sha256 {str(expected)[:16]}..., got {actual[:16]}...), so it "
            "was deleted. Download it again."
        )
    _remember_verified(path, expected, True)
    return True, ""


def resolve_model_arg(candidate: str | None) -> Path | None:
    """Resolve a `--model` value (or a configured model) to a downloaded GGUF.

    Accepts any of: a catalog key/tag (``"qwen38"``), a model display name
    (``"Qwen 3.8 27B (Q4)"``), a bare GGUF filename, or a full path. Returns the
    on-disk path, or None if it is not a known/downloaded model.

    This exists because both headless entry points used to accept ONLY a value
    ending in ``.gguf`` and silently ignored a tag like ``qwen38`` - falling
    through to the configured default model instead of the one the user asked
    for.
    """
    if not candidate:
        return None
    from .models_catalog import CHOICES, by_key

    name = Path(candidate).name
    if name.endswith(".gguf"):
        explicit = Path(candidate).expanduser()
        if explicit.is_file():
            from .models_catalog import by_filename
            if _is_complete_download(explicit, by_filename(name)):
                return explicit.resolve()
        return get_model_path(name)
    choice = by_key(candidate)
    if choice is None:
        choice = next((c for c in CHOICES if candidate in (c.key, c.name)), None)
    if choice is not None:
        # Prefer the catalog->disk lookup (honors alternate model dirs); fall
        # back to the choice's own path when it is present.
        return get_model_path(choice.filename) or (
            choice.local_path if choice.local_path.exists() else None
        )
    return None


def get_model_path(preferred_filename: str | None = None) -> Path | None:
    """Return path to a usable GGUF model, checking multiple locations.

    If `preferred_filename` is given, only files matching that exact name are
    returned — the caller picks the model, this just locates it on disk. If
    None, falls back to whatever is set in config or the first file in the
    canonical models dir.
    """
    from .models_catalog import CHOICES, model_dir as _model_dir

    # If we have a preferred filename but it's not in the catalog, we still
    # honor it (user might have manually dropped a GGUF in the models dir).
    catalog_entry = None
    if preferred_filename is not None:
        for c in CHOICES:
            if c.filename == preferred_filename:
                catalog_entry = c
                break

    # 1. Config model path (wins if file exists, matches preferred filename,
    # AND is the right size — a partial download from a failed attempt is
    # NOT a usable model).
    from .config import load_config
    try:
        config = load_config()
        if config.runtime.model and Path(config.runtime.model).is_file():
            p = Path(config.runtime.model)
            if (preferred_filename is None or p.name == preferred_filename) \
                    and _is_complete_download(p, catalog_entry):
                return p
    except Exception:
        pass

    # 3. Canonical download directory (same size check — a half-written file
    # in the canonical dir is a partial, not a usable model).
    if preferred_filename is not None:
        from .model_files import find_model
        candidate = find_model(preferred_filename, _model_dir())
        if candidate is not None and _is_complete_download(candidate, catalog_entry):
            return candidate
    else:
        # No preference — pick any catalog model that's already downloaded,
        # preferring the first in CHOICES order.
        for c in CHOICES:
            if c.local_path.is_file() and _has_every_shard(c.local_path, c):
                return c.local_path

    # 4. Common locations (only if no filename preference)
    if preferred_filename is None:
        from .model_files import hf_hub_cache
        for search_dir in [Path.home() / "models", hf_hub_cache()]:
            if search_dir.is_dir():
                for f in search_dir.rglob("*.gguf"):
                    # Match against any catalog filename
                    if any(c.filename == f.name and _has_every_shard(f, c) for c in CHOICES):
                        return f

    return None


def _download_parallel(url: str, dest: Path, num_threads: int = 16,
                       on_progress: Callable[[str], None] | None = None,
                       cancel_event: "threading.Event | None" = None, expected_size=None) -> None:
    from .transfer import download
    download(url, dest, workers=num_threads, progress=on_progress, cancel=cancel_event, expected_size=expected_size)


def download_model(
    choice=None,
    on_progress: Callable[[str], None] | None = None,
    cancel_event: "threading.Event | None" = None,
    dest: Path | None = None,
) -> tuple[bool, str]:
    """Download a GGUF model selected from `models_catalog.CHOICES`.

    If `choice` is None, falls back to `recommend()` — the RAM-appropriate model
    for this machine, not a hardcoded default.
    ``dest`` saves to exactly that file, without looking for one that has the repo's name: a
    projector is "mmproj-F16.gguf" in every repo, so one already on disk can be another model's.
    Returns (success, path_or_error_message).
    """
    from .models_catalog import recommend

    if choice is None:
        # No explicit choice → the RAM-appropriate model for THIS machine,
        # not a hardcoded default.
        choice = recommend()

    # Already present?
    # A split counts only with every shard beside the first at its size: the first shard alone
    # (an interrupted download) read as "downloaded", and on a first run the supervisor then
    # loaded, failed, and "downloaded" it again in a loop.
    existing = get_model_path(choice.filename) if dest is None else None
    if existing and (not getattr(choice, "shards", ()) or _is_complete_download(existing, choice)):
        return True, str(existing)

    if getattr(choice, "shards", ()):
        return _download_split(choice, on_progress, cancel_event)

    # Direct HuggingFace download (parallel, resumable via our own implementation).
    # We don't attempt Ollama pull here because Ollama's named tags don't map
    # 1:1 to unsloth's GGUF filenames — the catalog is the single source of truth.
    model_file = dest or choice.local_path
    model_dir = model_file.parent
    model_dir.mkdir(parents=True, exist_ok=True)

    # A file at the final name only counts when it's the full size — a
    # partial from an interrupted attempt must fall through to the
    # download (the hub path resumes; treating the partial as "done"
    # produced a model llama-server couldn't load).
    if model_file.exists() and _is_complete_download(model_file, choice):
        return True, str(model_file)

    # Disk-space preflight. A 33 GB download that fills the disk fails
    # cryptically near the end (and leaves a useless partial); catching
    # it up front with the real numbers is far kinder. Require headroom
    # for the bytes still needed (size minus any partial already on disk)
    # plus a 2 GB safety margin so we don't wedge the whole system.
    try:
        from .disk_space import free_bytes as _free_bytes
        partial = model_file.with_name(model_file.name + ".part")
        already = 0  # the old destination occupies disk until atomic replacement
        if partial.is_file() and not partial.is_symlink():
            # Sparse files have a full logical size before those bytes arrive.
            already += partial.stat().st_blocks * 512
        need = max(0, (getattr(choice, "size_bytes", None) or int(choice.size_gb * 1000 ** 3)) - already)
        free = _free_bytes(model_dir)
        if free < need + 2 * 1024 ** 3:
            need_gb = need / 1000 ** 3
            free_gb = free / 1000 ** 3
            return False, (
                f"Not enough disk space: {choice.name} needs ~{need_gb:.1f} GB "
                f"but only {free_gb:.1f} GB is free in {model_dir}. Free up space "
                f"or pick a smaller version in /models."
            )
    except Exception:
        # Never let the preflight itself block a download — if disk_usage
        # fails (exotic FS), fall through and let the download try.
        pass

    _rev = getattr(choice, "revision", None) or "main"
    url = f"https://huggingface.co/{choice.hf_repo}/resolve/{_rev}/{choice.filename}"
    if on_progress:
        on_progress(f"Downloading {choice.filename} (~{choice.size_gb:.1f} GB)...")

    # Completed range chunks survive failures, cancellation and process restarts.
    # Resumable parallel HTTP; completed chunks are kept across failed attempts.
    exact = getattr(choice, "size_bytes", None)
    size_check = {"expected_size": exact} if exact else {}
    ok, message = _download_with_retries(
        lambda: _download_parallel(url, model_file, num_threads=16, on_progress=on_progress,
                                   cancel_event=cancel_event, **size_check),
        model_file, on_progress, cancel_event)
    if ok:
        if exact and model_file.stat().st_size != exact:
            return False, "Downloaded model size differs from the catalog."
        ok, reason = _verify_download_integrity(choice, model_file, on_progress)
        if not ok:
            return False, reason
        return True, str(model_file)
    if message == "cancelled":
        return False, message

    # Retries exhausted. The partial stays in place, so the next attempt resumes.
    return False, message


def _download_split(
    choice,
    on_progress: Callable[[str], None] | None = None,
    cancel_event: "threading.Event | None" = None,
) -> tuple[bool, str]:
    """Download every shard of a split GGUF into the models dir (flat, original
    shard names). Shards already complete on disk are skipped; partial shards
    resume like single files. Progress is combined across shards. Returns the
    FIRST shard's path, which is what llama-server loads."""
    from .hf_quants import forget_listing, local_name
    shards = [(path, int(n)) for path, n in choice.shards]
    model_dir = choice.local_path.parent
    model_dir.mkdir(parents=True, exist_ok=True)
    total = sum(n for _, n in shards)
    pending = []
    done_bytes = 0
    for repo_path, n in shards:
        dest = model_dir / local_name(repo_path)
        if dest.is_file() and n and dest.stat().st_size == n:
            done_bytes += n
        else:
            pending.append((repo_path, n, dest))

    if pending:
        try:
            from .disk_space import free_bytes as _free_bytes
            need = 0
            for _, n, dest in pending:
                partial = dest.with_name(dest.name + ".part")
                have = 0
                if partial.is_file() and not partial.is_symlink():
                    have = partial.stat().st_blocks * 512
                need += max(0, n - have)
            free = _free_bytes(model_dir)
            if free < need + 2 * 1024 ** 3:
                return False, (
                    f"Not enough disk space: {choice.name} needs ~{need / 1000 ** 3:.1f} GB "
                    f"but only {free / 1000 ** 3:.1f} GB is free in {model_dir}. Free up space "
                    f"or pick a smaller version in /models."
                )
        except Exception:
            pass

    rev = getattr(choice, "revision", None) or "main"
    if on_progress:
        more = f" and {len(shards) - 1} more parts" if len(shards) > 1 else ""
        on_progress(f"Downloading {choice.filename}{more} (~{choice.size_gb:.1f} GB)...")
    for repo_path, n, dest in pending:
        base = done_bytes

        def shard_progress(msg: str, _base=base) -> None:
            if on_progress is None:
                return
            mb_done, _mb_total, _pct = _parse_progress(msg)
            if mb_done is None or not total:
                on_progress(msg)
                return
            got = _base + mb_done * 1048576
            tail = msg.split("%)", 1)[1] if "%)" in msg else ""
            on_progress(f"Downloading: {got // 1048576}/{total // 1048576} MB ({min(100, got * 100 // total)}%){tail}")

        url = f"https://huggingface.co/{choice.hf_repo}/resolve/{rev}/{repo_path}"
        # The exact size stops a re-uploaded shard before its gigabytes arrive, not after.
        size_check = {"expected_size": n} if n else {}
        ok, message = _download_with_retries(
            lambda: _download_parallel(url, dest, num_threads=16, on_progress=shard_progress,
                                       cancel_event=cancel_event, **size_check),
            dest, on_progress, cancel_event)
        if not ok:
            if message == _FILE_CHANGED:
                forget_listing(choice.hf_repo)
            return False, message
        if n and dest.stat().st_size != n:
            forget_listing(choice.hf_repo)
            try:
                dest.unlink()
            except OSError:
                pass
            return False, f"Download of {dest.name} was incomplete; retry the selection."
        done_bytes += n
    first = model_dir / local_name(shards[0][0])
    ok, reason = _verify_download_integrity(choice, first, on_progress)
    if not ok:
        return False, reason
    return True, str(first)


_FILE_CHANGED = ("The file on Hugging Face is not the size LocalCode expected: it was probably updated. "
                 "Pick the model again in /models.")

# A failed attempt waits this long before the next. A download keeps going while it
# makes progress: it gives up only after this many failures in a row with no new
# bytes in between, so a short outage or a refused handshake does not end a
# 200 GB download that was 90% done.
DOWNLOAD_BACKOFFS = (2, 5, 15, 30, 60)


def _download_done_bytes(dest: Path) -> int:
    """Bytes of ``dest`` already downloaded, from its resume state (0 if none)."""
    state = dest.with_name(dest.name + ".resume.json")
    try:
        data = json.loads(state.read_text())
        return len(data.get("done") or {}) * int((data.get("identity") or {}).get("chunk") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0


def _download_with_retries(attempt_once, dest: Path, on_progress=None, cancel_event=None):
    """Run ``attempt_once()`` until it succeeds. Returns (True, result) or (False, message)."""
    failures = 0
    while True:
        if cancel_event is not None and cancel_event.is_set():
            return False, "cancelled"
        before = _download_done_bytes(dest)
        try:
            return True, attempt_once()
        except DownloadCancelled:
            return False, "cancelled"
        except Exception as e:  # noqa: BLE001 - classified below
            category = _classify_download_error(e)
            if category in ("disk_full", "permission", "auth", "not_found", "changed"):
                return False, _format_download_error(category, e)
            failures = 1 if _download_done_bytes(dest) > before else failures + 1
            if failures > len(DOWNLOAD_BACKOFFS):
                return False, _format_download_error(category, e)
            delay = DOWNLOAD_BACKOFFS[failures - 1]
            if on_progress:
                on_progress(f"Hugging Face is limiting downloads, retrying in {delay}s..."
                            if category == "rate_limited" else f"Connection problem, retrying in {delay}s...")
            if cancel_event is not None:
                if cancel_event.wait(delay):
                    return False, "cancelled"
            else:
                time.sleep(delay)


def _classify_download_error(e: Exception) -> str:
    """Map a download exception to a stable category for UI + retry policy."""
    msg = (str(e) or "").lower()
    et = type(e).__name__
    code = getattr(e, "errno", None) if isinstance(e, OSError) else None
    if "no space" in msg or "disk full" in msg or "enospc" in msg or code == errno.ENOSPC:
        return "disk_full"
    # Our own folder refusing a write is not Hugging Face refusing the request.
    if isinstance(e, PermissionError) or code in (errno.EACCES, errno.EPERM, errno.EROFS):
        return "permission"
    if "differs from the catalog" in msg:  # transfer.download: the remote size is not the listed one
        return "changed"
    if et == "RateLimited" or "too many requests" in msg or re.search(r"\b429\b", msg):
        return "rate_limited"
    # A handshake or read that timed out is a network hiccup, not a certificate problem.
    if "timed out" in msg or "timeout" in msg:
        return "timeout"
    if "certificate" in msg or "ssl" in msg:
        return "ssl"
    if "proxy" in msg or re.search(r"\b407\b", msg):
        return "proxy"
    # Whole numbers only: "IncompleteRead(4038656 bytes read)" is a dropped connection, not a 403.
    if re.search(r"\b40[13]\b", msg) or "gated" in msg or "permission" in msg:
        return "auth"
    if re.search(r"\b404\b", msg) or "not found" in msg:
        return "not_found"
    if "timeout" in msg or "timed out" in msg:
        return "timeout"
    # By kind first: "nodename nor servname provided" (no DNS) says nothing about a network.
    if isinstance(e, ConnectionError | socket.gaierror | urllib.error.URLError) or _is_transport_error(e):
        return "network"
    if any(word in msg for word in ("connection", "network", "dns", "resolve", "resolution", "nodename", "unreachable", "offline")):
        return "network"
    return "unknown"


def _is_transport_error(e: Exception) -> bool:
    """An httpx connection error, without importing httpx for a check that most downloads never need."""
    return any(c.__name__ == "TransportError" and c.__module__.startswith("httpx") for c in type(e).__mro__)


def _format_download_error(category: str, e: Exception) -> str:
    """User-facing error string for a classified download failure. The raw detail goes to the log only."""
    logging.getLogger("localcode").info("download failed (%s): %s", category, str(e)[:200].replace("\n", " "))
    by_cat = {
        "disk_full":  "Could not finish the download: the disk is full. Free up space and try again.",
        "permission": "Could not save the download: LocalCode cannot write to the models folder. Fix the folder's permissions and try again.",
        "auth":       "Hugging Face did not allow the download. The model may need a sign-in or token. Check your Hugging Face token and try again.",
        "not_found":  "Could not find the model file on Hugging Face. It may have been moved or removed. Try again later.",
        "changed":    _FILE_CHANGED,
        "rate_limited": "Hugging Face is limiting downloads right now, try again in a few minutes.",
        "timeout":    "The download timed out. Check your connection and try again.",
        "proxy":      "Could not download through your proxy. Ask your IT team for the approved proxy settings, and do not share proxy passwords.",
        "network":    "Could not download: no connection. Check your internet and try again.",
        "ssl":        "Could not make a secure connection. Ask your IT team to trust your network's certificate on this Mac. Do not turn off security checks.",
        "unknown":    "Could not download the model. Try again.",
    }
    return by_cat.get(category, by_cat["unknown"])


def _parse_progress(line: str) -> tuple[int | None, int | None, int | None]:
    """Parse a download_model progress line into (downloaded_mb, total_mb, pct).

    Recognises the `_make_progress_tqdm` / `_download_parallel` format:
        "Downloading: <done>/<total> MB (<pct>%)"
    Any field that fails to parse is returned as None (callers leave the
    corresponding registry field unchanged). Non-MB lines
    ("Downloading…", "Retry 1/3 in 2s...") parse to (None, None, None).
    """
    if not isinstance(line, str):
        return (None, None, None)
    s = line.strip()
    if "MB" not in s or "/" not in s:
        return (None, None, None)
    downloaded_mb: int | None = None
    total_mb: int | None = None
    pct: int | None = None
    # Carve out the "<done>/<total> MB" segment.
    try:
        before_mb = s.split("MB", 1)[0]  # e.g. "Downloading: 1200/11200 "
        frac = before_mb.split(":", 1)[-1].strip()  # "1200/11200"
        if "/" in frac:
            d_str, t_str = frac.split("/", 1)
            d_str, t_str = d_str.strip(), t_str.strip()
            if d_str.isdigit():
                downloaded_mb = int(d_str)
            if t_str.isdigit():
                total_mb = int(t_str)
    except Exception:
        pass
    # Carve out "(<pct>%)".
    try:
        if "(" in s and "%" in s:
            pct_str = s.split("(", 1)[1].split("%", 1)[0].strip()
            if pct_str.isdigit():
                pct = int(pct_str)
    except Exception:
        pass
    return (downloaded_mb, total_mb, pct)


def download_mmproj(
    choice,
    on_progress: Callable[[str], None] | None = None,
    cancel_event: "threading.Event | None" = None,
) -> tuple[bool, str]:
    """Download the vision projector (mmproj.gguf) for a catalog entry.

    Returns (ok, path_or_error). Idempotent — short-circuits if the file
    is already present. Reuses download_model's retry/backoff/fast-path
    machinery via a proxy catalog entry that points at the mmproj file.
    """
    if not choice.supports_vision or not choice.mmproj_filename:
        return False, "Model has no vision projector defined."
    dest = choice.mmproj_path
    if dest is None:
        return False, "mmproj_path resolved to None."
    if dest.is_file() and _is_mmproj_complete(dest, choice):
        return True, str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    from dataclasses import replace
    # `mmproj_hf_filename` is what's actually in the HF repo (often
    # just "mmproj-F16.gguf" — shared across model families). It is saved
    # straight to `mmproj_filename` (unique per model family), so a generic
    # file already in the folder is neither adopted nor moved.
    hf_name = choice.mmproj_hf_filename or choice.mmproj_filename
    proxy = replace(
        choice,
        filename=hf_name,
        size_gb=choice.mmproj_size_gb or 1.0,
        mmproj_filename=None,
        mmproj_size_gb=0.0,
        mmproj_hf_filename=None,
        # The catalog's sha256 is the MODEL's digest; carrying it over made every
        # projector download fail its integrity check. A community repo's listing
        # records the projector's own digest; otherwise download_model falls back
        # to the size check.
        sha256=getattr(choice, "mmproj_sha256", None) or None,
        mmproj_sha256=None,
        size_bytes=None,
        # A split model's shard list must not ride along: the projector is one file.
        shards=(),
    )
    return download_model(proxy, on_progress=on_progress, cancel_event=cancel_event, dest=dest)


def download_drafter(
    choice,
    on_progress: Callable[[str], None] | None = None,
    cancel_event: "threading.Event | None" = None,
) -> tuple[bool, str]:
    """Download the vendor-trained speculative drafter a catalog entry ships
    with (`choice.drafter`, see models_catalog.Drafter). Idempotent. Reuses
    download_model via a proxy entry pointing at the drafter file in its own
    repo, with the drafter's exact size and sha256 so it is verified like a
    model. Returns (ok, path_or_error); a model without a drafter is not an
    error (True, "")."""
    drafter = getattr(choice, "drafter", None)
    if drafter is None:
        return True, ""
    from .models_catalog import installed_drafter_path
    dest = drafter.local_path
    if installed_drafter_path(drafter) is not None:
        return True, str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    from dataclasses import replace
    proxy = replace(
        choice,
        hf_repo=drafter.hf_repo,
        revision=drafter.revision,
        filename=drafter.hf_filename,
        size_gb=drafter.size_gb,
        size_bytes=drafter.size_bytes,
        sha256=drafter.sha256,
        mmproj_filename=None, mmproj_size_gb=0.0, mmproj_hf_filename=None,
        drafter=None,
        shards=(),  # the drafter is one file even when the model is split
    )
    return download_model(proxy, on_progress=on_progress, cancel_event=cancel_event, dest=dest)


def remove_retired_sidecars(models_dir: Path) -> list[str]:
    """Delete drafter files a previous release downloaded that the catalog has
    since replaced (models_catalog.RETIRED_SIDECARS). Only exact names from
    that list are touched; models and anything the user chose are never
    candidates. Returns the names removed."""
    from .models_catalog import RETIRED_SIDECARS
    removed: list[str] = []
    for name in RETIRED_SIDECARS:
        p = Path(models_dir) / name
        try:
            if p.is_file() or p.is_symlink():
                p.unlink()
                removed.append(name)
        except OSError:
            continue
    return removed


def _is_mmproj_complete(p: Path, choice) -> bool:
    """Cheap completeness check for the mmproj sidecar — like
    `_is_complete_download` but with 10% slack since catalog mmproj
    size estimates can be slightly off."""
    try:
        size = p.stat().st_size
    except OSError:
        return False
    if not choice.mmproj_size_gb:
        return size > 10 * 1024 * 1024  # >10 MB is presumably real
    expected = int(choice.mmproj_size_gb * 1024 ** 3)
    return size >= int(expected * 0.9)


def _make_progress_tqdm(on_progress: Callable[[str], None], cancel_event=None):
    """Build a tqdm subclass that forwards download progress to the UI.

    huggingface_hub drives BOTH of its backends — hf_xet (Rust, parallel
    chunked) and plain HTTP — through `tqdm_class(...).update(nbytes)`,
    so overriding `update` is the one hook that sees every downloaded
    byte regardless of backend. Drawing to stderr stays disabled (a real
    tqdm bar would corrupt the Textual screen); we keep our own byte
    counter (tqdm's own `n` stops counting when `disable=True`) and
    throttle the UI callback to ~2 Hz.
    """
    from huggingface_hub.utils import tqdm as _hf_tqdm

    class _ProgressTqdm(_hf_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True  # never draw to stderr
            super().__init__(*args, **kwargs)
            # `initial` is the resume offset on the HTTP path.
            self._lc_done = int(kwargs.get("initial") or 0)
            self._lc_last_emit = 0.0

        def update(self, n=1):
            # Cancelling raises out of the hub's write loop — update() is the
            # one hook driven on every downloaded byte for both backends, so it
            # is the promptest place to abort the hub path.
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelled()
            self._lc_done += int(n or 0)
            now = time.monotonic()
            if now - self._lc_last_emit >= 0.5:
                self._lc_last_emit = now
                total = int(self.total or 0)
                # Sub-MB files (e.g. config.json) used to render as
                # "0/0 MB (100%)" — integer MB truncation. Show percent
                # alone for those; MB counts only once there are whole MBs
                # to show.
                if total >= 1024 * 1024:
                    pct = min(100, self._lc_done * 100 // total) if total else 0
                    on_progress(
                        f"Downloading: {self._lc_done // (1024 * 1024)}"
                        f"/{total // (1024 * 1024)} MB ({pct}%)"
                    )
                elif total:
                    pct = min(100, self._lc_done * 100 // total)
                    on_progress(f"Downloading: {pct}%")
                else:
                    on_progress("Downloading…")
            return super().update(n)

    return _ProgressTqdm


def _try_hub_download(choice, dest: Path, on_progress: Callable[[str], None] | None,
                      cancel_event=None) -> bool:
    """Legacy Hub transport, retained for compatibility with existing callers.

    Not the default model-download path. Partial-file reuse is version-dependent;
    current Hub releases can restart interrupted files from scratch.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelled()
    if on_progress:
        on_progress(f"Downloading {choice.filename} (HuggingFace, accelerated)...")
    # Always route through our tqdm so the cancel poll fires even when there is
    # no on_progress sink (the update() hook is what aborts the hub stream).
    downloaded_path = hf_hub_download(
        repo_id=choice.hf_repo,
        filename=choice.filename,
        # Pin to the entry's revision (commit SHA/tag) when set; defaults to
        # "main" (unchanged behavior). Pinning makes an upstream weight swap
        # under the same filename visible instead of silent.
        revision=getattr(choice, "revision", None) or "main",
        local_dir=str(dest.parent),
        tqdm_class=_make_progress_tqdm(on_progress or (lambda _l: None), cancel_event),
    )
    # huggingface_hub may write to a slightly different filename inside
    # local_dir; symlink/rename to our expected dest.
    dp = Path(downloaded_path)
    if dp.resolve() != dest.resolve():
        try:
            if dest.exists():
                dest.unlink()
            dp.rename(dest)
        except Exception:
            # Last resort: copy
            import shutil as _sh
            _sh.copyfile(dp, dest)
    return dest.is_file()
