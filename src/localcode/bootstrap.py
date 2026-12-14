from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable, TypeVar

# Legacy hub helpers must not emit progress bars into the terminal UI.
# Model downloads use our resumable range transport; hub versions differ in
# their ability to reuse partial files after process restarts.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

# ── Background model-download manager ────────────────────────────────
#
# Guards _DOWNLOADS and _DOWNLOAD_QUEUE together. Every read/mutation of
# either structure happens inside this lock. Callers NEVER hold the lock
# while doing I/O — copies are returned, not live references.
_DOWNLOAD_LOCK = threading.Lock()

# model_key -> status dict (the EXACT shape in the contract).
_DOWNLOADS: dict[str, dict] = {}

# model_keys waiting for a free slot, FIFO. Each also has a "queued"
# entry in _DOWNLOADS.
_DOWNLOAD_QUEUE: list[str] = []

# model_key -> choice, captured at enqueue so the worker still has its
# ModelChoice after waiting in the queue.
_DOWNLOAD_CHOICES: dict[str, object] = {}

# model_key -> cancel Event. Set by cancel_download; polled by the parallel
# downloader (and the hub progress hook) so an in-flight transfer aborts
# promptly instead of running to completion after the user backs out.
_DOWNLOAD_CANCEL: dict[str, "threading.Event"] = {}


class DownloadCancelled(Exception):
    """Raised inside the download machinery when a cancel Event fires, so the
    aborted transfer is not reported as a network failure."""

# Max concurrent ACTIVE downloads (status == "downloading"). The rest sit
# in _DOWNLOAD_QUEUE with status "queued" until a slot frees.
_MAX_ACTIVE_DOWNLOADS = 2

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

# .browser import removed during T0.9 purge.
from .config import AppConfig, get_config_path, init_config_file, save_config
from .models import ALIASES, GEMMA_PROFILES, get_runtime_model, resolve_profile
from .performance import MachineProfile, PerformancePreset, apply_preset, benchmark_report, should_promote_legacy_default_to_laptop_26b
from .runtime import LocalCodeRuntimeGateway


@dataclass(frozen=True)
class SetupStep:
    key: str
    phase: str
    detail: str


PROFILE_HINTS = {
    "gemma4-e2b": "faster for small machines",
    "gemma4-e4b": "balanced default for most laptops",
    "gemma4-26b-laptop": "best local quality/speed tradeoff on Apple Silicon laptops",
    "gemma4-26b-moe": "stronger coding on bigger local rigs",
    "gemma4-31b": "best quality for large local workstations",
}



def _reason(text: str) -> str:
    parts = [chunk.strip() for chunk in text.split(".") if chunk.strip()]
    return "\n".join(f"- {part}" for part in parts[:2]) or f"- {text.strip()}"


def _progress_lines(steps: list[SetupStep], current_key: str) -> str:
    current_index = next((idx for idx, step in enumerate(steps) if step.key == current_key), 0)
    rows: list[str] = []
    for idx, step in enumerate(steps, start=1):
        if idx - 1 < current_index:
            marker = "[green]done [/green]"
        elif idx - 1 == current_index:
            marker = "[bold bright_green]now  [/bold bright_green]"
        else:
            marker = "[dim]next [/dim]"
        rows.append(f"{marker} {idx}/{len(steps)} {step.phase}")
    return "\n".join(rows)


MINER_FRAMES = [
    "  [green]/[/]\n [green]/[/]\n[green]/[/]\n",
    " [green]/[/]\n[green]/[/]\n[green]*[/]\n",
    "[green]/[/]\n[green]*[/]\n \n",
    " [green]/[/]\n[green]/[/]\n[green]*[/]\n",
]


def _runner_panel(label: str, detail: str, tick: int, steps: list[SetupStep], current_key: str) -> Panel:
    miner = MINER_FRAMES[tick % len(MINER_FRAMES)]
    current_index = next((idx for idx, step in enumerate(steps) if step.key == current_key), 0)
    brand = None  # no branding in bootstrap — app banner handles it
    status = Panel.fit(
        f"{miner}\n"
        f"[bold]phase[/bold]: {label}\n"
        f"[bold]step[/bold]:  {current_index + 1}/{len(steps)}\n"
        f"[bold]now[/bold]:   {detail}\n\n"
        f"{_progress_lines(steps, current_key)}\n\n"
        f"[dim]LocalCode is active. Press Ctrl-C to cancel.[/dim]",
        title="[green]Status[/green]",
        border_style="bright_green",
    )
    return Panel.fit(status, border_style="green")


_progress_status: dict[str, str] = {}

# Generic return type for run_with_runner (the TypeVar was imported but never
# bound — ruff F821, and it broke the E9/F82 lint gate in CI).
T = TypeVar("T")


def run_with_runner(console: Console, step: SetupStep, steps: list[SetupStep], fn: Callable[[], T]) -> T:
    result: dict[str, T] = {}
    error: dict[str, BaseException] = {}
    _progress_status["line"] = ""

    def worker() -> None:
        try:
            result["value"] = fn()
        except BaseException as exc:  # pragma: no cover
            error["value"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    tick = 0
    with Live(_runner_panel(step.phase, step.detail, tick, steps, step.key), console=console, refresh_per_second=6) as live:
        while thread.is_alive():
            tick += 1
            detail = step.detail
            progress_line = _progress_status.get("line", "")
            if progress_line:
                detail = f"{step.detail}\n[dim]{progress_line}[/dim]"
            live.update(_runner_panel(step.phase, detail, tick, steps, step.key))
            time.sleep(0.16)
    _progress_status["line"] = ""
    if "value" in error:
        raise error["value"]
    return result["value"]


def _set_progress(line: str) -> None:
    """Callback for streaming progress into the runner panel."""
    _progress_status["line"] = line.strip()[-80:]  # keep last 80 chars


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


_BINARY_RELEASE_URL = "https://github.com/mjwsolo/localcode/releases/download/v{version}/llama-server-{platform}"

def download_turboquant_binary(on_progress: Callable[[str], None] | None = None) -> tuple[bool, str]:
    """Download pre-built llama-server binary from GitHub Releases."""
    import ssl
    import urllib.request
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "darwin" and machine == "arm64":
        plat = "macos-arm64"
    elif system == "linux" and machine in ("x86_64", "amd64"):
        plat = "linux-x86_64"
    else:
        return False, f"No pre-built binary for {system}-{machine}. Clone the repo and build from source."

    version = "0.1.8"
    url = _BINARY_RELEASE_URL.format(version=version, platform=plat)
    data_dir = Path.home() / ".local" / "share" / "localcode"
    data_dir.mkdir(parents=True, exist_ok=True)
    binary = data_dir / "llama-server"

    if on_progress:
        on_progress(f"downloading llama-server for {plat}...")
    try:
        try:
            import certifi
            ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ssl_ctx = ssl.create_default_context()
        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl_ctx))
        urllib.request.install_opener(opener)
        urllib.request.urlretrieve(url, str(binary))
        binary.chmod(0o755)
        return True, str(binary)
    except ssl.SSLCertVerificationError:
        # SECURITY: never fetch an EXECUTABLE over an unverified connection — a
        # network attacker could swap in a malicious binary. If cert
        # verification fails, the fix is to repair the trust store, not to
        # accept any cert.
        return False, (
            "Download failed: TLS certificate verification failed. Update your "
            "certificates (`pip install -U certifi`), or build llama-cpp-"
            "turboquant from source. LocalCode will not download an executable "
            "over an unverified connection."
        )
    except Exception as e:
        return False, f"Download failed: {e}\nReinstall localcode; the server ships inside the package."


def _is_complete_download(p: Path, catalog_entry) -> bool:
    """Cheap completeness check: file must exist AND be within 1% of the
    catalog's declared `size_gb`. A partial download from a failed attempt
    will be far smaller (or in rare GGUF tail-buffer cases, slightly off).

    If we have no catalog entry to compare against (user dropped a manual
    GGUF), trust the file as long as it's at least 1 MiB — better than
    rejecting legitimate user files.
    """
    shards = getattr(catalog_entry, "shards", ())
    if shards:
        # Split quant: p is the first shard; every shard must be beside it at its exact size.
        from .split_gguf import shard_names, split_complete
        return split_complete(p, {name: n for name, (_, n) in zip(shard_names(p.name), shards)})
    try:
        size = p.stat().st_size
    except OSError:
        return False
    if catalog_entry is None:
        return size > 1024 * 1024
    # Catalog `size_gb` is DECIMAL GB (HF's convention, e.g. 11.2 GB =
    # 11.2e9 bytes), so compare in 1000**3 — NOT 1024**3. Using binary
    # GiB here over-estimated the expected bytes by ~7% and wrongly
    # rejected complete files (a real 11.29e9-byte model "failed" an
    # expected-12.0e9 check), so the server never started.
    expected = int(catalog_entry.size_gb * 1000 ** 3)
    # Allow 3% tolerance for rounding in the catalog's GB figure.
    return size >= int(expected * 0.97)


def _verify_download_integrity(choice, path: Path) -> tuple[bool, str]:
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
        return False, (
            f"Integrity check FAILED for {choice.filename}: expected sha256 "
            f"{expected}, got {actual}. The file was deleted — LocalCode will "
            "not load a model whose contents don't match the pinned hash."
        )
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
            if c.local_path.is_file():
                return c.local_path

    # 4. Common locations (only if no filename preference)
    if preferred_filename is None:
        for search_dir in [Path.home() / "models", Path.home() / ".cache" / "huggingface"]:
            if search_dir.is_dir():
                for f in search_dir.rglob("*.gguf"):
                    # Match against any catalog filename
                    if any(c.filename == f.name for c in CHOICES):
                        return f

    return None


def _download_parallel(url: str, dest: Path, num_threads: int = 16,
                       on_progress: Callable[[str], None] | None = None,
                       cancel_event: "threading.Event | None" = None) -> None:
    from .transfer import download
    download(url, dest, workers=num_threads, progress=on_progress, cancel=cancel_event)


def download_model(
    choice=None,
    on_progress: Callable[[str], None] | None = None,
    cancel_event: "threading.Event | None" = None,
) -> tuple[bool, str]:
    """Download a GGUF model selected from `models_catalog.CHOICES`.

    If `choice` is None, falls back to `recommend()` — the RAM-appropriate model
    for this machine, not a hardcoded default.
    Returns (success, path_or_error_message).
    """
    from .models_catalog import recommend

    if choice is None:
        # No explicit choice → the RAM-appropriate model for THIS machine,
        # not a hardcoded default.
        choice = recommend()

    # Already present?
    existing = get_model_path(choice.filename)
    if existing:
        return True, str(existing)

    if getattr(choice, "shards", ()):
        return _download_split(choice, on_progress, cancel_event)

    # Direct HuggingFace download (parallel, resumable via our own implementation).
    # We don't attempt Ollama pull here because Ollama's named tags don't map
    # 1:1 to unsloth's GGUF filenames — the catalog is the single source of truth.
    model_dir = choice.local_path.parent
    model_dir.mkdir(parents=True, exist_ok=True)
    model_file = choice.local_path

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
        import shutil as _shutil
        partial = model_file.with_name(model_file.name + ".part")
        already = model_file.stat().st_size if model_file.exists() else 0
        if partial.is_file() and not partial.is_symlink():
            # Sparse files have a full logical size before those bytes arrive.
            already += partial.stat().st_blocks * 512
        need = max(0, int(choice.size_gb * 1000 ** 3) - already)
        free = _shutil.disk_usage(model_dir).free
        if free < need + 2 * 1024 ** 3:
            need_gb = need / 1000 ** 3
            free_gb = free / 1000 ** 3
            return False, (
                f"Not enough disk space: {choice.name} needs ~{need_gb:.1f} GB "
                f"but only {free_gb:.1f} GB is free in {model_dir}. Free up space "
                f"or pick a smaller quant in /model."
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
    last_err: Exception | None = None
    last_err_category = "unknown"
    backoffs = [0, 2, 5]  # seconds; 3 attempts total
    for attempt, delay in enumerate(backoffs, start=1):
        # Bail before spending a retry (or its backoff sleep) if cancelled.
        if cancel_event is not None and cancel_event.is_set():
            return False, "cancelled"
        if delay:
            if on_progress:
                on_progress(f"Retry {attempt}/{len(backoffs)} in {delay}s...")
            import time as _t
            _t.sleep(delay)
        # Resumable parallel HTTP is the default transport.
        try:
            _download_parallel(
                url, model_file, num_threads=16,
                on_progress=on_progress, cancel_event=cancel_event,
            )
            ok, reason = _verify_download_integrity(choice, model_file)
            if not ok:
                return False, reason
            return True, str(model_file)
        except DownloadCancelled:
            return False, "cancelled"
        except Exception as e:
            last_err = e
            last_err_category = _classify_download_error(e)
            if last_err_category in ("disk_full", "auth", "not_found"):
                return False, _format_download_error(last_err_category, e)
            # Keep the partial file for the next retry attempt.

    # All retries exhausted. Leave the partial in place — user can restart
    # localcode and the next download attempt will resume from where this
    # one left off.
    return False, _format_download_error(
        last_err_category,
        last_err or RuntimeError("unknown download error"),
    )


def _sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_split(
    choice,
    on_progress: Callable[[str], None] | None = None,
    cancel_event: "threading.Event | None" = None,
) -> tuple[bool, str]:
    """Download every shard of a split GGUF into the models dir (flat, original
    shard names). Shards already complete on disk are skipped; partial shards
    resume like single files. Progress is combined across shards. Returns the
    FIRST shard's path, which is what llama-server loads."""
    from .hf_quants import SHARED_LAST_SHARD, local_name
    from .split_gguf import shard_names
    shards = [(path, int(n)) for path, n in choice.shards]
    model_dir = choice.local_path.parent
    model_dir.mkdir(parents=True, exist_ok=True)
    shared = SHARED_LAST_SHARD.get(choice.hf_repo)
    # Each shard's name beside the first, which is what llama-server and every check look for.
    expected = [model_dir / name for name in shard_names(local_name(shards[0][0]))]

    def dest_for(repo_path: str) -> Path:
        # A part the repo ships once for every quant is stored once, under its own name.
        if shared is not None and repo_path == shared.hf_filename:
            return model_dir / shared.filename
        return model_dir / local_name(repo_path)

    total = sum(n for _, n in shards)
    pending = []
    done_bytes = 0
    for (repo_path, n), named in zip(shards, expected):
        dest = dest_for(repo_path)
        if any(p.is_file() and n and p.stat().st_size == n for p in (dest, named)):
            done_bytes += n
        else:
            pending.append((repo_path, n, dest))

    if pending:
        try:
            import shutil as _shutil
            need = 0
            for _, n, dest in pending:
                partial = dest.with_name(dest.name + ".part")
                have = 0
                if partial.is_file() and not partial.is_symlink():
                    have = partial.stat().st_blocks * 512
                need += max(0, n - have)
            free = _shutil.disk_usage(model_dir).free
            if free < need + 2 * 1024 ** 3:
                return False, (
                    f"Not enough disk space: {choice.name} needs ~{need / 1000 ** 3:.1f} GB "
                    f"but only {free / 1000 ** 3:.1f} GB is free in {model_dir}. Free up space "
                    f"or pick a smaller quant in /model."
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
        last_err: Exception | None = None
        last_cat = "unknown"
        ok = False
        for attempt, delay in enumerate([0, 2, 5], start=1):
            if cancel_event is not None and cancel_event.is_set():
                return False, "cancelled"
            if delay:
                if on_progress:
                    on_progress(f"Retry {attempt}/3 in {delay}s...")
                time.sleep(delay)
            try:
                _download_parallel(url, dest, num_threads=16, on_progress=shard_progress, cancel_event=cancel_event)
                ok = True
                break
            except DownloadCancelled:
                return False, "cancelled"
            except Exception as e:
                last_err, last_cat = e, _classify_download_error(e)
                if last_cat in ("disk_full", "auth", "not_found"):
                    return False, _format_download_error(last_cat, e)
        if not ok:
            return False, _format_download_error(last_cat, last_err or RuntimeError("unknown download error"))
        if n and dest.stat().st_size != n:
            try:
                dest.unlink()
            except OSError:
                pass
            return False, f"Download of {dest.name} was incomplete; retry the selection."
        if shared is not None and repo_path == shared.hf_filename:
            if on_progress:
                on_progress(f"Verifying {dest.name}...")
            try:
                matches = _sha256_file(dest) == shared.sha256
            except OSError:
                matches = False
            if not matches:
                try:
                    dest.unlink()
                except OSError:
                    pass
                return False, f"Download of {dest.name} did not match its checksum; retry the selection."
        done_bytes += n
    for (repo_path, n), named in zip(shards, expected):
        dest = dest_for(repo_path)
        if dest != named and not (named.is_file() and named.stat().st_size == n):
            try:
                if named.exists() or named.is_symlink():
                    named.unlink()
                os.link(dest, named)    # same file, no extra disk
            except OSError as e:
                return False, f"Could not place {named.name}: {e}"
    first = expected[0]
    ok, reason = _verify_download_integrity(choice, first)
    if not ok:
        return False, reason
    return True, str(first)


def _classify_download_error(e: Exception) -> str:
    """Map a download exception to a stable category for UI + retry policy."""
    msg = (str(e) or "").lower()
    et = type(e).__name__
    if "no space" in msg or "disk full" in msg or "enospc" in msg or et == "OSError" and "28" in msg:
        return "disk_full"
    if "ssl" in msg or "certificate" in msg:
        return "ssl"
    if "proxy" in msg or "407" in msg:
        return "proxy"
    if "401" in msg or "403" in msg or "gated" in msg or "permission" in msg:
        return "auth"
    if "404" in msg or "not found" in msg:
        return "not_found"
    if "timeout" in msg or "timed out" in msg:
        return "timeout"
    if "connection" in msg or "network" in msg or "dns" in msg or "resolve" in msg:
        return "network"
    return "unknown"


def _format_download_error(category: str, e: Exception) -> str:
    """User-facing error string for a classified download failure."""
    raw = str(e)[:200].replace("\n", " ").strip()
    by_cat = {
        "disk_full":  f"Not enough disk space to finish the download. Free up space and retry.\n[{raw}]",
        "auth":       f"Hugging Face rejected the request — model may be gated or require a token.\n[{raw}]",
        "not_found":  f"Model file not found on Hugging Face — the catalog entry's filename may be stale.\n[{raw}]",
        "timeout":    f"Download timed out. Check your connection and retry.\n[{raw}]",
        "proxy":      "Proxy blocked the download. Ask IT for the approved proxy configuration; do not share proxy credentials.",
        "network":    f"Network error during download. Check your connection and retry.\n[{raw}]",
        "ssl":        f"SSL/TLS error during download — ask your IT team to configure the corporate CA in your Python trust store. Do not disable TLS verification.\n[{raw}]",
        "unknown":    f"Model download failed: {raw}",
    }
    return by_cat.get(category, by_cat["unknown"])


# ── Background model-download public API ─────────────────────────────
#
# Built ON TOP of download_model() — its resume / disk-preflight /
# retry / progress behaviour is reused unchanged. These functions only
# manage a thread-safe registry of in-flight downloads and a 2-slot
# scheduler; the actual byte-moving is still download_model().


def model_key_for(choice) -> str:
    """Stable registry key for a catalog choice — its unique filename."""
    return choice.filename


def is_download_complete(choice) -> bool:
    """True iff a fully-downloaded, correctly-sized file exists on disk.

    Reuses get_model_path's existing completeness logic (which runs
    _is_complete_download against the catalog entry) — no new size math.
    """
    return get_model_path(choice.filename) is not None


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


def _apply_progress(key: str, line: str) -> None:
    """Parse a progress line and update the registry entry under the lock."""
    downloaded_mb, total_mb, pct = _parse_progress(line)
    if downloaded_mb is None and total_mb is None and pct is None:
        return
    with _DOWNLOAD_LOCK:
        entry = _DOWNLOADS.get(key)
        if entry is None:
            return
        # A progress line that arrives after the download finished (a worker
        # flushing its last output, or a stale worker for the same key) must
        # never move a finished entry backwards: 'done' stays at 100.
        if entry.get("status") in ("done", "failed"):
            return
        if downloaded_mb is not None:
            entry["downloaded_mb"] = downloaded_mb
        if total_mb is not None:
            entry["total_mb"] = total_mb
        if pct is not None:
            entry["progress_pct"] = pct


def _maybe_start_next() -> None:
    """Promote queued downloads into running threads up to the slot cap.

    MUST be called while holding _DOWNLOAD_LOCK.
    """
    active = sum(1 for e in _DOWNLOADS.values() if e["status"] == "downloading")
    while active < _MAX_ACTIVE_DOWNLOADS and _DOWNLOAD_QUEUE:
        key = _DOWNLOAD_QUEUE.pop(0)
        entry = _DOWNLOADS.get(key)
        choice = _DOWNLOAD_CHOICES.get(key)
        if entry is None or choice is None:
            continue
        entry["status"] = "downloading"
        threading.Thread(
            target=_run_download, args=(key, choice), daemon=True
        ).start()
        active += 1


def _run_download(key: str, choice) -> None:
    """Daemon worker — runs download_model OUTSIDE the lock during I/O."""
    on_progress = lambda line: _apply_progress(key, line)
    with _DOWNLOAD_LOCK:
        cancel_event = _DOWNLOAD_CANCEL.get(key)
    try:
        ok, result = download_model(
            choice, on_progress=on_progress, cancel_event=cancel_event
        )
    except Exception as exc:  # pragma: no cover - defensive; download_model traps its own
        ok, result = False, str(exc)
    try:
        with _DOWNLOAD_LOCK:
            entry = _DOWNLOADS.get(key)
            # A cancelled download has already had its entry dropped by
            # cancel_download; don't resurrect it as "failed".
            if entry is not None and not (
                cancel_event is not None and cancel_event.is_set()
            ):
                if ok:
                    entry["status"] = "done"
                    entry["progress_pct"] = 100
                    entry["error"] = None
                else:
                    entry["status"] = "failed"
                    entry["error"] = result
    finally:
        with _DOWNLOAD_LOCK:
            _maybe_start_next()


def start_background_download(choice) -> str:
    """Enqueue a background download for `choice`; return its model_key.

    Returns immediately. The actual download runs on a daemon thread via
    download_model(), respecting the _MAX_ACTIVE_DOWNLOADS slot cap.
    Idempotent: an already-complete model registers as "done" with no
    thread, and a second caller for an in-flight key joins the existing
    download rather than starting a parallel one.
    """
    key = model_key_for(choice)
    seeded_total = int(choice.size_gb * 1000)
    with _DOWNLOAD_LOCK:
        if is_download_complete(choice):
            _DOWNLOADS[key] = {
                "model_key": key,
                "name": choice.name,
                "progress_pct": 100,
                "downloaded_mb": seeded_total,
                "total_mb": seeded_total,
                "status": "done",
                "error": None,
            }
            return key
        existing = _DOWNLOADS.get(key)
        if existing is not None and existing["status"] in ("queued", "downloading"):
            return key
        _DOWNLOADS[key] = {
            "model_key": key,
            "name": choice.name,
            "progress_pct": 0,
            "downloaded_mb": 0,
            "total_mb": seeded_total,
            "status": "queued",
            "error": None,
        }
        _DOWNLOAD_CHOICES[key] = choice
        # Fresh (cleared) cancel Event per download; cancel_download sets it.
        _DOWNLOAD_CANCEL[key] = threading.Event()
        _DOWNLOAD_QUEUE.append(key)
        _maybe_start_next()
    return key


def cancel_download(key: str) -> bool:
    """Cancel an in-flight (or queued) background download, retaining its
    checkpointed partial file. Returns True iff there was something to cancel.

    Sets the download's cancel Event (so the worker thread aborts promptly),
    drops the registry/queue entry so the row reverts to "not downloaded",
    while preserving partial bytes for a later retry. Safe to call when nothing is
    downloading (returns False) and safe to call twice.
    """
    with _DOWNLOAD_LOCK:
        event = _DOWNLOAD_CANCEL.get(key)
        entry = _DOWNLOADS.get(key)
        # Only queued/downloading entries are cancellable; a done/failed entry
        # (or no entry at all) means there's nothing in flight to stop.
        active = entry is not None and entry["status"] in ("queued", "downloading")
        if event is not None:
            event.set()
        if key in _DOWNLOAD_QUEUE:
            _DOWNLOAD_QUEUE.remove(key)
        _DOWNLOADS.pop(key, None)
        _DOWNLOAD_CHOICES.pop(key, None)
        _DOWNLOAD_CANCEL.pop(key, None)
    if not active:
        return False
    # Keep checkpointed bytes so selecting the model again resumes.
    # A freed slot may let a queued download start now.
    with _DOWNLOAD_LOCK:
        _maybe_start_next()
    return True


def download_status(key: str) -> dict | None:
    """Return a shallow copy of the registry entry for `key`, or None."""
    with _DOWNLOAD_LOCK:
        entry = _DOWNLOADS.get(key)
        return dict(entry) if entry is not None else None


def list_active_downloads() -> list[dict]:
    """Return copies of all in-flight entries: downloading first, then queued.

    Terminal (done/failed) entries are excluded — query those via
    download_status. "queued" entries are ordered by their position in
    the FIFO _DOWNLOAD_QUEUE.
    """
    with _DOWNLOAD_LOCK:
        downloading = [
            dict(e) for e in _DOWNLOADS.values() if e["status"] == "downloading"
        ]
        queued = [
            dict(_DOWNLOADS[k])
            for k in _DOWNLOAD_QUEUE
            if k in _DOWNLOADS and _DOWNLOADS[k]["status"] == "queued"
        ]
        return downloading + queued


def download_mmproj(
    choice,
    on_progress: Callable[[str], None] | None = None,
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
    # just "mmproj-F16.gguf" — shared across model families). We download
    # under THAT name, then rename to `mmproj_filename` (which is unique
    # per model family) so the Gemma and Qwen projectors don't overwrite
    # each other in the shared model_dir.
    hf_name = choice.mmproj_hf_filename or choice.mmproj_filename
    proxy = replace(
        choice,
        filename=hf_name,
        size_gb=choice.mmproj_size_gb or 1.0,
        mmproj_filename=None,
        mmproj_size_gb=0.0,
        mmproj_hf_filename=None,
        # The catalog's sha256 is the MODEL's digest; carrying it over made every
        # projector download fail its integrity check. The projector has no
        # recorded digest, so download_model falls back to the size check.
        sha256=None,
        size_bytes=None,
        # A split model's shard list must not ride along: the projector is one file.
        shards=(),
    )
    ok, result = download_model(proxy, on_progress=on_progress)
    if not ok:
        return ok, result
    # Rename to the catalog's local filename if it differs from the HF name.
    from pathlib import Path as _P
    downloaded = _P(result)
    if downloaded.name != choice.mmproj_filename:
        target = dest  # choice.mmproj_path resolved earlier
        try:
            if target.exists():
                target.unlink()
            downloaded.rename(target)
            return True, str(target)
        except Exception as e:
            return False, f"Couldn't rename mmproj to {target.name}: {e}"
    return ok, result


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
    dest = drafter.local_path
    if dest.is_file() and dest.stat().st_size == drafter.size_bytes:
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
    ok, result = download_model(proxy, on_progress=on_progress, cancel_event=cancel_event)
    if not ok:
        return ok, result
    downloaded = Path(result)
    if downloaded != dest:
        try:
            if dest.exists():
                dest.unlink()
            downloaded.rename(dest)
            # the HF path may have put it in a subfolder (MTP/...); drop it if empty
            try:
                downloaded.parent.rmdir()
            except OSError:
                pass
        except Exception as e:  # noqa: BLE001
            return False, f"Couldn't rename drafter to {dest.name}: {e}"
    return True, str(dest)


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


def detect_llama_cpp_server_command() -> str | None:
    for candidate in ("llama-server", "llama_cpp.server"):
        if shutil.which(candidate):
            return candidate
    return None




def install_python_packages(packages: list[str]) -> tuple[bool, str]:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", *packages],
        capture_output=True,
        text=True,
        check=False,
    )
    output = (result.stdout + "\n" + result.stderr).strip()
    return result.returncode == 0, output or f"Installed {' '.join(packages)}."

