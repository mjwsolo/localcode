"""LocalCode's own engine (our fork of Splash, Apache-2.0) and when a launch uses it.

Experimental: used only when it is switched on in /settings. It runs a model with GPU code written for that
model's design, about twice as fast as llama.cpp on the same file, but only for the designs in ``MODELS``, on
an M3 or newer with macOS 26.4 or newer, with the model's drafter on disk where it has one (its DFlash 2 one,
or for Gemma 4 and NemoChonk the MTP GGUF llama.cpp uses too). Every other launch, and a launch this engine refuses, uses
llama.cpp, and ``problem`` says why.

``command`` turns the llama-server command LocalCode built into this engine's, so the context, memory,
vision and thinking decisions stay in one place (ui/server_cmd.py)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import tarfile
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, NamedTuple

MIN_MACOS = (26, 4)     # the tested floor of its GPU code
MIN_CHIP = 3            # Apple GPU family 9


MTP, NONE = "mtp", ""


class Model(NamedTuple):
    architecture: str   # the GGUF's general.architecture
    layers: int         # its block_count without the prediction layers, which tells sizes of one design apart
    draft_repo: str     # its DFlash 2 drafter, MTP the GGUF the launch already names, or NONE
    revision: str
    size_bytes: int     # its model.safetensors, and that file's and config.json's sha256
    sha256: str
    config_sha256: str
    max_context: int = 1_010_000   # the most it serves; a longer request is refused, not cut
    images: bool = True            # whether it reads the model's images; False only where llama.cpp does and it does not

    @property
    def size_gb(self) -> float:
        return self.size_bytes / 1000 ** 3


MODELS = (
    Model("qwen4exp", 40, "incoai/Qwen4-35B-A3B-DFlash2", "c5a9152602", 790_326_328,
          "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1",
          "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f", 1_048_576),
    Model("qwen35", 64, "incoai/Qwen3.8-27B-DFlash2", "015e795645", 3_848_817_896,
          "67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c",
          "873e3556509b0da06e29654ba00d4944888d4b5e8a33afde25f7eb27d321e980"),
    Model("qwen35moe", 40, "incoai/Qwen3.6-35B-A3B-DFlash2", "51ef7b6923", 1_052_513_456,
          "d1f16c0ff85afbe6166fabfae998af3ec16fa11da87da4391b5e0e0a7c796a4d",
          "86d2e8e57e7c70bb867240708d00c0535ae9ed3c828dbdcb21584471c7bbce59"),
    Model("flint", 49, "incoai/Flint-DFlash2", "39b0a7f7a1", 805_137_472,
          "d5c40afcf7444a8cbb2f5db5e860390104c0b6e5df141be887bb346fabe33ebe",
          "680e3e902f94b152327ec779052b4dce9ba9e726098ac51d4d6d32826f85b2c0", 262_144),
    Model("inkling2_loop", 24, "incoai/Inkling-2-Mini-DFlash2", "4f9088ea66", 989_975_616,
          "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee",
          "d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa"),
    Model("muse-glimmer", 52, "meta-models/Muse-Glimmer-1.5-30B-assistant", "f8417c127e", 5_544_328_424,
          "8efd4ed1bdafd9f0b606a58a5c6d7fe36ae56cc0b64989140a0c5f1a8cbeecfa",
          "95cc5118840ab82671bce4f68b05d670b27794a1c7eedc4fdfe15e39a404f92c", 1_048_576),
    Model("muse-glimmer", 52, "incoai/Muse-Glimmer-30B-DFlash2", "8336acb8dc", 5_544_328_424,
          "6613c1523c785a804f6bd6e9d523da8d198e3795fe35a935da380e6f01d0defa",
          "cb684d6f688a22619a63ea1debe7d30c139c195bf3141fd86a763763ab34b5d9", 131_072),
    Model("gemma4", 30, MTP, "", 0, "", "", 262_144),
    Model("gemma4", 48, MTP, "", 0, "", "", 262_144),
    Model("cohere2moe", 49, NONE, "", 0, "", "", 500_000),
    Model("kolibri1", 50, NONE, "", 0, "", "", 262_144),
    Model("nemochonk", 40, MTP, "", 0, "", "", 1_048_576, images=False),
)


class Release(NamedTuple):
    """The engine as LocalCode downloads it: one archive holding localcode_engine/, built by scripts/pack_engine.sh."""
    version: str
    url: str
    size_bytes: int
    sha256: str


RELEASE = Release("1", "https://github.com/mjwsolo/localcode/releases/download/engine-1/localcode-engine.tar.gz",
                  118_363_021, "d868192704f8e56d57b1064e0364084781426de125dc2057ebd88732ec00d2d8")


def install_dir() -> Path:
    from .models_catalog import model_dir
    return model_dir().parent / "engine-app"


def package() -> Path | None:
    """The installed engine: a package beside LocalCode's, or the one /settings downloaded. It is not part of
    LocalCode's own package, since it is as large as the rest of it and runs on fewer Macs."""
    downloaded = install_dir() / RELEASE.version / "localcode_engine"
    if (downloaded / "engine/splash").is_file():
        return downloaded
    try:
        spec = importlib.util.find_spec("localcode_engine")
    except (ImportError, ValueError):
        return None
    for root in (spec.submodule_search_locations or ()) if spec else ():
        if (Path(root) / "engine/splash").is_file():
            return Path(root)
    return None


def enabled() -> bool:
    """The LocalCode engine switch in /settings (cli.json experimental.engine)."""
    from .hf_community import config_dir
    try:
        cli = json.loads((config_dir() / "cli.json").read_text())
        return (cli.get("experimental") or {}).get("engine") is True
    except (OSError, ValueError, AttributeError):
        return False


def _macos() -> str:
    """This Mac's macOS version. platform.mac_ver() can answer 16 on macOS 26 and later, depending on the SDK
    its Python was built with, so the kernel is asked first."""
    try:
        found = subprocess.run(["/usr/sbin/sysctl", "-n", "kern.osproductversion"],
                               capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        found = ""
    return found or platform.mac_ver()[0]


def _unsupported() -> str:
    """Why this Mac cannot run the engine, installed or not; "" when it can."""
    from .chip import detect_chip
    generation = detect_chip().generation
    if not generation or int(generation.lstrip("m")) < MIN_CHIP:
        mac = f"This Mac has an {generation.upper()} chip" if generation else "This Mac's chip was not recognised"
        return f"{mac}. LocalCode's engine needs an M{MIN_CHIP} or newer."
    version = _macos()
    try:
        supported = tuple(int(x) for x in version.split(".")[:2]) >= MIN_MACOS
    except ValueError:
        supported = False
    if not supported:
        return (f"This Mac runs macOS {version or '(unknown version)'}. LocalCode's engine needs macOS "
                f"{'.'.join(map(str, MIN_MACOS))} or newer: update in System Settings > General > Software Update.")
    return ""


def mac_problem() -> str:
    """Why the engine cannot run here now, for the person to read; "" when it can."""
    return _unsupported() or ("LocalCode's engine is not installed. Switch it on in /settings to download it."
                              if package() is None else "")


_install = SimpleNamespace(lock=threading.Lock(), running=False, pct=None, error="")


def status() -> dict:
    """For /settings: why the engine cannot run here, else what switching it on would download, and how that goes."""
    if why := _unsupported():
        return {"problem": why}
    if package() is not None:
        return {"problem": ""}
    if not RELEASE.url:
        return {"problem": "LocalCode's engine is not part of this install yet."}
    return {"problem": "", "download_mb": max(1, round(RELEASE.size_bytes / 1000 ** 2)), "installing": _install.running,
            "pct": _install.pct, "error": _install.error}


def install() -> dict:
    """Download the engine in the background: the person agreed to it in /settings. ``status`` says how it goes."""
    with _install.lock:
        before = status()
        if before["problem"] or "download_mb" not in before or _install.running:
            return before
        _install.running, _install.pct, _install.error = True, 0, ""

    def run() -> None:
        try:
            _install.error = _fetch_package()
        except Exception as e:  # noqa: BLE001 - whatever went wrong, the person is told and can try again
            _install.error = f"LocalCode's engine could not be installed ({type(e).__name__})."
        finally:
            _install.running = False
    threading.Thread(target=run, daemon=True, name="engine-install").start()
    return status()


def _fetch_package() -> str:
    """Download, check and unpack RELEASE; "" or what went wrong. A version is in place whole or not at all."""
    root = install_dir()
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 6 * RELEASE.size_bytes + 1000 ** 3:
        return "There is not enough free disk space for LocalCode's engine."
    archive, fresh = root / "engine.tar.gz.part", root / f".new-{os.getpid()}"
    try:
        digest, got = hashlib.sha256(), 0
        try:
            with urllib.request.urlopen(RELEASE.url, timeout=30) as r, open(archive, "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
                    digest.update(block)
                    got += len(block)
                    _install.pct = min(99, got * 100 // RELEASE.size_bytes)
        except OSError:
            return "LocalCode's engine could not be downloaded. Check the connection and try again."
        if digest.hexdigest() != RELEASE.sha256:
            return "The downloaded engine did not match its checksum, so it was not installed."
        shutil.rmtree(fresh, ignore_errors=True)
        with tarfile.open(archive) as tar:
            # Every entry was checked with the archive's hash; "tar" still refuses paths outside the folder.
            tar.extractall(fresh, **({"filter": "tar"} if hasattr(tarfile, "tar_filter") else {}))
        if not (fresh / "localcode_engine/engine/splash").is_file():
            return "The downloaded engine was incomplete, so it was not installed."
        target = root / RELEASE.version
        shutil.rmtree(target, ignore_errors=True)
        fresh.rename(target)
        # An older version is not removed here: a server may still be running from it.
        return ""
    finally:
        archive.unlink(missing_ok=True)
        shutil.rmtree(fresh, ignore_errors=True)


def model_for(meta: dict | None) -> Model | None:
    if not meta:
        return None
    layers = int(meta.get("n_layers") or 0) - int(meta.get("n_mtp_layers") or 0)
    found = [m for m in MODELS if (m.architecture, m.layers) == (meta.get("architecture"), layers)]
    # Muse Glimmer 1.0 and 1.5 differ in the context they were trained for, not in size.
    return next((m for m in found if m.max_context == meta.get("n_ctx_train")), found[0] if found else None)


def draft_dir(models_dir: Path, model: Model) -> Path:
    return Path(models_dir) / "drafts" / model.draft_repo.replace("/", "--")


def draft_ready(path: Path) -> bool:
    return (path / "config.json").is_file() and any(path.glob("*.safetensors")) and not any(path.glob("*.part"))


def missing_draft(models_dir: Path, meta: dict | None) -> Model | None:
    """The model whose drafter of its own this engine would use here but is not on disk. The MTP ones are the
    catalog's drafters, which come with the model."""
    if not enabled() or mac_problem():
        return None
    model = model_for(meta)
    if model is None or model.draft_repo in (MTP, NONE) or draft_ready(draft_dir(models_dir, model)):
        return None
    return model


def download_draft(models_dir: Path, model: Model, on_progress: Callable[[str], None] | None = None,
                   cancel_event: threading.Event | None = None) -> tuple[bool, str]:
    """Fetch a drafter, checked against its pinned hashes. config.json is written last: without it the drafter
    does not count as there."""
    from .bootstrap import download_model
    where = draft_dir(models_dir, model)
    where.mkdir(parents=True, exist_ok=True)
    weights = SimpleNamespace(name="The drafter", hf_repo=model.draft_repo, revision=model.revision, filename="model.safetensors",
                              size_gb=model.size_gb, size_bytes=model.size_bytes, sha256=model.sha256, shards=(),
                              local_path=where / "model.safetensors")
    ok, got = download_model(weights, on_progress=on_progress, cancel_event=cancel_event, dest=weights.local_path)
    if not ok:
        return False, got
    try:
        with urllib.request.urlopen(f"https://huggingface.co/{model.draft_repo}/resolve/{model.revision}/config.json", timeout=30) as r:
            config = r.read(1 << 20)
    except OSError as e:
        return False, f"Network error: {e}"
    if hashlib.sha256(config).hexdigest() != model.config_sha256:
        return False, "its configuration did not match its checksum"
    (where / "config.json").write_bytes(config)
    return True, str(where)


def _value(cmd: list[str], flag: str) -> str | None:
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


def problem(cmd: list[str], models_dir: Path, meta: dict | None) -> str:
    """Why llama.cpp should run the launch ``cmd`` describes, for the person to read; "" when this engine can."""
    if why := mac_problem():
        return why
    model = model_for(meta)
    if model is None:
        return "LocalCode's engine does not support this model yet."
    if "--n-cpu-moe" in cmd:
        return "This model is too big for this Mac's GPU, and only llama.cpp can share it with the CPU."
    # Without its drafter a model is no faster here.
    missing = _value(cmd, "--model-draft") is None if model.draft_repo == MTP else (
        model.draft_repo != NONE and not draft_ready(draft_dir(models_dir, model)))
    return "This model's drafter for LocalCode's engine is not downloaded." if missing else ""


def command(cmd: list[str], gguf: Path, models_dir: Path, meta: dict | None) -> list[str] | None:
    """This engine's command for the launch ``cmd`` describes, or None where llama.cpp should run it."""
    if problem(cmd, models_dir, meta):
        return None
    root, model = package(), model_for(meta)
    if model.draft_repo == NONE:
        drafter = []
    elif model.draft_repo == MTP:
        drafter = ["--mtp-model", str(Path(_value(cmd, "--model-draft")).resolve())]
        if model.architecture == "nemochonk":   # measured: 2 guesses a step 83 / 98 tok/s on prose / code, 3 75 / 99
            drafter += ["--mtp-depth", "2"]
    else:
        drafter = ["--draft-model", str(draft_dir(models_dir, model).resolve())]
    # Its own data folder, beside the models: never a Splash the user installed.
    out = ["/usr/bin/env", f"SPLASH_DATA_DIR={Path(models_dir).absolute().parent / 'engine'}",
           str(root / "python/bin/python3"), "-s", "-u", str(root / "install/launcher.py"), "serve",
           "--model", "local/model", "--model-dir", str(gguf.resolve()), *drafter,
           "--offline", "--no-webui", "--localcode", "--disable-ane", "--host", _value(cmd, "--host") or "127.0.0.1", "--port", _value(cmd, "--port") or "0",
           "--max-context", str(min(int(_value(cmd, "--ctx-size") or model.max_context), model.max_context))]
    if alias := _value(cmd, "--alias"):
        out += ["--served-model-name", alias]
    if key := _value(cmd, "--api-key"):
        out += ["--api-key", key]
    projector = _value(cmd, "--mmproj") if model.images else None
    out += ["--mmproj", str(Path(projector).resolve())] if projector else ["--language-only"]
    effort = "none" if _value(cmd, "--reasoning") == "off" else json.loads(
        _value(cmd, "--chat-template-kwargs") or "{}").get("reasoning_effort")
    if effort:
        out += ["--default-reasoning-effort", effort]
    if parallel := _value(cmd, "--parallel"):
        out += ["--max-concurrent-requests", parallel]
    idle = _value(cmd, "--sleep-idle-seconds")
    out += ["--idle-release", f"{idle}s" if idle else "off"]
    disk, limit = _value(cmd, "--cache-disk"), _value(cmd, "--cache-disk-max-size")
    if disk and limit:
        out += ["--persistent-cache", "--cache-dir", str(Path(disk) / "engine"), "--max-cache-disk", f"{limit}M"]
    else:
        out += ["--max-cache-disk", "0"]
    return out

