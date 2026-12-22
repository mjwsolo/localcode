"""LocalCode's own engine (our fork of Splash, Apache-2.0) and when a launch uses it.

Experimental: used only when it is switched on in /settings. It runs a model with GPU code written for that
model's design, about twice as fast as llama.cpp on the same file, but only for the designs in ``MODELS``, on
an M3 or newer with macOS 26.4 or newer, with the model's drafter on disk where it has one (its DFlash 2 one,
or for Gemma 4 and NemoChonk the MTP GGUF llama.cpp uses too). Every other launch, and a launch this engine refuses, uses
llama.cpp, and ``problem`` says why.

``command`` turns the llama-server command LocalCode built into this engine's, so the context, memory,
vision and thinking decisions stay in one place (ui/server_cmd.py)."""
from __future__ import annotations

import importlib.util
import json
import platform
import subprocess
from pathlib import Path
from typing import NamedTuple

MIN_MACOS = (26, 4)     # the tested floor of its GPU code
MIN_CHIP = 3            # Apple GPU family 9


MTP, NONE = "mtp", ""


class Model(NamedTuple):
    architecture: str   # the GGUF's general.architecture
    layers: int         # its block_count without the prediction layers, which tells sizes of one design apart
    draft_repo: str     # its DFlash 2 drafter, MTP the GGUF the launch already names, or NONE
    revision: str
    size_gb: float
    max_context: int = 1_010_000   # the most it serves; a longer request is refused, not cut


MODELS = (
    Model("qwen4exp", 40, "incoai/Qwen4-35B-A3B-DFlash2", "c5a9152602", 0.79, 1_048_576),
    Model("qwen35", 64, "incoai/Qwen3.8-27B-DFlash2", "015e795645", 3.85),
    Model("qwen35moe", 40, "incoai/Qwen3.6-35B-A3B-DFlash2", "51ef7b6923", 1.05),
    Model("flint", 49, "incoai/Flint-DFlash2", "39b0a7f7a1", 0.81, 262_144),
    Model("inkling2_loop", 24, "incoai/Inkling-2-Mini-DFlash2", "4f9088ea66", 0.99),
    Model("muse-glimmer", 52, "meta-models/Muse-Glimmer-1.5-30B-assistant", "f8417c127e", 5.54, 1_048_576),
    Model("muse-glimmer", 52, "incoai/Muse-Glimmer-30B-DFlash2", "8336acb8dc", 5.54, 131_072),
    Model("gemma4", 30, MTP, "", 0.0, 262_144),
    Model("gemma4", 48, MTP, "", 0.0, 262_144),
    Model("cohere2moe", 49, NONE, "", 0.0, 500_000),
    Model("kolibri1", 50, NONE, "", 0.0, 262_144),
    Model("nemochonk", 40, MTP, "", 0.0, 1_048_576),
)


def package() -> Path | None:
    """The installed engine: a package of its own, since it is as large as the rest of LocalCode."""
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


def mac_problem() -> str:
    """Why this Mac cannot run the engine, for the person to read; "" when it can."""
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
    if package() is None:
        return "LocalCode's engine is not part of this install yet."
    return ""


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
    projector = _value(cmd, "--mmproj")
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

