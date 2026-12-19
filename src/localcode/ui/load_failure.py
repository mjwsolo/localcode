"""Why a model did not load, in words the owner can act on.

When llama-server exits or stalls during a load, the supervisor used to say
"llama-server failed to load the model (see server.log ...)". That is all the
picker (and the phone) could show. This reads the server log written during the
failed launch and the Mac's memory, and says what happened and what to do:
not enough memory (naming the biggest other program), an architecture the
bundled server does not know, a damaged file, a port in use, a GPU (Metal) error, or a load that
stopped making progress. Never includes paths, prompts or keys.
"""
from __future__ import annotations

import re
import subprocess

# Lines llama.cpp / Metal print when memory runs out (weights, KV cache or compute buffers).
_MEMORY = re.compile(
    r"out of memory|failed to allocate|unable to allocate|insufficient memory|cannot allocate memory"
    r"|kIOGPUCommandBufferCallbackErrorOutOfMemory|failed to create context|failed to initialize the context"
    r"|error: failed to (?:create|allocate) .*buffer|ggml_metal.*(?:error|failed).*(?:buffer|alloc)",
    re.I,
)
_ARCH = re.compile(r"unknown model architecture: '?([A-Za-z0-9_.-]+)'?", re.I)
_FILE = re.compile(
    r"failed to read magic|invalid magic|not within the file bounds|tensor .* data is not within|"
    r"failed to read tensor|corrupted|unexpected end of file|gguf_init_from_file.*failed",
    re.I,
)
# The GPU itself could not be used: no Metal device, or its kernels failed to compile or load
# (seen on older macOS versions). Checked after memory, whose Metal lines name buffers.
_METAL = re.compile(
    r"MTLLibraryErrorDomain|MTLCompilerService|ggml_metal\w*: error|ggml_metal\w*init.*failed"
    r"|failed to (?:compile|load|create) (?:the )?(?:metal|Metal) library|no Metal devices?|metal: (?:error|failed)"
    r"|failed to initialize (?:the )?Metal backend|error: failed to initialize .*Metal",
    re.I,
)
# Weights in a compressed format the bundled engine does not know. llama.cpp goes on to say "failed to read
# tensor info", which read as a damaged file and told people to delete a good one.
_FORMAT = re.compile(r"has invalid ggml type \d+", re.I)
_PORT = re.compile(r"couldn't bind|address already in use|bind\(\) failed", re.I)


def classify(log_text: str) -> tuple[str, str]:
    """(kind, extra) for the log of one failed launch: memory, architecture, format, file, port, metal or unknown."""
    text = log_text or ""
    if _PORT.search(text):
        return "port", ""
    arch = _ARCH.search(text)
    if arch:
        return "architecture", arch[1]
    if _FORMAT.search(text):
        return "format", ""
    if _FILE.search(text):
        return "file", ""
    if _MEMORY.search(text):
        return "memory", ""
    if _METAL.search(text):
        return "metal", ""
    return "unknown", ""


def _gb(value: float) -> str:
    return f"{value:.0f} GB" if value >= 10 else f"{value:.1f} GB"


def describe(kind: str, name: str, *, extra: str = "", need_gb: float | None = None,
             free_gb: float | None = None, hog: tuple[str, float] | None = None, stalled: bool = False) -> str:
    """One or two plain sentences: what happened, then what to do."""
    name = name or "The model"
    if kind == "memory":
        parts = [f"Not enough memory on this Mac to load {name}"]
        if need_gb and free_gb is not None:
            parts[0] += f" (it needs about {_gb(need_gb)}, about {_gb(free_gb)} is free)"
        parts[0] += "."
        if hog:
            parts.append(f"{hog[0]} is using {_gb(hog[1])}.")
        parts.append("Close other apps or pick a smaller version, then try again.")
        return " ".join(parts)
    if kind == "architecture":
        what = f" ({extra})" if extra else ""
        return (f"{name} uses a model type{what} this version of LocalCode cannot run. "
                "Pick another model, or update LocalCode.")
    if kind == "format":
        return (f"{name} is compressed in a format this version of LocalCode cannot read. "
                "Keep the file, and pick another model or update LocalCode.")
    if kind == "file":
        return (f"{name}'s file looks damaged or incomplete. "
                "Delete it and download it again from Models, or pick another version.")
    if kind == "metal":
        return (f"{name} could not start on this Mac's graphics chip (a Metal error). "
                "Update macOS, restart the Mac, then try again.")
    if kind == "port":
        return ("The model server could not start because its port is in use by another program. "
                "Quit the other program or restart LocalCode, then try again.")
    if stalled:
        return (f"{name} stopped making progress while loading and was stopped. "
                "Your Mac may be low on memory or busy: close other apps or pick a smaller version, then try again.")
    return f"{name} could not load. Try again, or pick another model or a smaller version."


def free_memory_gb() -> float | None:
    """Memory macOS could hand to a new program now: free, inactive and purgeable pages."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True, stderr=subprocess.DEVNULL, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_vm_stat(out)


def parse_vm_stat(out: str) -> float | None:
    size = re.search(r"page size of (\d+) bytes", out)
    if not size:
        return None
    pages = 0
    for label in ("Pages free", "Pages inactive", "Pages purgeable", "Pages speculative"):
        m = re.search(rf"^{label}:\s+(\d+)", out, re.M)
        if m:
            pages += int(m[1])
    return pages * int(size[1]) / 1e9


def biggest_program(min_gb: float = 1.0) -> tuple[str, float] | None:
    """The program using the most memory, by name, when it uses at least min_gb."""
    try:
        out = subprocess.check_output(["ps", "-axo", "rss=,comm="], text=True, stderr=subprocess.DEVNULL, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_ps(out, min_gb)


def parse_ps(out: str, min_gb: float = 1.0) -> tuple[str, float] | None:
    best: tuple[str, float] | None = None
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        gb = int(parts[0]) * 1024 / 1e9
        # A name only: never the path, which can hold the user's name.
        name = parts[1].rstrip("/").rsplit("/", 1)[-1].strip()
        if name and (best is None or gb > best[1]):
            best = (name, gb)
    return best if best and best[1] >= min_gb else None


def explain(log_text: str, name: str, need_gb: float | None = None, *, stalled: bool = False) -> str:
    kind, extra = classify(log_text)
    if kind == "memory":
        free, hog = free_memory_gb(), biggest_program()
        return describe(kind, name, need_gb=need_gb, free_gb=free, hog=hog, stalled=stalled)
    return describe(kind, name, extra=extra, stalled=stalled)
