"""Model files on this Mac that LocalCode did not download itself.

The picker lists a file when the catalog or the community registry
(hf_community, written at download time) knows where it came from. A GGUF the
user copied into the models folder, one an older LocalCode downloaded before the
registry existed, or one another app keeps (LM Studio, the Hugging Face cache)
is known to neither. Such a file is described from its own header instead:
name, architecture, context length, whether its chat template does tool calls,
and whether the bundled model server can run it on the GPU. Nothing here uses
the network.

A file listed this way has the key ``file:<filename>`` and a single row, the
file itself, which loads like any downloaded model.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path

KEY_PREFIX = "file:"
MAKER = "On this Mac"
NOTE = "A model file found on this Mac. Not verified by LocalCode."
# Sidecars and drafters, never models of their own (hf_quants._SIDECAR_PREFIXES).
SIDECAR_PREFIXES = ("mmproj", "mtp-", "mtp_", "dflash", "dspark", "eagle3-", "ngram-")
# Header bytes read for a projector check: its metadata sits in the first few KB.
_PROJECTOR_HEADER = 4 << 20


@dataclass(frozen=True)
class LocalModel:
    filename: str               # the name in the models folder (the first shard of a split)
    path: Path                  # where it was found
    display_name: str
    maker: str
    architecture: str
    context_length: int | None
    tools: bool                 # its chat template renders tool calls
    label: str                  # quant type, from the name or the header
    size_bytes: int             # every shard together
    unsupported: str            # why it cannot run here ("" when it can)
    license: str = ""

    @property
    def key(self) -> str:
        return KEY_PREFIX + self.filename


def is_key(key: str) -> bool:
    return (key or "").startswith(KEY_PREFIX)


def filename_of(key: str) -> str:
    return key[len(KEY_PREFIX):] if is_key(key) else ""


def is_candidate(name: str) -> bool:
    """A weights file worth reading: a .gguf that is not a sidecar, drafter, partial or later shard."""
    from .split_gguf import is_extra_shard
    low = name.lower()
    if not low.endswith(".gguf") or low.startswith(SIDECAR_PREFIXES) or "mmproj" in low:
        return False
    if is_extra_shard(name):
        return False
    try:
        from .models_catalog import MODEL_GROUPS
        if any(g.drafter is not None and g.drafter.filename == name for g in MODEL_GROUPS):
            return False
    except Exception:  # noqa: BLE001
        pass
    return True


# ---------------------------------------------------------------- header

def _file_fetch(path: Path):
    f = open(path, "rb")  # noqa: SIM115 - closed by the caller

    def fetch(start: int, end: int) -> bytes:
        f.seek(start)
        return f.read(max(0, end - start))
    return f, fetch


def _read(path: Path, first: int = 1 << 20):
    from .gguf_header import read_header
    size = path.stat().st_size
    f, fetch = _file_fetch(path)
    try:
        return read_header(fetch, size, first=min(first, size))
    finally:
        f.close()


def read_local_header(first: Path):
    """The header of a local model (every shard's tensors for a split; metadata from the first)."""
    from dataclasses import replace

    from .split_gguf import shard_paths
    head = _read(first)
    tensors = list(head.tensors)
    for part in shard_paths(first)[1:]:
        tensors.extend(_read(part).tensors)
    return replace(head, tensors=tensors)


# ---------------------------------------------------------------- naming

_BAD_NAMES = {"model", "models", "unknown", "untitled", "default", "test", "gguf", "hf_model", "merged", "output"}


def _sensible(name, arch: str) -> str:
    """``name`` cleaned when it reads like a model name, else ''."""
    n = " ".join(str(name or "").split())
    if not (2 <= len(n) <= 64) or not n.isprintable() or not re.search(r"[A-Za-z]", n):
        return ""
    if "/" in n or "\\" in n or n.lower().endswith(".gguf") or n.lower() in _BAD_NAMES | {arch.lower()}:
        return ""
    return n


def clean_stem(filename: str) -> str:
    """``Loyal_6gb-Q4_K_M-00001-of-00002.gguf`` -> ``Loyal 6gb``."""
    from .hf_quants import _parse_label
    from .split_gguf import display_alias
    stem = display_alias(filename)
    label = _parse_label(filename)
    if label and stem.lower().endswith(label.lower()):
        stem = stem[: -len(label)]
    stem = re.sub(r"[-_.]GGUF$", "", stem.rstrip("-_. "), flags=re.I)
    return " ".join(stem.replace("_", " ").split()) or display_alias(filename)


# ---------------------------------------------------------------- describe

_lock = threading.Lock()
_cache: dict[tuple[str, int, int], LocalModel | None] = {}
_by_key: dict[str, LocalModel] = {}


def describe(path: Path) -> LocalModel | None:
    """A local model file described from its header, or None when it is not a model
    (unreadable, not GGUF, a projector or adapter). Cached per file version."""
    path = Path(path)
    if not is_candidate(path.name):
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    stamp = (str(path), st.st_size, st.st_mtime_ns)
    with _lock:
        if stamp in _cache:
            found = _cache[stamp]
            if found is not None:
                _by_key[found.key] = found
            return found
    found = _describe(path)
    with _lock:
        _cache[stamp] = found
        if found is not None:
            _by_key[found.key] = found
    return found


def _describe(path: Path) -> LocalModel | None:
    from .gguf_header import GGUFError
    from .hf_community import judge_header, template_tools
    from .hf_quants import _parse_label, header_label
    from .split_gguf import total_bytes
    try:
        h = read_local_header(path)
    except (OSError, GGUFError, ValueError, OverflowError):
        return None
    arch = h.arch
    if not arch or h.metadata.get("general.type", "model") != "model" or arch == "clip":
        return None
    try:
        check = judge_header(h)
        unsupported = check["reason"] if not check["ok"] or check["cpu_types"] else ""
    except Exception:  # noqa: BLE001 - a missing support table must not hide the file
        unsupported = ""
    ctx = h.get("context_length")
    org = _sensible(h.metadata.get("general.organization"), "")
    return LocalModel(
        filename=path.name, path=path,
        display_name=_sensible(h.metadata.get("general.name"), arch) or clean_stem(path.name),
        maker=org or MAKER, architecture=arch,
        context_length=int(ctx) if isinstance(ctx, int) and ctx > 0 else None,
        tools=template_tools(h.chat_template),
        label=_parse_label(path.name) or header_label(h) or "GGUF",
        size_bytes=total_bytes(path), unsupported=unsupported,
        license=_sensible(h.metadata.get("general.license"), "")[:40],
    )


def known(key: str) -> LocalModel | None:
    """The model last described under ``key`` (no disk access)."""
    with _lock:
        return _by_key.get(key)


# ---------------------------------------------------------------- vision projector

def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


_QUANT_TOKENS = re.compile(r"(?i)(?:^|[-_.])(f16|bf16|f32|q8_0|q6_k|q5_k_m|q4_k_m|q4_0|fp16|model|vision|projector)(?=$|[-_.])")


def _projector_core(name: str) -> str:
    stem = name[: -len(".gguf")] if name.lower().endswith(".gguf") else name
    stem = re.sub(r"(?i)mmproj", "", stem)
    return _norm(_QUANT_TOKENS.sub("", stem))


def _rank(name: str) -> int:
    low = name.lower()
    return 0 if "f16" in low and "bf16" not in low else 1 if "bf16" in low else 2 if "q8" in low else 3


def _projector_fits(projector: Path, model: Path) -> bool:
    """A projector's output width matches the model's embedding width (when both are known)."""
    try:
        p = _read(projector, first=_PROJECTOR_HEADER)
        if p.metadata.get("general.type", "mmproj") not in ("mmproj", "clip") and p.arch != "clip":
            return False
        width = p.metadata.get("clip.vision.projection_dim")
        m = _read(model)
        embd = m.get("embedding_length")
    except Exception:  # noqa: BLE001 - unreadable: judged by name alone
        return True
    return not (isinstance(width, int) and isinstance(embd, int) and width != embd)


_proj_cache: dict[tuple, Path | None] = {}


def projector_for(gguf: Path) -> Path | None:
    """The vision projector that obviously belongs to a model found on this Mac: one beside it
    whose name carries the model's name, or the only projector in a folder holding only this model.
    Projectors LocalCode downloaded for a community repo (mmproj-community-*) are not considered."""
    gguf = Path(gguf)
    dirs: list[Path] = [gguf.parent]
    try:
        dirs.append(gguf.resolve().parent)
    except OSError:
        pass
    origin = known(KEY_PREFIX + gguf.name)
    if origin is not None:
        dirs.append(origin.path.parent)
    dirs = list(dict.fromkeys(dirs))
    stamp = []
    for d in dirs:
        try:
            stamp.append((str(d), d.stat().st_mtime_ns))
        except OSError:
            pass
    cache_key = (str(gguf), tuple(stamp))
    with _lock:
        if cache_key in _proj_cache:
            return _proj_cache[cache_key]
    found = _find_projector(gguf, dirs)
    with _lock:
        if len(_proj_cache) > 512:
            _proj_cache.clear()
        _proj_cache[cache_key] = found
    return found


def _find_projector(gguf: Path, dirs: list[Path]) -> Path | None:
    from .split_gguf import is_first_shard, parse_shard
    base = _norm(clean_stem(gguf.name))
    model = gguf
    for d in dirs:
        try:
            names = sorted(p.name for p in d.iterdir() if p.name.lower().endswith(".gguf"))
        except OSError:
            continue
        projectors = [n for n in names if "mmproj" in n.lower() and not n.lower().startswith("mmproj-community-")
                      and (d / n).is_file()]
        if not projectors:
            continue
        # Equal embedding widths alone do not make two variants compatible.
        named = [n for n in projectors if base and _projector_core(n) == base]
        if not named:
            weights = [n for n in names if is_candidate(n) and (not parse_shard(n) or is_first_shard(n))]
            named = projectors if len(projectors) == 1 and len(weights) == 1 and not _projector_core(projectors[0]) else []
        for n in sorted(named, key=lambda n: (_rank(n), n)):
            if _projector_fits(d / n, model if model.is_file() else d / gguf.name):
                return d / n
    return None


# ---------------------------------------------------------------- picker objects

def group(m: LocalModel):
    """A community ModelGroup for a local file. ``hf_repo`` is empty: nothing is ever downloaded for it."""
    from .models_catalog import ModelGroup
    projector = projector_for(m.path)
    size = 0.0
    if projector is not None:
        try:
            size = round(projector.stat().st_size / 1e9, 3)
        except OSError:
            projector = None
    return ModelGroup(
        key=m.key, display_name=m.display_name, maker=m.maker, hf_repo="",
        family="local", architecture=m.architecture, license=m.license, notes=NOTE,
        mmproj_filename=projector.name if projector is not None else None,
        mmproj_size_gb=size if projector is not None else 0.0,
        community=True, section="community",
    )


def quant(m: LocalModel):
    """The one picker row of a local file."""
    from .hf_quants import Quant
    return Quant(m.filename, round(m.size_bytes / 1e9, 3), m.label, False, unsupported=m.unsupported)
