"""Locate existing GGUF weights without copying or downloading them."""
from __future__ import annotations

import os
import re
from pathlib import Path

from .split_gguf import is_extra_shard, is_first_shard, split_complete, total_bytes

_SKIP = {'.git', 'node_modules', '.venv', 'venv', '__pycache__', 'dist', 'build', 'voice'}


def hf_hub_cache() -> Path:
    """The standard Hugging Face cache (huggingface_hub, llama.cpp -hf, other Mac apps), where
    a model another app downloaded is reused instead of downloaded again."""
    home = Path.home()
    return Path(os.environ.get('HF_HUB_CACHE') or os.environ.get('HUGGINGFACE_HUB_CACHE') or
                str(Path(os.environ.get('HF_HOME') or (home / '.cache/huggingface')) / 'hub')).expanduser()


_SHA256 = re.compile(r'[0-9a-f]{64}')


def hf_blob_sha(path: Path) -> str | None:
    """The sha256 of a file in the Hugging Face cache, read from its blob's name, or None.

    The cache keeps each file once, as ``blobs/<sha256>`` (Git LFS files, which every GGUF
    is), and a snapshot links ``snapshots/<commit>/<name>`` to it, so a pinned hash is checked
    without reading the file."""
    try:
        target = Path(path).resolve()
    except OSError:
        return None
    return target.name if target.parent.name == 'blobs' and _SHA256.fullmatch(target.name) else None


def search_roots(models_dir: Path) -> list[Path]:
    home = Path.home()
    roots = [models_dir]
    try:
        from .config import load_config
        configured = (load_config().runtime.model or '').strip()
        if configured and Path(configured).expanduser().is_file():
            roots.append(Path(configured).expanduser().parent)
    except (OSError, ValueError):
        pass
    roots.extend([
        home / '.local/share/localcode/models', home / 'models',
        hf_hub_cache(),
        home / '.lmstudio/models', home / '.cache/lm-studio/models',
    ])
    return list(dict.fromkeys(path.expanduser().absolute() for path in roots))


def _walk(models_dir: Path):
    """Every usable model file under the search roots as (name, path), configured directory first.

    Search only model directories, never the whole user home. Bound traversal
    and do not follow directory symlinks; file symlinks are ordinary weights.
    """
    for root in search_roots(models_dir):
        if not root.is_dir():
            continue
        directories = 0   # per root, so one big root cannot starve the later ones
        for directory, children, files in os.walk(root, followlinks=False):
            directories += 1
            if directories > 5000:
                break
            depth = len(Path(directory).relative_to(root).parts)
            children[:] = sorted(name for name in children if name not in _SKIP) if depth < 6 else []
            for name in sorted(files):
                if not name.lower().endswith('.gguf') or name.lower().startswith(('mmproj', 'mtp-', 'mtp_', 'dflash', 'ngram-')):
                    continue
                # Later shards are not models; a split is listed by its first shard
                # and only when every shard sits beside it.
                if is_extra_shard(name):
                    continue
                path = Path(directory) / name
                if path.is_file() and (not is_first_shard(name) or split_complete(path)):
                    yield name, path


def model_files(models_dir: Path) -> dict[str, Path]:
    """Configured directory wins duplicates; nested snapshots and symlinks work."""
    found: dict[str, Path] = {}
    for name, path in _walk(models_dir):
        found.setdefault(name, path)
    return found


def _catalog_size(filename: str) -> int | None:
    """Exact bytes of a curated catalog file (every shard for a split), when pinned."""
    try:
        from .models_catalog import CHOICES
    except Exception:  # noqa: BLE001
        return None
    return next((c.size_bytes for c in CHOICES if c.filename == filename and c.size_bytes), None)


def _catalog_sha(filename: str) -> str | None:
    try:
        from .models_catalog import CHOICES
    except Exception:  # noqa: BLE001
        return None
    return next((str(c.sha256).lower() for c in CHOICES if c.filename == filename and getattr(c, "sha256", None)), None)


def _is_previous(path: Path) -> bool:
    """An older upload of a catalog split under the same name (PREVIOUS_FIRST_PARTS), complete."""
    from .models_catalog import PREVIOUS_FIRST_PARTS, QWEN4_SECOND_PART_BYTES
    first_bytes, shas = PREVIOUS_FIRST_PARTS.get(path.name, (0, ()))
    try:
        if not first_bytes or path.stat().st_size != first_bytes:
            return False
    except OSError:
        return False
    return _size_matches(path, first_bytes + QWEN4_SECOND_PART_BYTES) and hf_blob_sha(path) in (None, *shas)


def _hash_matches(path: Path, sha: str | None) -> bool:
    """False only for a Hugging Face cache file whose blob is another hash (an older upload of
    the same name and size). Any other file is checked by its size here, and its hash once
    before the first load (bootstrap)."""
    blob = hf_blob_sha(path) if sha else None
    return blob is None or blob == sha


def _size_matches(path: Path, size_bytes: int) -> bool:
    try:
        return total_bytes(path) == size_bytes
    except OSError:
        return False


def find_model(filename: str, models_dir: Path, size_bytes: int | None = None) -> Path | None:
    """A file named ``filename`` in the models dir or another app's model folder. When its exact
    size is known (``size_bytes``, else the catalog's pin), a same-named file of another size is
    not it: an older upload under the same name, or another app's partial. The older uploads LocalCode
    itself installed still count (``_is_previous``), after the current one."""
    size_bytes = size_bytes or _catalog_size(filename)
    sha = _catalog_sha(filename)
    direct = models_dir / filename
    if direct.is_file() and (not size_bytes or _size_matches(direct, size_bytes)) and _hash_matches(direct, sha):
        return direct
    if not size_bytes:
        return model_files(models_dir).get(filename)
    if direct.is_file() and _is_previous(direct):
        return direct
    named = [path for name, path in _walk(models_dir) if name == filename]
    return next((path for path in named if _size_matches(path, size_bytes) and _hash_matches(path, sha)),
                next((path for path in named if _is_previous(path)), None))
