"""Locate existing GGUF weights without copying or downloading them."""
from __future__ import annotations

import os
from pathlib import Path

from .split_gguf import is_extra_shard, is_first_shard, split_complete, total_bytes

_SKIP = {'.git', 'node_modules', '.venv', 'venv', '__pycache__', 'dist', 'build', 'voice'}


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
        Path(os.environ.get('HF_HUB_CACHE') or os.environ.get('HUGGINGFACE_HUB_CACHE') or
             str(Path(os.environ.get('HF_HOME', home / '.cache/huggingface')) / 'hub')),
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


def _size_matches(path: Path, size_bytes: int) -> bool:
    try:
        return total_bytes(path) == size_bytes
    except OSError:
        return False


def find_model(filename: str, models_dir: Path, size_bytes: int | None = None) -> Path | None:
    """A file named ``filename`` in the models dir or another app's model folder. When its exact
    size is known (``size_bytes``, else the catalog's pin), a same-named file of another size is
    not it: an older upload under the same name, or another app's partial."""
    size_bytes = size_bytes or _catalog_size(filename)
    direct = models_dir / filename
    if direct.is_file() and (not size_bytes or _size_matches(direct, size_bytes)):
        return direct
    if not size_bytes:
        return model_files(models_dir).get(filename)
    return next((path for name, path in _walk(models_dir)
                 if name == filename and _size_matches(path, size_bytes)), None)
