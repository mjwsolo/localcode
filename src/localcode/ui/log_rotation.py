"""Keep the run folder's logs from growing without bound.

server.log and supervisor.log are appended to for as long as LocalCode is used.
When one passes LIMIT it is moved to <name>.1 (replacing the previous one) and a
fresh file starts, so at most two of each are kept.
"""
from __future__ import annotations

import os
from pathlib import Path

LIMIT = 50 * 1024 * 1024


def rotate(path: Path, limit: int = LIMIT) -> bool:
    """Move ``path`` to ``<name>.1`` when it is over ``limit`` bytes. True when it moved."""
    path = Path(path)
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size <= limit:
            return False
        os.replace(path, path.with_name(path.name + ".1"))
        return True
    except OSError:
        return False
