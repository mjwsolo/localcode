"""The models on this Mac by the names LocalCode shows, for asking it to switch to one."""
from __future__ import annotations

from pathlib import Path


def installed(files: list[Path]) -> list[dict]:
    """One row per loadable model file: the alias to name it by, and its picker group."""
    from localcode.models_catalog import group_for_filename
    from localcode.split_gguf import display_alias
    rows: dict[str, dict] = {}
    for file in files:
        if not file.is_file() or file.name.lower().startswith(("mmproj", "mtp-")):
            continue
        group = group_for_filename(file.name)
        if group is None:
            from localcode import local_models
            try:
                found = local_models.describe(file)
            except Exception:  # noqa: BLE001 - one odd file must not hide the others
                continue
            if found is None or found.unsupported:
                continue
            key, title = found.key, found.display_name
        else:
            key, title = group.key, group.display_name
        alias = display_alias(file.name)
        rows.setdefault(alias, {"alias": alias, "title": title, "group": key, "filename": file.name})
    return sorted(rows.values(), key=lambda r: r["alias"].lower())
