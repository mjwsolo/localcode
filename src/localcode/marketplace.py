"""The LocalCode marketplace: a small catalog of MCP servers that work well with local models.

Entries live in `catalog/capabilities.json`. Installing one writes it into the user's LocalCode
config (`~/.config/localcode-agent/localcode.json`, backed up first) and switches it on: the user
picked it on purpose. Nothing is downloaded here; the server's package is fetched the first time
it starts, after the user has seen its size in the install dialog.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import time
from pathlib import Path

from localcode.importer import _atomic_write_json, user_config_file

CATALOG = Path(__file__).resolve().parent / "catalog" / "capabilities.json"
RUNTIME_BIN = {"node": "npx", "python": "uvx"}


def entries() -> list[dict]:
    return list(json.loads(CATALOG.read_text())["entries"])


def _installed(home: Path | None = None) -> dict:
    f = user_config_file(home)
    try:
        cfg = json.loads(f.read_text()) if f.is_file() else {}
    except ValueError:
        cfg = {}
    mcp = cfg.get("mcp")
    return mcp if isinstance(mcp, dict) else {}


def listing(home: Path | None = None) -> list[dict]:
    """Catalog rows for the UI: what each is, its download size, what it needs, whether it is installed."""
    have = _installed(home)
    rows = []
    for e in entries():
        runtime_ok = shutil.which(RUNTIME_BIN.get(e.get("runtime", ""), "")) is not None
        rows.append({
            "id": e["id"], "name": e["name"], "description": e["description"], "kind": e["kind"],
            "size_mb": round(float(e.get("size_mb", 0)) + float(e.get("extra_download_mb", 0)), 1),
            "runtime": e.get("runtime"), "runtime_ok": runtime_ok, "needs": e.get("needs", []),
            "installed": e["id"] in have, "source": e.get("source", ""),
            "tools": e.get("tools"), "schema_kb": e.get("schema_kb"),
        })
    return rows


def install(entry_id: str, values: dict | None = None, home: Path | None = None) -> dict:
    """Add one catalog entry to the user's config, switched on. Returns {"ok", "name", "backup"} or {"error"}."""
    entry = next((e for e in entries() if e["id"] == entry_id), None)
    if entry is None:
        return {"error": f"unknown entry {entry_id!r}"}
    values = values or {}
    missing = [n for n in entry.get("needs", []) if not str(values.get(n, "")).strip()]
    if missing:
        return {"error": f"{entry['name']} needs: {', '.join(missing)}"}
    if shutil.which(RUNTIME_BIN.get(entry.get("runtime", ""), "")) is None:
        tool = RUNTIME_BIN.get(entry.get("runtime", ""), entry.get("runtime"))
        return {"error": f"{entry['name']} needs {tool}, which is not installed"}
    command = [str(values.get(part[1:-1], part)) if part.startswith("{") and part.endswith("}") else part
               for part in entry["command"]]
    f = user_config_file(home)
    cfg: dict = {}
    backup = None
    if f.is_file():
        try:
            cfg = json.loads(f.read_text())
        except ValueError:
            return {"error": f"{f} is not valid JSON; fix it first"}
        stamp = time.strftime("%Y%m%d-%H%M%S")
        bak = f.with_name(f"{f.name}.bak-{stamp}")
        shutil.copy2(f, bak)
        os.chmod(bak, 0o600)
        backup = str(bak)
    mcp = cfg.get("mcp") if isinstance(cfg.get("mcp"), dict) else {}
    if entry_id in mcp:
        return {"error": f"{entry['name']} is already installed"}
    mcp[entry_id] = {"type": "local", "command": command, "enabled": True}
    cfg = copy.deepcopy(cfg)
    cfg["mcp"] = mcp
    f.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(f, cfg)
    return {"ok": True, "name": entry_id, "backup": backup}
