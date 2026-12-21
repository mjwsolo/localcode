"""Update LocalCode in place, asked for by the person (the `localcode` tool's update action).

LocalCode is installed as a uv tool (`uv tool install localcode`); the update is `uv tool upgrade
localcode`, the same command the README gives. The running app keeps its loaded code until it is
restarted, so the answer says to restart. Any other kind of install gets the command to run instead.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

TIMEOUT_S = 600


def _uv_tool() -> bool:
    parts = Path(sys.prefix).resolve().parts
    return "uv" in parts and "tools" in parts


def _uv() -> str | None:
    return shutil.which("uv") or next((str(p) for p in (Path.home() / ".local/bin/uv", Path("/opt/homebrew/bin/uv"))
                                       if p.is_file()), None)


def _version() -> str:
    try:
        r = subprocess.run([sys.executable, "-m", "localcode", "--version"], capture_output=True, text=True, timeout=60)
        return r.stdout.strip().split()[-1] if r.returncode == 0 and r.stdout.strip() else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def upgrade() -> dict:
    from localcode import __version__ as before
    uv = _uv()
    if not _uv_tool() or uv is None:
        return {"error": "This LocalCode was not installed with uv. Update it the way it was installed "
                         "(the README's command is uv tool upgrade localcode)."}
    try:
        r = subprocess.run([uv, "tool", "upgrade", "localcode"], capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {"error": "The update took too long. Try again later."}
    except OSError as exc:
        return {"error": f"The update could not start: {exc}"}
    if r.returncode != 0:
        detail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["unknown error"]
        return {"error": f"The update failed: {detail[0][:300]}"}
    after = _version() or before
    if after == before:
        return {"ok": True, "version": after, "message": f"LocalCode {after} is already the newest version."}
    return {"ok": True, "version": after,
            "message": f"Updated LocalCode {before} to {after}. Restart LocalCode to use it (/exit, then localcode)."}
