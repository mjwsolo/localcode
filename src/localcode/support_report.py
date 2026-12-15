"""A support report the user can read and then send to the LocalCode team.

One plain-text file: the `localcode doctor` report, LocalCode's own settings switches, the MCP servers and skills by
name, and the most recent lines of the model server and LocalCode logs. Never chats, prompts, files or code; keys and
tokens are removed, and so are the home folder (replaced with ~), this Mac's name, IP addresses and email addresses.
Nothing is sent anywhere: the user attaches the file to an issue or an email themselves.
"""

from __future__ import annotations

import json
import os
import platform
import re
import socket
import subprocess
import time
from pathlib import Path

LOG_LINES = 400

# The report's own rules, on top of redaction.scrub (vendor tokens, JWTs, PEM private keys) and
# redaction.scrub_network (IPv6, *.ts.net). Every rule stays on one line ([ \t], never \s): a value is
# never taken from the next line.
_SECRET_PATTERNS = [
    (re.compile(r"(--api-key[= ])\S+"), r"\1[removed]"),
    # Before the bearer rule's output is seen as a scheme: "Authorization: Basic abc" and
    # "Authorization: Bearer abc" lose the scheme and the credential.
    (re.compile(r"(?i)(authorization[\"']?[ \t]*[:=][ \t]*[\"']?)(?:[A-Za-z][A-Za-z0-9-]*[ \t]+)?[^\s\"',}]+"),
     r"\1[removed]"),
    (re.compile(r"(?i)(bearer[ \t]+)[A-Za-z0-9._~+/=-]+"), r"\1[removed]"),
    (re.compile(r"(?i)((?:x-localcode-token|api[_-]?key|token|secret|password)[\"']?[ \t]*[:=][ \t]*[\"']?)[^\s\"',}]+"),
     r"\1[removed]"),
    (re.compile(r"\b(?:sk|pk|ghp|gho|ghs|ghu|ghr|hf|npm|xox[abp])[-_][A-Za-z0-9_-]{12,}\b"), "[removed]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[email]"),
    # Any IPv4 address except loopback, which says nothing about the user.
    (re.compile(r"\b(?!127\.)(?:\d{1,3}\.){3}\d{1,3}\b"), "[ip]"),
]


def _names() -> list[str]:
    """This Mac's names, removed wherever they appear (hostnames, Bonjour and computer names)."""
    found = {socket.gethostname(), socket.gethostname().split(".")[0]}
    for key in ("ComputerName", "LocalHostName", "HostName"):
        try:
            found.add(subprocess.check_output(["/usr/sbin/scutil", "--get", key], text=True,
                                              stderr=subprocess.DEVNULL, timeout=3).strip())
        except (OSError, subprocess.SubprocessError):
            pass
    return sorted((n for n in found if n and len(n) >= 3), key=len, reverse=True)


def redact(text: str, *, home: str | None = None, names: list[str] | None = None) -> str:
    home = home if home is not None else str(Path.home())
    if home and home != "/":
        text = text.replace(home, "~")
    # Other accounts' home folders say who else uses the Mac.
    text = re.sub(r"/Users/[^/\s\"']+", "/Users/[user]", text)
    for name in names if names is not None else _names():
        text = re.sub(re.escape(name), "[mac]", text, flags=re.IGNORECASE)
    from localcode.redaction import scrub, scrub_network
    text = scrub(text)
    text = scrub_network(text)
    for pattern, repl in _SECRET_PATTERNS:
        text = pattern.sub(repl, text)
    return text


def _tail(path: Path, lines: int = LOG_LINES) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 400_000))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return "(not found)"
    return "\n".join(data.splitlines()[-lines:])


def _settings() -> dict:
    """LocalCode's switches (cli.json) and the MCP servers and skills by name only: never commands, URLs or env."""
    out: dict = {}
    # The same folder the importer and the UI use (XDG_CONFIG_HOME, else ~/.config).
    config_dir = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "localcode-agent"
    try:
        cli = json.loads((config_dir / "cli.json").read_text())
        out["switches"] = {k: cli[k] for k in ("experimental", "session", "theme") if k in cli}
    except (OSError, ValueError):
        out["switches"] = None
    for name in ("localcode.json", "localcode.jsonc"):
        try:
            text = (config_dir / name).read_text()
            text = re.sub(r"//[^\n]*", "", text)
            cfg = json.loads(text)
            servers = (cfg.get("mcp") or {}).get("servers") or cfg.get("mcp") or {}
            out["mcp_servers"] = {k: {"type": (v or {}).get("type"), "enabled": (v or {}).get("enabled", True)}
                                  for k, v in servers.items() if isinstance(v, dict)}
            break
        except (OSError, ValueError, AttributeError):
            continue
    skills = config_dir / "skills"
    out["user_skills"] = sorted(p.name for p in skills.iterdir() if p.is_dir()) if skills.is_dir() else []
    return out


def build(directory: Path | None = None) -> Path:
    """Write the report and return its path (the Desktop unless a folder is given)."""
    from localcode import diagnostics
    from localcode.ui import run_dir

    directory = directory or (Path.home() / "Desktop")
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M")
    path = directory / f"localcode-support-{stamp}.txt"
    try:
        doctor = diagnostics.report()
    except Exception as exc:  # noqa: BLE001 - the report must still be written
        doctor = {"error": str(exc)}
    try:
        settings = _settings()
    except Exception as exc:  # noqa: BLE001
        settings = {"error": str(exc)}
    run = run_dir()
    body = "\n".join([
        "LocalCode support report",
        f"Created {time.strftime('%Y-%m-%d %H:%M')} on macOS {platform.mac_ver()[0]}",
        "",
        "This file has no chats, prompts, files or code. Keys and tokens, your home folder, this Mac's name,",
        "IP addresses and email addresses are removed. Read it before sending it. Attach it to an issue at",
        "https://github.com/mjwsolo/localcode/issues or send it to whoever asked for it.",
        "",
        "== localcode doctor",
        json.dumps(doctor, indent=2, default=str),
        "",
        "== settings",
        json.dumps(settings, indent=2, default=str),
        "",
        f"== LocalCode log (last {LOG_LINES} lines)",
        _tail(run / "supervisor.log"),
        "",
        f"== model server log (last {LOG_LINES} lines)",
        _tail(run / "server.log"),
        "",
    ])
    path.write_text(redact(body))
    os.chmod(path, 0o600)
    return path


def main() -> int:
    path = build()
    print(f"Support report saved to {redact(str(path))}. Read it, then attach it to an issue or send it.")
    return 0
