"""Detached, read-only log monitoring. The worker receives an open file, never a command."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import sys
import time

from .paths import global_state_dir


def _save(job, state):
    tmp = job / "status.tmp"
    tmp.write_text(state)
    tmp.replace(job / "status")


def _watch(job, fd, needle, timeout):
    deadline = time.monotonic() + timeout
    tail = b""
    while time.monotonic() < deadline:
        if (job / "stop").exists():
            return "stopped"
        if os.fstat(fd).st_size < os.lseek(fd, 0, os.SEEK_CUR):
            return "truncated"
        data = os.read(fd, 65536)
        if not data:
            time.sleep(0.5)
            continue
        data = tail + data
        if needle in data:
            return "matched"
        tail = data[-len(needle):]
    return "expired"


def worker():
    job = Path(sys.argv[1])
    try:
        cfg = json.load(sys.stdin)
        state = _watch(job, cfg["fd"], cfg["needle"].encode(), cfg["timeout"])
    except Exception:
        cfg, state = {}, "failed"
    _save(job, state)
    if state == "matched" and cfg.get("notify", True) and sys.platform == "darwin":
        # Say what was found and where; the text is an argument, never part of the script.
        script = 'on run argv\ndisplay notification (item 1 of argv) with title "LocalCode" subtitle (item 2 of argv)\nend run'
        found = cfg["needle"] if len(cfg["needle"]) <= 60 else cfg["needle"][:57] + "..."
        subprocess.run(["/usr/bin/osascript", "-e", script, f"Found \u201c{found}\u201d", cfg.get("name", "log")],
                       timeout=10, check=False)


def main(argv):
    parser = argparse.ArgumentParser(prog="localcode monitor")
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("start")
    start.add_argument("file", type=Path)
    start.add_argument("--until", required=True)
    start.add_argument("--timeout", type=int, default=3600)
    start.add_argument("--quiet", action="store_true", help="record the match without a macOS notification")
    sub.add_parser("list")
    sub.add_parser("stop").add_argument("id")
    args = parser.parse_args(argv)
    root = global_state_dir() / "monitors"
    root.mkdir(mode=0o700, exist_ok=True)
    if args.action == "list":
        for p in sorted(root.glob("*/status")):
            print(p.parent.name, p.read_text())
        return
    if args.action == "stop":
        if not re.fullmatch("[a-f0-9]{12}", args.id) or not (root / args.id / "status").is_file():
            parser.error("Unknown monitor")
        (root / args.id / "stop").touch()
        return
    if not 1 <= args.timeout <= 604800 or not 1 <= len(args.until.encode()) <= 4096:
        parser.error("Use 1–604800 seconds and a match of 1–4096 bytes")
    try:
        fd = os.open(args.file, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError as exc:
        parser.error(str(exc))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            parser.error("Choose a regular log file")
        os.lseek(fd, 0, os.SEEK_END)
        job = root / secrets.token_hex(6)
        job.mkdir(mode=0o700)
        _save(job, "watching")
        code = "import sys;sys.path.insert(0,sys.argv.pop(1));from localcode.monitor import worker;worker()"
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", code, str(Path(__file__).resolve().parents[1]), str(job)],
                pass_fds=(fd,), cwd="/", stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True, env={"HOME": str(Path.home())})
            with proc.stdin as stream:
                stream.write(json.dumps(dict(fd=fd, needle=args.until, timeout=args.timeout, notify=not args.quiet, name=args.file.name)).encode())
        except OSError:
            _save(job, "failed")
            raise
        print(job.name)
    finally:
        os.close(fd)
