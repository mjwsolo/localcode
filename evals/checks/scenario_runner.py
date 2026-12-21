#!/usr/bin/env python3
"""Run one snapshot scenario: the real `localcode-ui run` against scripted servers.

Each scenario gets its own throwaway HOME, TMPDIR, workspace and ports. The UI gets the
environment and config the launcher gives a user (`runtime_env`, `write_config`), so
the requests captured are the ones a user's session sends. Every request body lands in
<out>/req-NN.json; run.json records which requests each turn sent.

  scenario_runner.py <name> [--repo R] [--out DIR] [--keep]   prints the rendered snapshot
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scenarios import SCENARIOS, Scenario  # noqa: E402

DEFAULT_REPO = HERE.parents[1]
TURN_TIMEOUT = 120


def noon_zone() -> str:
    """A time zone where it is about noon now. The runtime tells the model when the date changes,
    so a run that crossed midnight got one more message than its snapshot."""
    offset = time.gmtime().tm_hour - 12
    return f"Etc/GMT{offset:+d}" if offset else "Etc/GMT"


def _python(repo: Path) -> Path:
    """The interpreter that can import localcode (same order as run_checks.py)."""
    if os.environ.get("LOCALCODE_PY"):
        return Path(os.environ["LOCALCODE_PY"])
    venv = repo / ".venv/bin/python"
    return venv if venv.exists() else Path(sys.executable)


def _free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _wait(url: str, log: Path) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(url, timeout=0.5); return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"server not up: {url}\n" + log.read_text(errors="replace")[-4000:])


def _count(out: Path) -> int:
    return len([f for f in out.glob("req-*.json") if not f.name.endswith(".meta.json")])


def _write_workspace(ws: Path, files: dict[str, str | bytes]) -> None:
    for rel, data in files.items():
        p = ws / rel; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data) if isinstance(data, bytes) else p.write_text(data)
    # The project predates the session: the plugin's change scan allows 1 s of mtime slack.
    # Each file gets its own time, in name order, so tools that list newest first (glob) give the same
    # order on every machine instead of breaking ties by filesystem order.
    old = time.time() - 3600
    for i, p in enumerate(sorted(ws.rglob("*"))):
        os.utime(p, (old - i, old - i))
    git = ["git", "-c", "user.email=snap@example.invalid", "-c", "user.name=snap"]
    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    subprocess.run(git + ["add", "-A"], cwd=ws, check=True)
    subprocess.run(git + ["commit", "-qm", "init"], cwd=ws, check=True)


def run_scenario(sc: Scenario, repo: Path = DEFAULT_REPO, out: Path | None = None, keep: bool = False) -> dict:
    repo = repo.resolve()
    ui = repo / "src/localcode/bin/localcode-ui"
    if os.environ.get("LOCALCODE_CHECK_INSTALLED") == "1":
        import importlib.util
        spec = importlib.util.find_spec("localcode")
        assert spec and spec.origin, "localcode is not installed in this interpreter"
        ui = Path(spec.origin).parent / "bin" / "localcode-ui"
    py = _python(repo)
    # A short root keeps every path the model sees short and easy to normalise.
    root = Path(tempfile.mkdtemp(prefix="lcsnap-")).resolve()
    home, ws, tmp = root / "home", root / "ws", root / "tmp"
    for d in (home, ws, tmp):
        d.mkdir()
    out = (out or root / "out").resolve(); out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("req-*"):
        f.unlink()
    _write_workspace(ws, sc.workspace)
    script = root / "script.json"
    script.write_text(json.dumps({"responses": [r for t in sc.turns for r in t.responses], "summary": sc.summary})
                      .replace("{WS}", str(ws)).replace("{HOME}", str(home)))

    mport, cport, alias = _free_port(), _free_port(), "canned-model"
    # SHELL is pinned: the shell tool's description names it, so the snapshot must not depend on the machine.
    base_env = {**os.environ, "HOME": str(home), "ZDOTDIR": str(home), "TMPDIR": str(tmp) + "/", "SHELL": "/bin/zsh", "TZ": noon_zone(), "SCENARIO_CTX": str(sc.ctx),
                "CANNED_CTX": str(sc.ctx), "CANNED_VISION": "1" if sc.vision else "0"}
    for k in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME"):
        base_env.pop(k, None)
    log = out / "servers.log"
    with open(log, "wb") as srv_log:
        procs = [
            subprocess.Popen([sys.executable, str(HERE / "scenario_server.py"), str(mport), str(out), str(script)],
                             env=base_env, stdout=srv_log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL),
            subprocess.Popen([sys.executable, str(HERE / "control_server.py"), str(cport), str(mport), alias],
                             env=base_env, stdout=srv_log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL),
        ]
    try:
        _wait(f"http://127.0.0.1:{mport}/health", log); _wait(f"http://127.0.0.1:{cport}/status", log)
        # The launcher's own config and environment, computed under the scenario's HOME.
        cfg = home / "session.json"
        code = (
            "import json, sys\nfrom pathlib import Path\n"
            + (f"sys.path.insert(0, {str(repo / 'src')!r})\n" if os.environ.get("LOCALCODE_CHECK_INSTALLED") != "1" else "")
            + "from localcode.ui.launch import write_config, runtime_env\n"
            + f"write_config(Path({str(cfg)!r}), port={mport}, ctx={sc.ctx}, alias={alias!r})\n"
            + f"print(json.dumps(runtime_env(Path({str(cfg)!r}), {cport})))\n"
        )
        r = subprocess.run([str(py), "-c", code], env=base_env, capture_output=True, text=True, check=True)
        env = json.loads(r.stdout)
        env.update({"PWD": str(ws), "LOCALCODE_TEST_HOME": str(home), "LOCALCODE_AGENT_RUN_DIR": str(home / "run"),
                    # Commands the scripted model runs stay out of the workspace change list.
                    "PYTHONDONTWRITEBYTECODE": "1"})

        turns = []
        for i, turn in enumerate(sc.turns, 1):
            before = _count(out)
            for rel, text in turn.edits.items():
                (ws / rel).write_text(text)
            args = [str(ui), "run", "--format", "json", "-m", f"localcode/{alias}"]
            if i > 1 and not turn.new_session:
                args.append("--continue")
            for f in turn.files:
                args += ["-f", str(ws / f)]
            args.append(turn.prompt)
            t0 = time.time()
            p = subprocess.Popen(args, cwd=ws, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL)
            if turn.interrupt:
                # Interrupt once the scripted stream has stalled mid-answer, as Ctrl+C would.
                deadline = time.monotonic() + TURN_TIMEOUT
                while not list(out.glob("stalled-*")) and time.monotonic() < deadline and p.poll() is None:
                    time.sleep(0.1)
                time.sleep(0.5)
                p.send_signal(signal.SIGINT)
            try:
                so, se = p.communicate(timeout=TURN_TIMEOUT); rc = p.returncode
            except subprocess.TimeoutExpired:
                p.kill(); so, se = p.communicate(); rc = -1; se += "\nTIMEOUT"
            for f in out.glob("stalled-*"):
                f.unlink()
            (out / f"events-turn{i}.jsonl").write_text(so); (out / f"stderr-turn{i}.txt").write_text(se)
            after = _count(out)
            turns.append({"prompt": turn.prompt, "rc": rc, "seconds": round(time.time() - t0, 1),
                          "requests": list(range(before + 1, after + 1)), "new_session": i == 1 or turn.new_session,
                          "interrupt": turn.interrupt, "auto_rejected": "auto-rejecting" in se})
        requests = []
        for f in sorted(out.glob("req-*.json")):
            if f.name.endswith(".meta.json"):
                continue
            meta = json.loads(f.with_name(f.stem + ".meta.json").read_text())
            requests.append({"n": int(f.stem[4:]), "body": json.loads(f.read_text()), **meta})
        changed = subprocess.run(["git", "status", "--short", "--untracked-files=all"], cwd=ws, capture_output=True, text=True).stdout
        result = {"scenario": sc.name, "turns": turns, "requests": requests,
                  "paths": {"workspace": str(ws), "home": str(home), "tmp": str(tmp), "root": str(root)},
                  "ports": [mport, cport],
                  "changed": sorted(l[3:] for l in changed.splitlines() if ".localcode-agent/" not in l)}
        (out / "run.json").write_text(json.dumps({k: v for k, v in result.items() if k != "requests"}, indent=2))
        return result
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try: p.wait(timeout=3)
                except Exception: p.kill()
        if not keep:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    import argparse
    from snapshot import render
    ap = argparse.ArgumentParser(); ap.add_argument("name", choices=sorted(SCENARIOS))
    ap.add_argument("--repo", default=str(DEFAULT_REPO)); ap.add_argument("--out"); ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    res = run_scenario(SCENARIOS[a.name], Path(a.repo), Path(a.out) if a.out else None, a.keep)
    print(render(SCENARIOS[a.name], res))
    print(json.dumps(res["turns"], indent=2), file=sys.stderr)
