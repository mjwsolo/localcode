#!/usr/bin/env python3
"""The Local AI Intelligence Index, run on this Mac with LocalCode as the agent. See README.md.

  index.py fetch   [--set release|standard] [--only terminal-bench|deepswe]
  index.py check   --model GGUF [--set ...] [--only ...] [--like RESULT]
  index.py run     --model GGUF --ui-linux FILE --out DIR [--set ...] [--only ...] [--tasks a,b] [--like RESULT] [--checkout DIR]
  index.py score   DIR [--write result.json]
  index.py compare BASELINE CANDIDATE      exit 0 no regression found, 1 regression, 2 not comparable

Harbor runs, isolates and grades every task; this picks the tasks, starts LocalCode's own model server, and turns
Harbor's results into the index's score. `run` continues an interrupted DIR: graded tasks are not run again.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import tomllib
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEX = tomllib.loads((HERE / "index.toml").read_text())
BENCHES = ("terminal-bench", "deepswe")
DATA = Path(os.environ.get("LOCALCODE_EVALS_DATA") or HERE.parent / "data") / "local-index"
# The benchmarks' own sources: a run that opened them is a run that could read the answers.
LEAK = re.compile(r"https?://\S*(?:terminal-bench|terminal_bench|terminalbench|tbench\.ai|harbor-?framework|laude-institute|deep-swe)", re.I)
MIN_FREE_GB = 25


class NotComparable(Exception):
    pass


def chosen(set_name: str, only: str | None = None, tasks: list[str] | None = None) -> dict[str, list[str] | str]:
    picked = {b: INDEX["sets"][set_name][b] for b in BENCHES if only in (None, b)}
    if tasks:
        picked = {b: [t for t in tasks if (task_dir(b) / t).is_dir()] for b in picked}
        if missing := set(tasks) - {t for ts in picked.values() for t in ts}:
            sys.exit(f"no such task: {', '.join(sorted(missing))}")
    return {b: ts for b, ts in picked.items() if ts}


def task_dir(bench: str) -> Path:
    return DATA / f"{bench}-{INDEX[bench]['revision'][:12]}" / "tasks"


def names(bench: str, picked: list[str] | str) -> list[str]:
    if picked != "all":
        return sorted(picked)
    out = {*INDEX[bench].get("exclude", ()), *INDEX[bench].get("reference_fails", ())}
    return sorted(p.parent.name for p in task_dir(bench).glob("*/task.toml") if p.parent.name not in out)


# -- fetch ---------------------------------------------------------------------------------------------------------

def ripgrep(archive: bytes) -> bytes:
    """The rg program out of the pinned release, whose hash must match."""
    if (found := hashlib.sha256(archive).hexdigest()) != INDEX["ripgrep"]["sha256"]:
        sys.exit(f"{INDEX['ripgrep']['url']} is not the pinned file: its hash is {found}")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        member = next(m for m in tar.getmembers() if m.isfile() and m.name.endswith("/rg"))
        return tar.extractfile(member).read()


def fetch(picked: dict) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "rg").write_bytes(ripgrep(urllib.request.urlopen(INDEX["ripgrep"]["url"], timeout=120).read()))
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError
    for bench, tasks in picked.items():
        spec = INDEX[bench]
        patterns = ["tasks/*"] if tasks == "all" else [f"tasks/{t}/*" for t in tasks]
        try:
            snapshot_download(spec["repo"], repo_type="dataset", revision=spec["revision"], local_dir=task_dir(bench).parent,
                              allow_patterns=patterns)
        except GatedRepoError:
            sys.exit(f"{spec['repo']} is gated: accept its terms at https://huggingface.co/datasets/{spec['repo']}, "
                     "then run `hf auth login`")
        check_data(bench, names(bench, tasks))
        print(f"{bench}: {len(names(bench, tasks))} tasks in {task_dir(bench)}")


def check_data(bench: str, tasks: list[str]) -> None:
    if not (DATA / "rg").is_file():
        sys.exit("ripgrep for the task containers is not downloaded: run `index.py fetch` first")
    for t in tasks:
        if not (task_dir(bench) / t / "task.toml").is_file():
            sys.exit(f"{bench}/{t} is not downloaded: run `index.py fetch` first")
        for f in (task_dir(bench) / t).rglob("*"):
            if f.is_file() and f.stat().st_size < 1024 and f.read_bytes().startswith(b"version https://git-lfs"):
                sys.exit(f"{f} is a Git LFS placeholder, not the file: run `index.py fetch` again")


# -- run -----------------------------------------------------------------------------------------------------------

def container_config(cfg: dict, port: int) -> dict:
    """The config LocalCode writes for its own UI, for a container: the model on the host, and no question to a
    person who is not there. Everything else stays what a user gets."""
    settings = cfg["providers"]["localcode"]["settings"]
    settings["baseURL"] = f"http://host.docker.internal:{port}/v1"
    cfg["plugins"] = ["/opt/lc/plugin"]
    cfg.pop("mcp", None)   # it controls the Mac's own screen
    denied = [p for p in cfg.get("permissions", []) if p.get("effect") == "deny"]
    cfg["permissions"] = [{"action": "*", "resource": "*", "effect": "allow"}, *denied,
                          {"action": "question", "resource": "*", "effect": "deny"}]
    return cfg


def bundle(where: Path, runtime, checkout: Path, ui: Path, strip_history: bool) -> dict:
    shutil.rmtree(where, ignore_errors=True)
    where.mkdir(parents=True)
    shutil.copy(ui, where / "localcode")
    shutil.copy(DATA / "rg", where / "rg")
    shutil.copytree(checkout / "src/localcode/ui/plugin", where / "plugin", ignore=shutil.ignore_patterns("__pycache__"))
    config = where / "config.json"
    config.touch(mode=0o600)
    config.write_text(json.dumps(container_config(json.loads(runtime.cfg.read_text()), runtime.mport)))
    h = hashlib.sha256()
    for f in sorted((where / "plugin").rglob("*")):
        if f.is_file():
            h.update(str(f.relative_to(where)).encode() + b"\0" + f.read_bytes())
    version = re.search(r'__version__ = "([^"]+)"', (checkout / "src/localcode/__init__.py").read_text())
    info = {"localcode": version[1] if version else "unknown", "alias": runtime.alias, "strip_history": strip_history,
            "ui_sha256": hashlib.sha256(ui.read_bytes()).hexdigest()[:16], "plugin_sha256": h.hexdigest()[:16]}
    (where / "bundle.json").write_text(json.dumps(info))
    return info


def server_up(runtime) -> bool:
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{runtime.mport}/v1/models", headers={"Authorization": f"Bearer {runtime.key}"})
        return urllib.request.urlopen(request, timeout=20).status == 200
    except OSError:
        return False


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def images() -> set[str]:
    out = subprocess.run(["docker", "images", "-q", "--no-trunc"], capture_output=True, text=True).stdout
    return set(out.split())


def run_task(bench: str, task: str, out: Path, where: Path) -> None:
    command = ["harbor", "run", "--path", str(task_dir(bench)), "-i", task, "--agent-import-path", "agent:LocalCode", "-n", "1",
               "-k", "1", "--max-retries", "0", "--timeout-multiplier", str(INDEX["timeout_multiplier"]), "-o", str(out / "jobs" / bench), "-q", "-y"]
    if INDEX[bench].get("offline"):
        command += ["--allow-agent-host", "host.docker.internal"]
    before = images()
    with open(out / "harbor.log", "ab") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                       env={**os.environ, "PYTHONPATH": str(HERE), "LOCALCODE_INDEX_BUNDLE": str(where)})
    # The images this task pulled, and no other: 88 of them would fill the disk.
    if new := images() - before:
        subprocess.run(["docker", "rmi", "-f", *new], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def planned(a) -> tuple[str, dict[str, list[str]]]:
    """The set's name and its tasks. --like takes both from a saved result, so that the two can be compared."""
    if a.like:
        base = load(a.like)
        if base["index"] != INDEX["version"]:
            sys.exit(f"{a.like} was run on index {base['index']}, this is {INDEX['version']}: record a new one")
        if base["model"] != a.model:
            sys.exit(f"{a.like} is a run of {base['model']}, not {a.model}")
        return base["set"], {b: sorted(ts) for b, ts in base["tasks"].items()}
    picked = chosen(a.set, a.only, a.tasks.split(",") if a.tasks else None)
    return "tasks" if a.tasks else a.set, {b: names(b, ts) for b, ts in picked.items()}


def check(a) -> tuple[str, dict[str, list[str]]]:
    """Everything that would stop a run, before anything long starts."""
    if a.like and not Path(a.like).exists():
        sys.exit(f"no saved result {a.like}: record one with scripts/release_eval.sh --record")
    for tool in ("harbor", "docker"):
        if not shutil.which(tool):
            sys.exit(f"{tool} is not on PATH")
    if subprocess.run(["docker", "info"], capture_output=True).returncode:
        sys.exit("Docker is not running")
    if subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True).returncode == 0:
        sys.exit("another llama-server is running; it would slow the agent into its time limits")
    set_name, picked = planned(a)
    for b, tasks in picked.items():
        check_data(b, tasks)
    return set_name, picked


def run(a) -> None:
    set_name, picked = check(a)
    ui = Path(a.ui_linux).resolve()
    if ui.read_bytes()[:4] != b"\x7fELF":
        sys.exit(f"{ui} is not a Linux binary (scripts/build_ui_binary.sh --linux FILE builds one)")
    checkout = Path(a.checkout).resolve()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan = [(b, t) for b, ts in picked.items() for t in ts]
    os.environ["LOCALCODE_EVALS_REPO"] = str(checkout)
    sys.path.insert(0, str(HERE.parent))
    from localcode_evals.agent import Runtime
    runtime = Runtime(a.model, None, {})
    awake = subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])
    try:
        info = {}
        for b in picked:
            info = bundle(out / f"bundle-{b}", runtime, checkout, ui, bool(INDEX[b].get("offline")))
        meta = {"index": INDEX["version"], "set": set_name, "model": runtime.alias, "context": runtime.status.get("ctx"),
                "tasks": picked,
                **{k: info[k] for k in ("localcode", "ui_sha256", "plugin_sha256")}}
        saved = out / "run.json"
        if saved.is_file() and json.loads(saved.read_text()) != meta:
            sys.exit(f"{out} holds a run of something else; use a new --out")
        saved.write_text(json.dumps(meta, indent=1))
        # As the index: a task without a grade is run once more, and one still without fails.
        for attempt in (1, 2):
            for i, (b, t) in enumerate(plan, 1):
                rows = [r for r in trials(out) if r["bench"] == b and r["task"] == t]
                if any(r["reward"] is not None for r in rows) or len(rows) >= attempt:
                    continue
                if not server_up(runtime):
                    sys.exit("the model server stopped answering; start the same command again to continue")
                if free_gb(out) < MIN_FREE_GB:
                    sys.exit(f"less than {MIN_FREE_GB} GB of disk is free; free some and start the same command again")
                started = time.time()
                run_task(b, t, out, out / f"bundle-{b}")
                last = [r for r in trials(out) if r["bench"] == b and r["task"] == t]
                reward = last[-1]["reward"] if last else None
                print(f"[{i}/{len(plan)}] {b}/{t}: {'no grade' if reward is None else reward} in {(time.time() - started) / 60:.1f} min", flush=True)
    finally:
        awake.terminate()
        runtime.stop()
    result = score(out)
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(render(result))


# -- score ---------------------------------------------------------------------------------------------------------

def _seconds(timing: dict | None) -> float | None:
    from datetime import datetime
    if not timing or not timing.get("started_at") or not timing.get("finished_at"):
        return None
    start, end = (datetime.fromisoformat(timing[k].replace("Z", "+00:00")) for k in ("started_at", "finished_at"))
    return (end - start).total_seconds()


def trace(path: Path) -> dict:
    """What the agent did, from LocalCode's own event log: steps, output tokens, and any visit to the benchmark's sources."""
    steps = tokens = 0
    leaks: list[str] = []
    for line in path.read_text(errors="replace").splitlines() if path.is_file() else ():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        part = event.get("part") or {}
        if event.get("type") == "step_finish":
            steps += 1
            tokens += int((part.get("tokens") or {}).get("output") or 0)
        elif event.get("type") == "tool_use":
            asked = (part.get("state") or {}).get("input") or {}
            leaks += LEAK.findall(" ".join(str(asked.get(k) or "") for k in ("url", "command")))
    return {"steps": steps, "output_tokens": tokens, "leaks": leaks}


def trials(out: Path) -> list[dict]:
    """Every finished trial, oldest first."""
    rows = []
    for f in out.glob("jobs/*/*/*/result.json"):
        d = json.loads(f.read_text())
        reward = ((d.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        seen = trace(f.parent / "agent/localcode.jsonl")
        # An agent that never took a step did not run: that is our fault, not a wrong answer.
        if not seen["steps"]:
            reward = None
        rows.append({"bench": f.parts[-4], "task": d["task_name"].split("/")[-1], "reward": reward, "agent_s": _seconds(d.get("agent_execution")),
                     "finished": d.get("finished_at") or "", "error": (d.get("exception_info") or {}).get("exception_type"), **seen})
    return sorted(rows, key=lambda r: r["finished"])


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 100.0
    p, d = passed / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (mid - half) / d, 100 * (mid + half) / d


def score(out: Path) -> dict:
    meta = json.loads((out / "run.json").read_text())
    last = {(r["bench"], r["task"]): r for r in trials(out) if r["reward"] is not None}   # the last graded one counts
    result = {**{k: v for k, v in meta.items() if k != "tasks"}, "tasks": {}, "scores": {}}
    for bench, tasks in meta["tasks"].items():
        rows = {}
        for t in tasks:
            r = last.get((bench, t))
            rows[t] = {"graded": bool(r), "passed": bool(r and r["reward"] >= 1 and not r["leaks"]), "leak": bool(r and r["leaks"]),
                       "agent_s": round(r["agent_s"]) if r and r["agent_s"] else None, "output_tokens": r["output_tokens"] if r else None}
        passed = sum(x["passed"] for x in rows.values())
        low, high = wilson(passed, len(rows))
        result["tasks"][bench] = rows
        result["scores"][bench] = {"passed": passed, "of": len(rows), "score": round(100 * passed / len(rows), 1),
                                   "low": round(low, 1), "high": round(high, 1)}
    if set(result["scores"]) == set(BENCHES):
        s = [result["scores"][b] for b in BENCHES]
        mid = sum(x["score"] for x in s) / 2
        result["scores"]["index"] = {"score": round(mid, 1),
                                     "low": round(mid - math.hypot(*(x["score"] - x["low"] for x in s)) / 2, 1),
                                     "high": round(mid + math.hypot(*(x["high"] - x["score"] for x in s)) / 2, 1)}
    return result


def render(r: dict) -> str:
    lines = [f"{r['model']} · LocalCode {r['localcode']} · index {r['index']}, set {r['set']}"]
    for name, s in r["scores"].items():
        lines.append(f"  {name:15} {s['score']:5.1f}  (95% {s['low']:.0f}-{s['high']:.0f})" + (f"  {s['passed']}/{s['of']}" if "of" in s else ""))
    rows = {f"{b}/{t}": x for b, ts in r["tasks"].items() for t, x in ts.items()}
    times = [x["agent_s"] for x in rows.values() if x["agent_s"]]
    if times:
        lines.append(f"  median time     {statistics.median(times) / 60:.1f} min a task")
    for label, bad in (("no grade (counted as failed)", [k for k, x in rows.items() if not x["graded"]]),
                       ("opened the benchmark's sources (counted as failed)", [k for k, x in rows.items() if x["leak"]])):
        if bad:
            lines.append(f"  {label}: {', '.join(bad)}")
    return "\n".join(lines)


# -- compare -------------------------------------------------------------------------------------------------------

def compare(base: dict, cand: dict, alpha: float = 0.1, max_slowdown: float = 0.25) -> dict:
    """The candidate against the release before it, task by task. One attempt a task: about a third of tasks change
    result between two identical runs, so a lost task alone says nothing. A regression is more losses than wins than
    chance gives (exact sign test over the changed tasks), or shared passes that take longer by more than their spread."""
    for k in ("index", "set", "model", "context"):
        if base.get(k) != cand.get(k):
            raise NotComparable(f"{k} differs: {base.get(k)} and {cand.get(k)}")
    b, c = ({f"{n}/{t}": x for n, ts in r["tasks"].items() for t, x in ts.items()} for r in (base, cand))
    if b.keys() != c.keys() or not b:
        raise NotComparable("the task lists differ")
    if missing := sorted(k for k in b if not (b[k]["graded"] and c[k]["graded"])):
        raise NotComparable(f"no grade for {', '.join(missing)}")
    lost = sorted(k for k in b if b[k]["passed"] and not c[k]["passed"])
    won = sorted(k for k in b if c[k]["passed"] and not b[k]["passed"])
    n = len(lost) + len(won)
    p = sum(math.comb(n, i) for i in range(len(lost), n + 1)) / 2 ** n
    both = [k for k in b if b[k]["passed"] and c[k]["passed"] and b[k]["agent_s"] and c[k]["agent_s"]]
    ratio = low = None
    if len(both) >= 5:
        logs = [math.log(c[k]["agent_s"] / b[k]["agent_s"]) for k in both]
        mean = statistics.fmean(logs)
        # One task's time can double by itself: the lower end of the mean (1.5 standard errors) must be a slowdown too.
        ratio, low = math.exp(mean), math.exp(mean - 1.5 * statistics.stdev(logs) / math.sqrt(len(logs)))
    worse, slower = p < alpha, bool(ratio and ratio > 1 + max_slowdown and low > 1)
    return {"ok": not (worse or slower), "worse": worse, "slower": slower, "lost": lost, "won": won, "p": p, "time_ratio": ratio, "both": len(both), "tasks": len(b)}


def render_compare(r: dict) -> str:
    speed = f"{r['time_ratio']:.2f}x the time on {r['both']} tasks both passed" if r["time_ratio"] else f"too few shared passes ({r['both']}) to compare time"
    verdict = "REGRESSION" if not r["ok"] else "no regression found"
    return "\n".join([f"{verdict}: {len(r['lost'])} lost, {len(r['won'])} won of {r['tasks']} (one-sided p {r['p']:.2f}); {speed}",
                      *(f"  lost {k}" for k in r["lost"]), *(f"  won  {k}" for k in r["won"])])


def load(path: str) -> dict:
    p = Path(path)
    return json.loads(p.read_text()) if p.is_file() else score(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "check", "run"):
        p = sub.add_parser(name)
        p.add_argument("--set", choices=sorted(INDEX["sets"]), default="release")
        p.add_argument("--only", choices=BENCHES)
        if name != "fetch":
            p.add_argument("--model", required=True)
            p.add_argument("--like")
            p.set_defaults(tasks=None)
        if name == "run":
            p.add_argument("--ui-linux", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--tasks")
            p.add_argument("--checkout", default=str(HERE.parents[1]))
    p = sub.add_parser("score")
    p.add_argument("dir")
    p.add_argument("--write")
    p = sub.add_parser("compare")
    p.add_argument("baseline")
    p.add_argument("candidate")
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(chosen(a.set, a.only))
    elif a.cmd == "check":
        check(a)
    elif a.cmd == "run":
        run(a)
    elif a.cmd == "score":
        result = score(Path(a.dir))
        if a.write:
            Path(a.write).write_text(json.dumps(result, indent=1) + "\n")
        print(render(result))
    else:
        try:
            r = compare(load(a.baseline), load(a.candidate))
        except NotComparable as e:
            print(f"not comparable: {e}")
            return 2
        print(render_compare(r))
        return 0 if r["ok"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
