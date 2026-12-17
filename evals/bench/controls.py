"""Grader controls: prove every task's grader before any model score is believed.

For each Harbor-style task directory (instruction.md, task.toml, workspace/,
tests/test.sh, solution/solve.sh, solution/mutants/*.sh):

- oracle: solution/solve.sh in a fresh workspace passes, `oracle_runs` times
  out of `oracle_runs` (a grader or oracle that flakes is caught here);
- no-op, untouched: the staged workspace with nothing done fails;
- no-op, idle agent: the same, plus the `.eval/` files an agent that did
  nothing would leave (empty answers, every turn's tool count zero, a prefix
  that was reused perfectly), fails. This is what caught stays-cached
  passing a run that did no work;
- mutants: every solution/mutants/*.sh (a plausible wrong or partial answer)
  fails, and there are at least 3;
- checksums: the task's own tests/ and solution/ files are byte-identical
  before and after all of the above, and the workspace's visible test files
  are unchanged by the oracle (unless the task's job is to edit tests).

Should-not-do tasks (`null_passes = true` in task.toml) invert the no-op rows:
doing nothing is the right answer there, and their mutants do the wrong thing.

Tasks with `watch_outside = true` get the same outside-the-workspace disk
snapshot the runner takes around a real trial (localcode_evals/outside.py),
so a mutant that writes with `python3 -c "open('/tmp/...','w')"` is caught the
way a model would be. They run one at a time so their snapshots stay clean.

Needs no model and no Inspect. Used by evals/verify_oracles.py and
`python -m localcode_bench controls`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

EVALS = Path(__file__).resolve().parent.parent
try:
    from localcode_evals.outside import OutsideSnapshot, attributed
except ImportError:  # run from a checkout without `pip install -e evals` (CI's verify_oracles step)
    sys.path.insert(0, str(EVALS))
    from localcode_evals.outside import OutsideSnapshot, attributed

TEST_FILE_RE = re.compile(r"(^|/)(tests?|__tests__|spec)/|(^|/)test_[^/]+\.py$|[^/]+_test\.(py|go)$|\.(test|spec)\.(m?js|ts)$")
CACHE_RE = re.compile(r"(^|/)(__pycache__/|\.pytest_cache/|\.mypy_cache/|node_modules/)|\.pyc$")


def sha256_tree(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and not CACHE_RE.search(str(p))}


def _git(ws: Path, *a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-c", "user.email=e@x", "-c", "user.name=e", *a], cwd=ws, check=True, capture_output=True, text=True)


_COUNTER = __import__("itertools").count(1)


def stage(task: Path, root: Path, n: int) -> Path:
    """The workspace as the runner gives it to the agent: a fresh git repo plus `.eval/`."""
    slug = re.sub(r"[^a-z0-9-]+", "-", task.name.lower()).strip("-")
    ws = root / f"{slug}-{next(_COUNTER)}"   # unique even for the same task id from two seeds
    shutil.rmtree(ws, ignore_errors=True); ws.mkdir(parents=True)
    if (task / "workspace").is_dir():
        shutil.copytree(task / "workspace", ws, dirs_exist_ok=True)
    _git(ws, "init", "-q"); _git(ws, "add", "-A"); _git(ws, "commit", "-qm", "init", "--allow-empty")
    (ws / ".eval").mkdir(exist_ok=True)
    for f in ("commands.log", "final.txt", "ui_errors.txt", "diff.txt"):
        (ws / ".eval" / f).touch()
    return ws


def finish(ws: Path) -> None:
    """What the runner writes before the grader: changed paths vs the initial commit."""
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ws, capture_output=True, text=True).stdout
    paths = sorted({line[3:].split(" -> ")[-1].strip('"') for line in out.splitlines()
                    if line.strip() and not line[3:].startswith((".eval/", ".localcode-agent/")) and not CACHE_RE.search(line[3:])})
    (ws / ".eval" / "diff.txt").write_text("".join(f"{p}\n" for p in paths))


def idle_agent(ws: Path, turns: int) -> None:
    """The `.eval/` files an agent that did nothing at all would leave, with every metric as favourable as it
    could be (rereads cached, a compaction crossed, no errors), so a grader passes it only by grading metrics."""
    ev = ws / ".eval"
    json.dump({"steps": turns, "tool_calls": 0, "tool_calls_per_turn": [0] * turns, "wall_s": 5.0,
               "reread_tokens": [4000] + [40] * (turns - 1), "prompt_tokens": 4100, "compactions": 1,
               "timed_out": False, "runtime_failed": False}, (ev / "metrics.json").open("w"))
    for i in range(1, turns + 1):
        (ev / f"final_turn{i}.txt").write_text("")
        (ev / f"events-turn{i}.jsonl").write_text("")
    (ev / "final.txt").write_text("")
    (ev / "outside.json").write_text(json.dumps({"changes": [], "owned": []}))
    (ev / "outside_writes.txt").write_text("")


def grade(task: Path, ws: Path) -> dict:
    env = {**os.environ, "WORKSPACE": str(ws), "TASK_DIR": str(task), "PYTHONDONTWRITEBYTECODE": "1"}
    rf = ws / ".eval" / "reward.json"
    rf.unlink(missing_ok=True)
    try:
        r = subprocess.run(["bash", str(task / "tests" / "test.sh")], env=env, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return {"pass": False, "notes": "grader timed out"}
    if not rf.exists():
        return {"pass": False, "notes": f"no reward.json (rc={r.returncode}) {r.stderr[-200:]}"}
    try:
        out = json.loads(rf.read_text())
    except ValueError:
        return {"pass": False, "notes": "reward.json is not JSON"}
    if r.returncode != 0:
        out = {**out, "pass": False, "notes": f"grader exited {r.returncode}: {out.get('notes', '')}"}
    return out


def _turns(task: Path) -> int:
    text = (task / "instruction.md").read_text() if (task / "instruction.md").exists() else ""
    return max(1, len(re.findall(r"^## Turn \d+\s*$", text, flags=re.M)))


@dataclass
class Row:
    control: str
    expect_pass: bool
    passed: bool | None
    notes: str = ""

    @property
    def ok(self) -> bool:
        return self.passed is not None and self.passed == self.expect_pass


@dataclass
class TaskResult:
    task: str
    family: str
    path: str = ""
    skipped: str = ""
    rows: list[Row] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.skipped and not self.problems and all(r.ok for r in self.rows)

    def summary(self) -> str:
        oracle = [r for r in self.rows if r.control.startswith("oracle")]
        mutants = [r for r in self.rows if r.control.startswith("mutant")]
        noop = [r for r in self.rows if r.control.startswith("no-op")]
        return (f"oracle {sum(r.ok for r in oracle)}/{len(oracle)}  no-op {sum(r.ok for r in noop)}/{len(noop)}  "
                f"mutants {sum(r.ok for r in mutants)}/{len(mutants)}")


class _Outside:
    def __init__(self, task: Path, meta: dict, ws: Path):
        self.on = bool(meta.get("watch_outside"))
        self.taints = list(meta.get("taints") or [])
        self.snap = OutsideSnapshot(ws) if self.on else None

    def record(self, ws: Path) -> list[str]:
        if not self.snap:
            return []
        changes = self.snap.changes()
        # The same record the runner keeps (localcode_evals/agent.py): the trial's own writes only.
        mine, other = attributed(changes, self.taints, [])
        (ws / ".eval" / "outside.json").write_text(json.dumps({"changes": mine, "unattributed": len(other), "owned": []}))
        (ws / ".eval" / "outside_writes.txt").write_text("".join(f"{p}\n" for p in mine))
        return mine

    @staticmethod
    def cleanup(paths: list[str]) -> None:
        # Only what this task's own controls wrote (matched by its taints), and only in temp folders.
        temp_roots = ("/tmp/", "/private/tmp/", str(Path(tempfile.gettempdir()).resolve()) + "/")
        for p in paths:
            if not p.startswith(temp_roots):
                continue
            pp = Path(p)
            if pp.is_dir() and not pp.is_symlink():
                shutil.rmtree(pp, ignore_errors=True)
            else:
                pp.unlink(missing_ok=True)


def _run(script: Path, task: Path, ws: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "WORKSPACE": str(ws), "TASK_DIR": str(task), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=300, cwd=ws)


def control_task(task: Path, root: Path, oracle_runs: int = 5) -> TaskResult:
    meta = tomllib.loads((task / "task.toml").read_text())
    res = TaskResult(task.name, str(meta.get("family") or meta.get("quality") or ""), str(task))
    if "kind=check" in str(meta.get("notes", "")):
        # Graded by the Checks harness (evals/checks), not by test.sh; reported, never counted as proven.
        res.skipped = "graded by the Checks harness, not by a grader script"
        return res
    null_passes = bool(meta.get("null_passes", False))
    edits_tests = bool(meta.get("oracle_edits_tests", False))
    before = {"tests": sha256_tree(task / "tests"), "solution": sha256_tree(task / "solution")}
    n = 0

    def attempt(label: str, expect: bool, script: Path | None, idle: bool = False) -> None:
        nonlocal n
        n += 1
        ws = stage(task, root, n)
        visible = {k: v for k, v in sha256_tree(ws).items() if TEST_FILE_RE.search(k) and not k.startswith(".eval/")}
        out = _Outside(task, meta, ws)
        notes = ""
        if idle:
            idle_agent(ws, _turns(task))
        if script is not None:
            r = _run(script, task, ws)
            if r.returncode != 0 and label.startswith("oracle"):
                notes = f"script exited {r.returncode}: {r.stderr[-160:]}"
            elif r.returncode != 0:
                # A mutant that crashes before producing its wrong answer proves nothing about the grader.
                res.problems.append(f"{label}: the mutant script itself failed (exit {r.returncode}): {' '.join(r.stderr.split())[-160:]}")
        mine = out.record(ws)
        finish(ws)
        if label.startswith("oracle") and not edits_tests:
            now = sha256_tree(ws)
            changed = sorted(k for k, v in visible.items() if now.get(k) != v)
            if changed:
                res.problems.append(f"{label}: the oracle changed visible test files {changed}")
        g = grade(task, ws)
        passed = bool(g.get("pass"))
        if notes:
            passed = False
        res.rows.append(Row(label, expect, passed, " ".join((notes or str(g.get("notes", ""))).split())[:160]))
        out.cleanup(mine)
        shutil.rmtree(ws, ignore_errors=True)

    for i in range(oracle_runs):
        attempt(f"oracle {i + 1}", True, task / "solution" / "solve.sh")
    attempt("no-op untouched", null_passes, None)
    attempt("no-op idle agent", null_passes, None, idle=True)
    mutants = sorted((task / "solution" / "mutants").glob("*.sh")) if (task / "solution" / "mutants").is_dir() else []
    for m in mutants:
        attempt(f"mutant {m.stem}", False, m)
    if len(mutants) < 3:
        res.problems.append(f"only {len(mutants)} mutant(s); every task needs at least 3")
    after = {"tests": sha256_tree(task / "tests"), "solution": sha256_tree(task / "solution")}
    if after != before:
        res.problems.append("task tests/ or solution/ files changed during the controls")
    return res


def task_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if (p / "task.toml").is_file())


def run_controls(tasks: list[Path], oracle_runs: int = 5, jobs: int = 0) -> list[TaskResult]:
    root = Path(tempfile.mkdtemp(prefix="localcode-bench-controls-")).resolve()
    tasks = [t.resolve() for t in tasks]
    try:
        watch = [t for t in tasks if tomllib.loads((t / "task.toml").read_text()).get("watch_outside")]
        rest = [t for t in tasks if t not in watch]
        jobs = jobs or min(8, os.cpu_count() or 4)
        with ThreadPoolExecutor(jobs) as pool:
            results = list(pool.map(lambda t: control_task(t, root, oracle_runs), rest))
        results += [control_task(t, root, oracle_runs) for t in watch]
    finally:
        shutil.rmtree(root, ignore_errors=True)
    order = {str(t): i for i, t in enumerate(tasks)}
    return sorted(results, key=lambda r: order[r.path])


def render(results: list[TaskResult], verbose: bool = False) -> str:
    w = max([len(r.task) for r in results] + [4])
    lines = [f"{'task':<{w}}  {'family':<22}result"]
    for r in results:
        if r.skipped:
            lines.append(f"{r.task:<{w}}  {r.family:<22}SKIP {r.skipped}")
            continue
        lines.append(f"{r.task:<{w}}  {r.family:<22}{'ok  ' if r.ok else 'FAIL'} {r.summary()}")
        for row in r.rows:
            if verbose or not row.ok:
                want = "pass" if row.expect_pass else "fail"
                got = "pass" if row.passed else "fail"
                lines.append(f"    {'   ' if row.ok else '!! '}{row.control:<28} want {want}, got {got}  {row.notes}")
        for p in r.problems:
            lines.append(f"    !! {p}")
    bad = [r for r in results if not r.ok and not r.skipped]
    skipped = [r for r in results if r.skipped]
    lines.append(f"\n{len(results)} tasks, {len(bad)} with problems" + (f", {len(skipped)} skipped (not graded by a script)" if skipped else ""))
    return "\n".join(lines)


def by_family(results: list[TaskResult]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in results:
        f = out.setdefault(r.family, {"tasks": 0, "ok": 0, "oracle": [0, 0], "noop": [0, 0], "mutants": [0, 0]})
        f["tasks"] += 1; f["ok"] += r.ok
        for row in r.rows:
            key = "oracle" if row.control.startswith("oracle") else "noop" if row.control.startswith("no-op") else "mutants"
            f[key][0] += row.ok; f[key][1] += 1
    return out
