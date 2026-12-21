#!/usr/bin/env python3
"""Helper for scripts/release_eval.sh: read two Harness-Bench runs and compare them.

    release_eval.py summarize <inspect log or directory> [--out run.json] [--expected-tasks id,id,...]
    release_eval.py compare <previous run> <candidate run> [--score-margin 0.05] [--max-slowdown 0.25]
    release_eval.py previous --candidate 0.5.41rc1 [--index-json file]
    release_eval.py tasks

A "run" is an Inspect AI log (or a directory of them) or the JSON that
`summarize` writes. `compare` exits 0 when the candidate is acceptable, 1 when
its mean score fell by more than the margin or it took more than the allowed
fraction longer on matched successes, and 2 when the runs
cannot be compared (different or missing tasks). Only reading Inspect logs
requires inspect_ai.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import urllib.request
from pathlib import Path

SCORE = "harnessbench_outcome"
DEFAULT_TASKS = ("002-monorepo-affected-build", "010-layered-config-resolution", "035-workspace-dependency-resolution",
                 "092-bounded-cache-eviction-repair", "089-file-watcher-atomic-save-repair", "120-http-cookie-jar-policy-repair")


class Incomparable(Exception):
    pass


def _num(value) -> float | None:
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _decode_totals(requests) -> dict:
    """Sum server measurements before computing rates. Never substitute missing counters."""
    if not isinstance(requests, list) or not requests:
        return {}
    tokens = ms = 0
    for request in requests:
        if not isinstance(request, dict):
            return {}
        count = _num(request.get("decode_tokens"))
        elapsed = _num(request.get("decode_ms"))
        if count is None or count <= 0 or not count.is_integer() or elapsed is None or elapsed <= 0:
            return {}
        tokens += int(count)
        ms += elapsed
    return {"decode_tokens": tokens, "decode_ms": ms}


def summarize_log(path: str | Path) -> dict:
    """{"tasks": {id: {"score", "passed", "wall_s", "error"}}} from Inspect logs."""
    from inspect_ai.log import read_eval_log
    p = Path(path)
    logs = sorted(p.glob("*.eval")) if p.is_dir() else [p]
    if not logs:
        raise Incomparable(f"no Inspect logs in {path}")
    tasks: dict[str, dict] = {}
    for f in logs:
        log = read_eval_log(str(f))
        if log.status != "success" or not log.samples:
            raise Incomparable(f"incomplete Inspect log: {f.name}")
        for s in log.samples:
            if str(s.id) in tasks:
                raise Incomparable(f"duplicate attempt for task {s.id}, compare each run separately")
            scores = s.scores or {}
            outcome = scores.get(SCORE)
            value = outcome.value if outcome is not None and isinstance(outcome.value, dict) else {}
            measured = scores.get("measurements")
            wall = _num((measured.value if measured is not None and isinstance(measured.value, dict) else {}).get("wall_s"))
            # A grader can award points for files written before the CLI
            # crashed or timed out. Keep those points for diagnosis only.
            metadata = (measured.metadata or {}) if measured is not None else {}
            runtime = metadata.get("runtime") or {}
            usage = metadata.get("usage_tokens")
            output_tokens = _num(usage.get("output")) if isinstance(usage, dict) else None
            success = value.get("task_success")
            score = _num(value.get("outcome_score"))
            error = bool(s.error or metadata.get("runtime_failed") or metadata.get("timed_out")
                         or success not in (0, 1) or score is None or not 0 <= score <= 1)
            tasks[str(s.id)] = {"score": score or 0.0, "passed": not error and success == 1,
                                "wall_s": wall, "error": error, "output_tokens": output_tokens,
                                "model": runtime.get("model"), "on_battery": metadata.get("on_battery"),
                                "completion_recorded": all(type(metadata.get(k)) is bool
                                                           for k in ("runtime_failed", "timed_out")),
                                **_decode_totals(metadata.get("server_requests"))}
    return {"tasks": tasks}


def load_run(path: str | Path) -> dict:
    p = Path(path)
    if p.is_dir() and (p / "run.json").is_file():  # a summary kept beside the logs (also what the tests use)
        p = p / "run.json"
    if p.is_file() and p.suffix == ".json":
        data = json.loads(p.read_text())
        if "tasks" not in data:
            raise Incomparable(f"{path} is not a run summary")
        return data
    return summarize_log(p)


def _wall(row: dict) -> float | None:
    value = _num(row.get("wall_s"))
    return value if value is not None and value > 0 else None


def totals(run: dict) -> dict:
    rows = run["tasks"]
    n = len(rows)
    return {"tasks": n, "mean_score": sum(r["score"] for r in rows.values()) / n if n else 0.0,
            "passed": sum(1 for r in rows.values() if r["passed"] and not r.get("error")),
            "wall_s": sum(_wall(r) or 0.0 for r in rows.values()),
            "errors": sum(1 for r in rows.values() if r.get("error")),
            "timed": n > 0 and all(_wall(r) is not None for r in rows.values())}


def paired_rounds(first: dict, second: dict) -> dict:
    """Pair by task AND round, so a later pass cannot replace a failed trial."""
    if first["tasks"].keys() != second["tasks"].keys():
        raise Incomparable("different tasks between rounds")
    return {"rounds": 2, "tasks": {f"{task}#{index}": row
                      for index, run in enumerate((first, second), 1)
                      for task, row in run["tasks"].items()}}


def check_release_run(run: dict) -> None:
    for task, row in run["tasks"].items():
        if row.get("on_battery") is not False:
            raise Incomparable(f"release timing requires recorded AC power for {task}")
        if not isinstance(row.get("model"), str) or not row["model"].strip():
            raise Incomparable(f"missing runtime model for {task}")
        if row.get("completion_recorded") is not True:
            raise Incomparable(f"missing runtime completion flags for {task}")


# A task both versions got at least half right is comparable work for timing when none passed in both.
PROGRESS_SCORE = 0.5


def compare(previous: dict, candidate: dict, score_margin: float = 0.05, max_slowdown: float = 0.25) -> dict:
    if not 0 <= score_margin <= 1 or not math.isfinite(max_slowdown) or max_slowdown < 0:
        raise Incomparable("invalid score or slowdown limit")
    a, b = set(previous["tasks"]), set(candidate["tasks"])
    if not a or not b:
        raise Incomparable("a run has no tasks")
    if a != b:
        raise Incomparable(f"different tasks: only previous {sorted(a - b)}, only candidate {sorted(b - a)}")
    for run in (previous, candidate):
        for task, row in run["tasks"].items():
            if not isinstance(row.get("passed"), bool) or not isinstance(row.get("error", False), bool):
                raise Incomparable(f"invalid completion status for task {task}")
            score = _num(row.get("score"))
            if score is None or not 0 <= score <= 1:
                raise Incomparable(f"invalid score for task {task}")
    for key in ("model", "on_battery"):
        values = {row.get(key) for run in (previous, candidate) for row in run["tasks"].values()}
        if len(values) > 1:
            raise Incomparable(f"inconsistent {key} across attempts")
    pt, ct = totals(previous), totals(candidate)
    reasons = []
    valid = sorted(t for t in a if not previous["tasks"][t].get("error") and not candidate["tasks"][t].get("error"))
    if len(valid) != len(a):
        reasons.append("incomplete or errored attempts, rerun before comparing releases")
    drop = pt["mean_score"] - ct["mean_score"]
    if drop > score_margin + 1e-12:
        reasons.append(f"mean score fell {drop:.3f} (limit {score_margin:.3f})")
    if ct["passed"] < pt["passed"]:
        reasons.append(f"fewer verified passes ({pt['passed']} → {ct['passed']})")
    if not pt["timed"] or not ct["timed"]:
        reasons.append("wall time missing or invalid for some tasks, cannot judge speed")
    solved = [t for t in valid if previous["tasks"][t]["passed"] and candidate["tasks"][t]["passed"]]

    def timing(ids):
        before = [_wall(previous["tasks"][t]) for t in ids]
        after = [_wall(candidate["tasks"][t]) for t in ids]
        if not ids or None in before or None in after:
            return {"tasks": len(ids), "previous_s": None, "candidate_s": None, "slowdown": None}
        return {"tasks": len(ids), "previous_s": sum(before), "candidate_s": sum(after),
                "slowdown": sum(after) / sum(before) - 1}

    successful = timing(solved)
    # Speed is judged on the same finished work. When no task passed in both runs (hard tasks
    # and a small model can leave the previous release with no full pass at all), it is judged
    # on tasks both versions got at least half right, so a better candidate is not blocked
    # only because the older release never finished one.
    basis, basis_kind = solved, "passed"
    if not solved:
        basis = [t for t in valid if _num(previous["tasks"][t].get("score")) >= PROGRESS_SCORE
                 and _num(candidate["tasks"][t].get("score")) >= PROGRESS_SCORE]
        basis_kind = "progress"
    speed = timing(basis)
    slowdown = speed["slowdown"]
    median_change = None
    if previous.get("rounds") == 2 and basis:
        for index in (1, 2):
            if not any(t.endswith(f"#{index}") for t in basis):
                reasons.append(f"no task to time in round {index}")
    if not basis:
        reasons.append(f"no task passed, or scored at least {PROGRESS_SCORE}, in both runs: speed cannot be measured")
    elif slowdown is not None:
        median_change = statistics.median(
            _wall(candidate["tasks"][t]) / _wall(previous["tasks"][t]) - 1 for t in basis)
        what = "that passed both runs" if basis_kind == "passed" else f"both runs scored at least {PROGRESS_SCORE} on"
        if slowdown > max_slowdown + 1e-12:
            reasons.append(f"{slowdown:.1%} slower on {len(basis)} task(s) {what} (limit {max_slowdown:.1%})")
    # Report generation cost only for the same completed work. A partial
    # counter or missing telemetry on either version makes totals misleading.
    generation = {}
    if solved:
        for label, run in (("previous", previous), ("candidate", candidate)):
            counts = [_num(run["tasks"][t].get("output_tokens")) for t in solved]
            if not all(n is not None and n.is_integer() and n > 0 for n in counts):
                generation = {}
                break
            generation[label] = int(sum(counts))
    decode = {}
    if solved:
        for label, run in (("previous", previous), ("candidate", candidate)):
            sums = _decode_totals([run["tasks"][t] for t in solved])
            if not sums:
                decode = {}
                break
            seconds = sums["decode_ms"] / 1000
            decode[label] = {"seconds": seconds, "tps": sums["decode_tokens"] / seconds}
    return {"decode": decode, "generation": generation, "successful_pairs": successful,
            "previous": pt, "candidate": ct, "score_drop": drop, "slowdown": slowdown,
            "speed_tasks": len(basis), "speed_basis": basis_kind, "speed_pairs": speed, "median_time_change": median_change, "ok": not reasons, "reasons": reasons,
            "regressed": sorted(t for t in valid if previous["tasks"][t]["passed"] and not candidate["tasks"][t]["passed"]),
            "fixed": sorted(t for t in valid if candidate["tasks"][t]["passed"] and not previous["tasks"][t]["passed"])}


def render(result: dict, previous_label: str = "previous", candidate_label: str = "candidate") -> str:
    def row(label, t):
        return f"{label:<11} score {t['mean_score']:.3f}   passed {t['passed']}/{t['tasks']}   wall {t['wall_s']:.0f}s   errors {t['errors']}"
    change = f"score change {-result['score_drop']:+.3f}"
    if result["slowdown"] is not None:
        change += f"   median paired time change {result['median_time_change']:+.1%}"
    lines = [row(previous_label, result["previous"]), row(candidate_label, result["candidate"]), change]
    pairs = result["successful_pairs"]
    progress = result.get("speed_pairs") or {}
    if not pairs["tasks"] and result.get("speed_basis") == "progress" and progress.get("slowdown") is not None:
        lines.append(f"No task passed both runs. Scored at least {PROGRESS_SCORE} in both ({progress['tasks']})"
                     f"   {progress['previous_s']:.1f}s → {progress['candidate_s']:.1f}s   time change {progress['slowdown']:+.1%}")
    elif not pairs["tasks"]:
        lines.append("No task passed both runs. Successful completion times cannot be compared.")
    elif pairs["slowdown"] is None:
        lines.append("Missing or invalid timing for a task that passed both runs.")
    else:
        lines.append(f"Passed both runs ({pairs['tasks']})   {pairs['previous_s']:.1f}s → {pairs['candidate_s']:.1f}s"
                     f"   time change {pairs['slowdown']:+.1%}")
    if tokens := result.get("generation"):
        before, after = tokens["previous"], tokens["candidate"]
        lines.append(f"Output tokens on matched successes   {before:,} → {after:,} ({after / before - 1:+.1%})")
    if decode := result.get("decode"):
        before, after = decode["previous"], decode["candidate"]
        lines.append(f"Server decode on matched successes   {before['seconds']:.1f}s → {after['seconds']:.1f}s"
                     f"   {before['tps']:.1f} → {after['tps']:.1f} tok/s")
    if result["regressed"]:
        lines.append("passed before, fails now: " + ", ".join(result["regressed"]))
    if result["fixed"]:
        lines.append("failed before, passes now: " + ", ".join(result["fixed"]))
    lines.append("RESULT: ok" if result["ok"] else "RESULT: BLOCKED - " + "; ".join(result["reasons"]))
    return "\n".join(lines)


def _final(v: str):
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", v)
    return tuple(map(int, m.groups())) if m else None


def previous_release(candidate: str, versions) -> str | None:
    """Newest final release strictly older than the candidate's base version."""
    m = re.match(r"\d+\.\d+\.\d+", candidate)
    if not m:
        raise ValueError(f"not a version: {candidate}")
    base = _final(m.group(0))
    older = [(t, v) for v in versions if (t := _final(v)) and t < base]
    return max(older)[1] if older else None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("run")
    s.add_argument("--out")
    s.add_argument("--release", action="store_true", help="Require AC power and runtime metadata")
    s.add_argument("--expected-tasks", help="Require exactly these comma-separated task IDs")
    c = sub.add_parser("compare")
    c.add_argument("previous")
    c.add_argument("candidate")
    c.add_argument("--score-margin", type=float, default=0.05)
    c.add_argument("--max-slowdown", type=float, default=0.25)
    c.add_argument("--previous-label", default="previous")
    c.add_argument("--candidate-label", default="candidate")
    c.add_argument("--json-out")
    c.add_argument("--second-round", nargs=2, metavar=("PREVIOUS", "CANDIDATE"))
    v = sub.add_parser("previous")
    v.add_argument("--candidate", required=True)
    v.add_argument("--index-json", help="PyPI JSON file to read instead of fetching")
    sub.add_parser("tasks")
    a = p.parse_args(argv)
    if a.cmd == "tasks":
        print(",".join(DEFAULT_TASKS))
        return 0
    if a.cmd == "previous":
        if a.index_json:
            data = json.loads(Path(a.index_json).read_text())
        else:
            with urllib.request.urlopen("https://pypi.org/pypi/localcode/json", timeout=30) as r:
                data = json.load(r)
        found = previous_release(a.candidate, list(data["releases"]))
        if not found:
            print("no earlier final release found", file=sys.stderr)
            return 2
        print(found)
        return 0
    try:
        if a.cmd == "summarize":
            run = load_run(a.run)
            if a.expected_tasks is not None:
                ids = [item.strip() for item in a.expected_tasks.split(",")]
                expected, actual = set(ids), set(run["tasks"])
                if "" in expected or len(expected) != len(ids):
                    raise Incomparable("expected task IDs must be nonempty and unique")
                if actual != expected:
                    raise Incomparable(f"missing tasks {sorted(expected - actual)}, unexpected tasks {sorted(actual - expected)}")
            if a.release:
                check_release_run(run)
            text = json.dumps(run, indent=2)
            if a.out:
                Path(a.out).write_text(text + "\n")
            else:
                print(text)
            return 0
        previous, candidate = load_run(a.previous), load_run(a.candidate)
        if a.second_round:
            previous = paired_rounds(previous, load_run(a.second_round[0]))
            candidate = paired_rounds(candidate, load_run(a.second_round[1]))
            check_release_run(previous)
            check_release_run(candidate)
        result = compare(previous, candidate, a.score_margin, a.max_slowdown)
    except Incomparable as exc:
        print(f"cannot compare: {exc}", file=sys.stderr)
        return 2
    print(render(result, a.previous_label, a.candidate_label))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(result, indent=2) + "\n")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
