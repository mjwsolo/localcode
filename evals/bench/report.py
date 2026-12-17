"""Read a bench run's Inspect logs and report success, process and time, with intervals, per tier.

Everything comes from the logs: scores, measurements, process counts, speeds, and the Mac state the runner put in
each log's eval metadata. Nothing is re-scored. The report shape follows the design:

    LocalCode Bench 1.0 . build <ui sha> . 16 GB tier (emulated) . 5 epochs
    model / quant               success          pass^3  process  time/success
    ...
    paired B vs A: success +0.01 [-0.05, +0.03] non-inferior; time/success -38% [-44, -31]

- success: pass rate with a 95% interval clustered on task (stats.clustered_mean).
- pass^3: tau-bench pass^k over every trial of a task (needs 3+ trials per task).
- process: loop, invalid, printed, refused, missing-file, edit-miss, rewrite and question events per 100 tool calls.
- time/success: median wall time of passing trials. Time spent on failed trials is reported on its own line
  (wasted time), and paired comparisons of speed use matched successes only (both arms passed the same task and
  epoch). For same-model A/B arms the release gate's own matched-success and failed-attempt lines (evals/gate.py)
  are printed per clean pair rather than recomputed here.
- pairs whose Mac state differs or was unclean (macstate.pair_contamination) are dropped and listed.
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import macstate, stats
from .transcript import RATE_KEYS

GATE = Path(__file__).resolve().parent.parent / "gate.py"
QUANT_RE = re.compile(r"((?:UD-)?(?:IQ\d_[A-Z0-9]+|Q\d_K(?:_[A-Z0-9]+)?|Q\d_\d|BF16|F16|MXFP4\w*|NVFP4))", re.I)
GRADES = ("bench_tests", "hidden_tests")


@dataclass
class Row:
    log: str
    task: str            # Inspect task name (bench, fresh_codegen, engine_speed)
    arm: str
    position: int
    model: str
    sample: str
    epoch: int
    family: str
    split: str
    kind: str
    passed: bool | None
    nums: dict = field(default_factory=dict)
    process: dict = field(default_factory=dict)
    speed: dict = field(default_factory=dict)
    mac_before: dict = field(default_factory=dict)
    mac_after: dict = field(default_factory=dict)
    runtime: dict = field(default_factory=dict)
    build: str | None = None
    errored: bool = False
    drafter: str | None = None

    @property
    def pair(self) -> int:
        return self.position // 2

    @property
    def wall(self) -> float | None:
        v = self.nums.get("wall_s", self.speed.get("total_s"))
        return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def _finite(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def load(run_dir: Path) -> list[Row]:
    from inspect_ai.log import read_eval_log
    rows: list[Row] = []
    for f in sorted(run_dir.rglob("*.eval")):
        log = read_eval_log(str(f))
        meta = log.eval.metadata or {}
        for s in log.samples or []:
            sc = s.scores or {}
            grade = next((sc[g] for g in GRADES if g in sc), None)
            m = s.metadata or {}
            meas = sc.get("measurements")
            runtime = ((meas.metadata or {}).get("runtime") if meas else None) or ((sc["speed"].metadata or {}).get("runtime") if "speed" in sc else None) or {}
            status = (meas.metadata or {}) if meas else {}
            passed = None if grade is None else (grade.value == "C" and not status.get("timed_out") and not status.get("runtime_failed"))
            rows.append(Row(
                log=str(f), task=log.eval.task.split("/")[-1], arm=str(meta.get("bench_arm", "A")),
                position=int(meta.get("bench_position", 0)), model=str(meta.get("bench_model") or log.eval.model.split("/", 1)[-1]),
                sample=str(s.id), epoch=int(s.epoch), family=str(m.get("family") or m.get("kind") or log.eval.task),
                split=str(m.get("split") or m.get("purpose") or ""), kind=str(m.get("kind") or ""),
                passed=passed, nums={k: _finite(v) for k, v in (meas.value.items() if meas and isinstance(meas.value, dict) else [])},
                process=dict(sc["process"].value) if "process" in sc and isinstance(sc["process"].value, dict) else {},
                speed={k: _finite(v) for k, v in sc["speed"].value.items()} if "speed" in sc and isinstance(sc["speed"].value, dict) else {},
                mac_before=meta.get("mac_before") or {}, mac_after=meta.get("mac_after") or {}, runtime=runtime,
                build=(runtime or {}).get("ui_binary_sha"), errored=bool(s.error), drafter=m.get("drafter")))
    return rows


def quant_of(model: str) -> str:
    m = QUANT_RE.search(model)
    return m.group(1) if m else "picker"


# ----------------------------------------------------------------------------- per configuration

def success(rows: list[Row]) -> stats.Estimate | None:
    graded = [r for r in rows if r.passed is not None]
    if not graded:
        return None
    return stats.clustered_mean([float(r.passed) for r in graded], [r.sample for r in graded], bounds=(0.0, 1.0))


def pass_k(rows: list[Row], k: int) -> float | None:
    by: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        if r.passed is not None:
            by[r.sample].append(r.passed)
    if not by or min(len(v) for v in by.values()) < k:
        return None
    return stats.pass_hat_k(by, k)


def process_rates(rows: list[Row]) -> dict:
    procs = [r.process for r in rows if r.process]
    if not procs:
        return {}
    calls = sum(p.get("calls", 0) or 0 for p in procs)
    out = {k: (100.0 * sum(p.get(k, 0) or 0 for p in procs) / calls if calls else None) for k in RATE_KEYS}
    out["process"] = sum(v for v in out.values() if v is not None) if calls else None
    out["budget_success"] = sum(p.get("budget_success", 0) or 0 for p in procs) / len(procs)
    out["calls"] = calls
    return out


def time_cost(rows: list[Row]) -> dict:
    """Time per success (median over passing trials) and the time spent on failed attempts, reported apart.

    Same definitions as evals/gate.py's failed-attempt lines (which the paired report prints verbatim): wasted
    time and total time per success including failures are unavailable when any graded trial has no wall time,
    rather than undercounted.
    """
    graded = [r for r in rows if r.passed is not None]
    untimed = sum(1 for r in graded if r.wall is None)
    wins = [r.wall for r in graded if r.passed and r.wall is not None]
    lost = [r.wall for r in graded if not r.passed and r.wall is not None]
    complete = bool(graded) and not untimed
    return {"time_per_success_s": stats.median(wins), "wasted_s": sum(lost) if complete else None,
            "failed_trials": sum(1 for r in graded if not r.passed),
            "time_per_success_incl_failures_s": (sum(wins) + sum(lost)) / len(wins) if complete and wins else None,
            "untimed": untimed}


def speed_summary(rows: list[Row]) -> dict:
    out = {}
    for key in ("decode_tps", "prefill_tps", "ttft_s", "draft_acceptance"):
        out[key] = stats.median([r.speed.get(key) for r in rows if r.speed])
    out["decode_tps_agent"] = stats.median([r.nums.get("decode_tps") for r in rows])
    out["prefill_tps_agent"] = stats.median([r.nums.get("prefill_tps") for r in rows])
    out["first_action_s"] = stats.median([r.nums.get("first_action_s") for r in rows if r.passed])
    out["generated_tokens"] = stats.median([r.nums.get("generated_tokens") for r in rows if r.passed])
    return out


def summarize(rows: list[Row]) -> dict:
    est = success(rows)
    return {"success": est, "pass1": est.mean if est else None, "pass3": pass_k(rows, 3), **time_cost(rows),
            "rates": process_rates(rows), "speed": speed_summary(rows), "trials": len(rows),
            "tasks": len({r.sample for r in rows})}


# ----------------------------------------------------------------------------- pairing

def clean_pairs(rows: list[Row], own_engines: int = 0) -> tuple[set[int], dict[int, list[str]]]:
    by_pos: dict[int, Row] = {}
    for r in rows:
        by_pos.setdefault(r.position, r)
    pairs: dict[int, list[int]] = defaultdict(list)
    for pos in by_pos:
        pairs[pos // 2].append(pos)
    keep, dropped = set(), {}
    for p, positions in sorted(pairs.items()):
        if len(positions) != 2:
            dropped[p] = ["pair incomplete"]
            continue
        a, b = (by_pos[x] for x in sorted(positions))
        if a.arm == b.arm:
            dropped[p] = ["both arms of the pair are the same configuration"]
            continue
        why = macstate.pair_contamination({"before": a.mac_before, "after": a.mac_after},
                                          {"before": b.mac_before, "after": b.mac_after}, own_engines=own_engines)
        if why:
            dropped[p] = why
        else:
            keep.add(p)
    return keep, dropped


def compare(rows: list[Row], base: str = "A", cand: str = "B", margin: float = 0.05, own_engines: int = 0) -> dict:
    keep, dropped = clean_pairs(rows, own_engines)
    idx = defaultdict(dict)
    for r in rows:
        if r.pair in keep and r.passed is not None:
            idx[(r.task, r.sample, r.epoch, r.pair)][r.arm] = r
    matched = [(v[base], v[cand]) for v in idx.values() if base in v and cand in v]
    out: dict = {"pairs_kept": sorted(keep), "pairs_dropped": dropped, "matched_trials": len(matched)}
    if not matched:
        return out
    paired = stats.paired_difference([(b.sample, float(b.passed), float(c.passed)) for b, c in matched])
    out["success_diff"] = paired
    out["verdict"] = stats.non_inferiority(paired.diff, margin)
    if paired.sd_task_diff:
        out["tasks_needed_for_margin"] = stats.tasks_needed(margin, paired.sd_task_diff)
        out["power_at_margin"] = stats.power(paired.tasks, margin, paired.sd_task_diff)
    both = [(b, c) for b, c in matched if b.passed and c.passed and b.wall and c.wall]
    if both:
        logs = [math.log(c.wall / b.wall) for b, c in both]
        est = stats.clustered_mean(logs, [b.sample for b, _ in both])
        out["time_ratio"] = (math.exp(est.mean), math.exp(est.low) if math.isfinite(est.low) else None,
                             math.exp(est.high) if math.isfinite(est.high) else None, len(both))
    for key in ("decode_tps", "prefill_tps", "ttft_s"):
        pairs = [(b.sample, b.speed.get(key), c.speed.get(key)) for b, c in matched if b.speed.get(key) and c.speed.get(key)]
        if pairs:
            est = stats.clustered_mean([math.log(y / x) for _, x, y in pairs], [t for t, _, _ in pairs])
            out[f"{key}_ratio"] = (math.exp(est.mean), math.exp(est.low) if math.isfinite(est.low) else None,
                                   math.exp(est.high) if math.isfinite(est.high) else None, len(pairs))
    base_c = [b for b, _ in matched]; cand_c = [c for _, c in matched]
    out["cost"] = {base: time_cost(base_c), cand: time_cost(cand_c)}
    return out


def gate_lines(rows: list[Row], keep: set[int], base: str = "A", cand: str = "B") -> list[str]:
    """For same-model arms, the release gate's own matched-success and failed-attempt report per clean pair."""
    out = []
    folders = defaultdict(dict)
    for r in rows:
        if r.pair in keep and r.task in ("bench", "fresh_codegen"):
            folders[(r.pair, r.task)][r.arm] = (Path(r.log).parent, r.model)
    for (pair, task), arms in sorted(folders.items()):
        if base not in arms or cand not in arms or arms[base][1] != arms[cand][1]:
            continue
        res = subprocess.run([sys.executable, str(GATE), str(arms[base][0]), str(arms[cand][0]), "--set", "all"],
                             capture_output=True, text=True)
        out.append(f"-- gate.py, pair {pair}, {task} --")
        out += [line for line in (res.stdout + res.stderr).splitlines() if line.strip()]
    return out


# ----------------------------------------------------------------------------- rendering

def _pct(x):
    return "-" if x is None else f"{x * 100:+.0f}%"


def _f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def render(rows: list[Row], base: str = "A", cand: str = "B", margin: float = 0.05, own_engines: int = 0, gate: bool = True) -> str:
    if not rows:
        return "no samples found"
    lines = []
    epochs = max(r.epoch for r in rows)
    builds = sorted({r.build for r in rows if r.build})
    before = next((r.mac_before for r in rows if r.mac_before), {})
    tier = before.get("ram_tier_gb")
    emulated = any((r.runtime or {}).get("ram_gb") for r in rows) or before.get("tier_emulated")
    lines.append(f"LocalCode Bench 1.0 . build {', '.join(builds) or 'unknown'} . "
                 f"{tier or '?'} GB tier{' (emulated)' if emulated else ''} . {epochs} epochs")
    by_cfg: dict[tuple, list[Row]] = defaultdict(list)
    for r in rows:
        by_cfg[(r.task, r.arm, r.model)].append(r)
    for task in sorted({r.task for r in rows}):
        lines.append(f"\n[{task}]")
        if task == "engine_speed":
            lines.append(f"{'arm':<4}{'model / quant':<44}{'decode t/s':>11}{'prefill t/s':>12}{'ttft s':>8}{'draft acc':>10}")
            for (t, arm, model), rs in sorted(by_cfg.items()):
                if t != task:
                    continue
                for kind in ("ttft", "decode", "prefill"):
                    k = [r for r in rs if r.kind == kind]
                    if k:
                        sp = speed_summary(k)
                        lines.append(f"{arm:<4}{(model + ' ' + kind)[:43]:<44}{_f(sp['decode_tps'], 1):>11}{_f(sp['prefill_tps'], 0):>12}"
                                     f"{_f(sp['ttft_s'], 2):>8}{_f(sp['draft_acceptance'], 2):>10}")
            continue
        lines.append(f"{'arm':<4}{'model / quant':<40}{'success':>18}{'pass^3':>8}{'process':>9}{'time/success':>14}{'wasted':>9}")
        for (t, arm, model), rs in sorted(by_cfg.items()):
            if t != task:
                continue
            s = summarize(rs)
            est = s["success"]
            succ = "-" if est is None else f"{est.mean:.2f} ±{(est.high - est.mean) if math.isfinite(est.high) else float('nan'):.2f}"
            proc = s["rates"].get("process")
            tps = "-" if s["time_per_success_s"] is None else f"{s['time_per_success_s']:.0f} s"
            wasted = "-" if s["wasted_s"] is None else f"{s['wasted_s']:.0f} s"
            lines.append(f"{arm:<4}{(model + ' / ' + quant_of(model))[:39]:<40}{succ:>18}{_f(s['pass3']):>8}{_f(proc, 1):>9}"
                         f"{tps:>14}{wasted:>9}")
            if task == "bench":
                fams = defaultdict(list)
                for r in rs:
                    fams[r.family].append(r)
                for f_name, fr in sorted(fams.items()):
                    e = success(fr)
                    rr = process_rates(fr)
                    lines.append(f"      {f_name:<34}{('-' if e is None else e.fmt()):>24}  process {_f(rr.get('process'), 1)}  "
                                 f"budget-3 {_f(rr.get('budget_success'))}")
            if task == "fresh_codegen":
                sp = speed_summary(rs)
                lines.append(f"      decode {_f(sp['decode_tps'], 1)} t/s, prefill {_f(sp['prefill_tps'], 0)} t/s, "
                             f"first token {_f(sp['ttft_s'])} s, draft acceptance {_f(sp['draft_acceptance'])}")
        arms = {r.arm for r in rows if r.task == task}
        if base in arms and cand in arms:
            c = compare([r for r in rows if r.task == task], base, cand, margin, own_engines)
            if c.get("success_diff"):
                d = c["success_diff"]
                lines.append(f"paired {cand} vs {base}: success {d.diff.mean:+.2f} [{d.diff.low:+.2f}, {d.diff.high:+.2f}] "
                             f"{c['verdict']} (margin {margin:.2f}; {c['matched_trials']} matched trials, {d.tasks} tasks, "
                             f"correlation {_f(d.correlation)})")
                if c.get("tasks_needed_for_margin"):
                    lines.append(f"  power to detect a {margin:.2f} drop: {c['power_at_margin']:.2f}; tasks needed for 0.80: {c['tasks_needed_for_margin']}")
            if c.get("time_ratio"):
                m, lo, hi, n = c["time_ratio"]
                lines.append(f"  time/success on {n} matched successes {_pct(m - 1)} [{_pct(lo - 1 if lo else None)}, {_pct(hi - 1 if hi else None)}]")
            for key in ("decode_tps", "prefill_tps", "ttft_s"):
                if c.get(f"{key}_ratio"):
                    m, lo, hi, n = c[f"{key}_ratio"]
                    lines.append(f"  {key} {_pct(m - 1)} [{_pct(lo - 1 if lo else None)}, {_pct(hi - 1 if hi else None)}] over {n} matched requests")
            if c.get("cost"):
                for arm, tc in c["cost"].items():
                    lines.append(f"  {arm}: failed attempts {tc['failed_trials']} took {_f(tc['wasted_s'], 0)} s; "
                                 f"time per success including failures {_f(tc['time_per_success_incl_failures_s'], 0)} s")
            for p, why in sorted(c.get("pairs_dropped", {}).items()):
                lines.append(f"  dropped pair {p}: {'; '.join(why)}")
            if gate:
                lines += ["  " + x for x in gate_lines([r for r in rows if r.task == task], set(c.get("pairs_kept", [])), base, cand)]
    errored = sum(r.errored for r in rows)
    if errored:
        lines.append(f"\n{errored} sample(s) errored; they count as failures where graded.")
    return "\n".join(lines)
