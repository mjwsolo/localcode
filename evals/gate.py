#!/usr/bin/env python3
"""Compare a candidate Inspect log against a baseline and apply the gate rule.

  gate.py <baseline.eval> <candidate.eval> [--min-drop 5] [--se-mult 2] [--set regression]

Each argument is an Inspect AI log (or a directory of them) written by
`inspect eval localcode_evals/...`. One row per sample and epoch.

Per task: pass rate over trials (pass@1 estimate). Paired difference = candidate - baseline
on identical, nonempty task/model/trial sets. Invalid or incomplete inputs fail closed. Standard error of the mean paired difference across tasks.
Blocks when the mean drop exceeds max(min_drop points, se_mult * SE) AND either at least one task
went from all-pass to all-fail, or the aggregate drop is large (20+ points over 5+ tasks). Exit 1 = blocked.
Also lists tasks that regressed, improved, or are new, and the efficiency medians.
"""
import argparse, json, math, statistics, sys
from collections import defaultdict
from fractions import Fraction

ap = argparse.ArgumentParser(); ap.add_argument("baseline"); ap.add_argument("candidate")
ap.add_argument("--min-drop", type=float, default=5.0); ap.add_argument("--se-mult", type=float, default=2.0); ap.add_argument("--set", default="regression")
ap.add_argument('--max-speed-drop', type=float, default=0.30, help='block when median decode tok/s falls by more than this fraction (default 0.30)')
ap.add_argument('--require-performance', action='store_true', help='fail closed when any model lacks finite positive decode measurements')
ap.add_argument('--require-task-speedup', action='store_true',
                help='per model require no lost passes and lower total and median paired time on shared passes')
a = ap.parse_args()

def rows_of(path):
    """Rows from Inspect logs; a .jsonl of the same rows is accepted so the rule
    itself can be tested without Inspect installed."""
    from pathlib import Path
    p = Path(path)
    if p.is_file() and p.suffix not in (".eval", ".json"):
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    from inspect_ai.log import read_eval_log
    logs = sorted(p.glob("*.eval")) if p.is_dir() else [p]
    if not logs: raise ValueError(f"no Inspect logs in {path}")
    rows = []
    for f in logs:
        log = read_eval_log(str(f))
        if log.status != "success": raise ValueError(f"{f.name}: run status is {log.status}")
        for s in log.samples or []:
            scores = s.scores or {}
            # bench_tests is hidden_tests with LocalCode Bench's family metrics (localcode_evals/bench_tasks.py).
            kinds = scores.keys() & {"hidden_tests", "bench_tests", "harnessbench_outcome"}
            if s.error or len(kinds) != 1:
                raise ValueError(f"{f.name}: sample {s.id} epoch {s.epoch} needs exactly one supported grade")
            kind = kinds.pop()
            grade = scores[kind].value
            if kind == "harnessbench_outcome":
                success = grade.get("task_success") if isinstance(grade, dict) else None
                if success not in (0, 1):
                    raise ValueError(f"invalid task_success for {s.id}")
                passed = bool(success)
            else:
                if grade not in ("C", "I"):
                    raise ValueError(f"invalid {kind} grade for {s.id}")
                passed = grade == "C"
            metrics = scores.get("measurements")
            nums = metrics.value if metrics and isinstance(metrics.value, dict) else {}
            status = (metrics.metadata or {}) if metrics else {}
            rows.append({**{k: (v if type(v) in (int, float) and math.isfinite(v) else None) for k, v in nums.items()},
                         "input": s.input, "on_battery": _on_battery(status, log),
                         "runtime_failed": status.get("runtime_failed"), "timed_out": status.get("timed_out"),
                         "task": str(s.id), "model": log.eval.model, "trial": s.epoch,
                         "purpose": (s.metadata or {}).get("purpose"), "scorer": kind, "pass": passed})
    return rows

def _on_battery(status, log):
    """The trial's own power reading, else the bench's Mac state recorded for the whole arm."""
    if status.get("on_battery") is not None:
        return status.get("on_battery")
    source = ((log.eval.metadata or {}).get("mac_before") or {}).get("power_source")
    return {"battery": True, "ac": False}.get(source)

def load(path):
    by = defaultdict(list)
    seen = set()
    for r in rows_of(path):
        if a.set != "all" and r.get("purpose") != a.set: continue
        key = (r["task"], r["model"], r["trial"])
        if key in seen:
            raise ValueError(f"duplicate trial: {key}")
        if not isinstance(r.get("pass"), bool):
            raise ValueError(f"pass must be a boolean: {key}")
        # The grader can accept files left behind by a crashed or timed-out UI.
        # Retain that trial in the denominator, but never count it as completed.
        if r.get("runtime_failed") or r.get("timed_out"):
            r["pass"] = False
        seen.add(key)
        by[key[:2]].append(r)
    return by

try:
    B, C = load(a.baseline), load(a.candidate)
    def coverage(data):
        return {(task, model, row["trial"], row.get("scorer")) for (task, model), rows in data.items() for row in rows}
    if not B or coverage(B) != coverage(C):
        raise ValueError("comparison requires identical, nonempty task/model/trial sets")
    # The same task ID can be reused in a diagnostic with different instructions.
    # Compare the prompts in memory without printing their contents.
    def prompts(data):
        return {(task, model, row["trial"]): row.get("input")
                for (task, model), rows in data.items() for row in rows}
    if prompts(B) != prompts(C):
        raise ValueError("prompt mismatch between paired trials")
except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
    print(f"RESULT: BLOCKED (invalid evaluation input: {error})", file=sys.stderr)
    sys.exit(1)
def rate(rows): return 100.0 * sum(r["pass"] for r in rows) / len(rows)
common = sorted(set(B) & set(C)); new = sorted(set(C) - set(B)); gone = sorted(set(B) - set(C))
diffs = [rate(C[k]) - rate(B[k]) for k in common]
mean = statistics.fmean(diffs) if diffs else 0.0
se = (statistics.stdev(diffs) / math.sqrt(len(diffs))) if len(diffs) > 1 else float("inf")
threshold = max(a.min_drop, a.se_mult * se if math.isfinite(se) else a.min_drop)
regressed = [k for k in common if rate(B[k]) == 100 and rate(C[k]) == 0]
improved = [k for k in common if rate(C[k]) > rate(B[k])]
worse = [k for k in common if rate(C[k]) < rate(B[k])]

def med(rows, key):
    xs = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return statistics.median(xs) if xs else None
print(f"tasks compared: {len(common)}  new: {len(new)}  missing in candidate: {len(gone)}")
print(f"baseline pass rate {statistics.fmean(rate(B[k]) for k in common) if common else 0:.1f}%  candidate {statistics.fmean(rate(C[k]) for k in common) if common else 0:.1f}%")
print(f"mean paired difference {mean:+.1f} points, SE {se if math.isfinite(se) else float('nan'):.1f}, block threshold -{threshold:.1f}")
for label, keys in (("regressed (all-pass -> all-fail)", regressed), ("worse", [k for k in worse if k not in regressed]), ("improved", improved), ("new", new)):
    if keys: print(f"  {label}: " + ", ".join(f"{t}[{m[:12]}]" for t, m in keys))
allB = [r for k in common for r in B[k]]; allC = [r for k in common for r in C[k]]
for key in ("steps", "wall_s"):
    print(f"  all trials median {key}: baseline {med(allB, key)} -> candidate {med(allC, key)}")
# Speed: a candidate that decodes much slower than the baseline on the same
# model is a regression even when every task still passes (the Ollama 0.3x
# upgrade halved Qwen 3.6 decode; pass rates would not have caught it).
speed_blocked = False
# Keep model populations separate: a fast MoE must not hide a dense-model regression.
for model in sorted({key[1] for key in common}):
    rows_b = [r for key in common if key[1] == model for r in B[key]]
    rows_c = [r for key in common if key[1] == model for r in C[key]]
    # Pair by identity, even when Inspect emits samples in different orders.
    candidates = {(r["task"], r["trial"]): r for r in rows_c}
    pairs = [(r, candidates[r["task"], r["trial"]]) for r in rows_b]
    unmatched = sum(b.get("on_battery") != c.get("on_battery") for b, c in pairs)
    if unmatched:
        print(f"  {model}: power mismatch in {unmatched} paired trial(s), speed comparison inconclusive")
        speed_blocked |= a.require_task_speedup
    elif all(b.get("on_battery") is None for b, _ in pairs):
        print(f"  {model}: power source unreported")
    lost = sum(b["pass"] and not c["pass"] for b, c in pairs)
    gained = sum(c["pass"] and not b["pass"] for b, c in pairs)
    shared = [(b.get("wall_s"), c.get("wall_s")) for b, c in pairs if b["pass"] and c["pass"]]
    print(f"  {model}: shared passes {len(shared)}/{len(pairs)}, lost {lost}, gained {gained}")
    # Account for retry costs separately. A shorter failed attempt never earns
    # a speed win: the gate below still requires faster matched successes.
    if all(type(t := r.get("wall_s")) in (int, float) and math.isfinite(t) and t > 0 for r in rows_b + rows_c):
        failed_b, failed_c = (sum(r["wall_s"] for r in rows if not r["pass"]) for rows in (rows_b, rows_c))
        print(f"  time spent on failed attempts {failed_b:.1f}s -> {failed_c:.1f}s")
        if any(r["pass"] for r in rows_b) and any(r["pass"] for r in rows_c):
            cost_b, cost_c = (sum(r["wall_s"] for r in rows) / sum(r["pass"] for r in rows)
                              for rows in (rows_b, rows_c))
            print(f"  total time per success including failures {cost_b:.1f}s -> {cost_c:.1f}s")
    else:
        print("  total time including failures unavailable")
    if shared and all(type(t) in (int, float) and math.isfinite(t) and t > 0 for pair in shared for t in pair):
        # Compare the recorded decimal seconds. Binary rounding can turn an
        # exact tie into a strict improvement on both sums and paired ratios.
        shared = [(Fraction(str(b)), Fraction(str(c))) for b, c in shared]
        baseline, candidate = map(sum, zip(*shared))
        ratio = statistics.median(c / b for b, c in shared)
        print(f"  shared pass time {float(baseline):.1f}s -> {float(candidate):.1f}s, median paired change {float(ratio - 1):+.1%}")
        faster = candidate < baseline and ratio < 1
    else:
        print("  shared pass time unavailable")
        faster = False
    if a.require_task_speedup and (lost or not faster):
        print("  task speedup unproven or a previous pass was lost")
        speed_blocked = True
    dB, dC = med(rows_b, "decode_tps"), med(rows_c, "decode_tps")
    valid = all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (dB, dC))
    if not valid:
        print(f"  {model}: decode speed unknown")
        speed_blocked |= a.require_performance
        continue
    print(f"  {model} median decode tok/s: {dB:.1f} -> {dC:.1f} ({(dC/dB-1)*100:+.0f}%)")
    speed_blocked |= dC < dB * (1 - a.max_speed_drop)
    # Time to first token is dominated by prefill, so a prefill collapse is a
    # speed regression even when decode is unchanged. Skipped when not measured.
    fB, fC = med(rows_b, "prefill_tps"), med(rows_c, "prefill_tps")
    if all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (fB, fC)):
        print(f"  {model} median prefill tok/s: {fB:.1f} -> {fC:.1f} ({(fC/fB-1)*100:+.0f}%)")
        speed_blocked |= fC < fB * (1 - a.max_speed_drop)
pB, pC = med(allB, "prefill_tps"), med(allC, "prefill_tps")
if pB and pC: print(f"  median prefill tok/s: baseline {pB:.1f} -> candidate {pC:.1f} ({(pC / pB - 1) * 100:+.0f}%)")
vB, vC = med(allB, "tool_validity"), med(allC, "tool_validity")
if vB is not None and vC is not None: print(f"  median tool-call validity: baseline {vB:.2f} -> candidate {vC:.2f}")
# A clear aggregate drop blocks even when no single task went from all-pass to
# all-fail (every task losing half its trials is not noise).
clear_drop = len(diffs) >= 5 and math.isfinite(se) and -mean > threshold and -mean >= 20.0
blocked = ((-mean > threshold) and (bool(regressed) or clear_drop)) or speed_blocked
print("\nRESULT:", "BLOCKED" if blocked else "OK")
sys.exit(1 if blocked else 0)
