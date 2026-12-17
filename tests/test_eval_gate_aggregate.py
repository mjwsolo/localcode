"""The gate blocks a clear aggregate drop even with no task going all-pass to all-fail."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def _rows(passes, tasks=10):
    return "".join(
        json.dumps(dict(task=f"t{i}", model="test", trial=t, purpose="regression", **{"pass": ok})) + "\n"
        for i in range(tasks) for t, ok in enumerate(passes, 1))


def _gate(tmp_path, base, cand):
    b, c = tmp_path / "b", tmp_path / "c"
    b.write_text(base)
    c.write_text(cand)
    return subprocess.run([sys.executable, str(ROOT / "evals/gate.py"), str(b), str(c)],
                          capture_output=True, text=True)


def test_half_the_trials_lost_on_every_task_blocks(tmp_path):
    assert _gate(tmp_path, _rows([True, True]), _rows([True, False])).returncode == 1


def test_prefill_collapse_blocks_even_when_decode_is_unchanged(tmp_path):
    def rows(prefill):
        return "".join(json.dumps(dict(task="t", model="test", trial=1, purpose="regression", **{"pass": True},
                                       decode_tps=50.0, prefill_tps=prefill)) + "\n")
    assert _gate(tmp_path, rows(500.0), rows(500.0)).returncode == 0
    assert _gate(tmp_path, rows(500.0), rows(100.0)).returncode == 1


def test_identical_runs_pass(tmp_path):
    assert _gate(tmp_path, _rows([True, True]), _rows([True, True])).returncode == 0


def _task_speed(tmp_path, base, cand):
    paths = [tmp_path / name for name in ("before", "after")]
    for path, rows in zip(paths, (base, cand)):
        path.write_text("".join(json.dumps({
            "task": "edit", "model": model, "trial": trial, "purpose": "regression",
            "pass": passed, "wall_s": wall,
        }) + "\n" for model, trial, passed, wall in rows))
    return subprocess.run([sys.executable, str(ROOT / "evals/gate.py"), *paths, "--require-task-speedup"],
                          capture_output=True, text=True)


def test_task_speed_pairs_epochs_and_excludes_failed_trials(tmp_path):
    base = [("m", 1, True, 20), ("m", 2, False, 300)]
    result = _task_speed(tmp_path, base, [("m", 2, False, 1), ("m", 1, True, 25)])
    assert result.returncode == 1
    assert "shared pass time 20.0s -> 25.0s" in result.stdout
    assert _task_speed(tmp_path, base, [("m", 2, False, 400), ("m", 1, True, 15)]).returncode == 0


def test_task_speed_blocks_missing_evidence_and_lost_passes(tmp_path):
    failed = [("m", 1, False, 5)]
    assert _task_speed(tmp_path, failed, failed).returncode == 1
    base = [("m", 1, True, 40), ("m", 2, True, 50)]
    for passed, wall in [(False, 1), (True, None), (True, 0), (True, True), (True, float("inf"))]:
        result = _task_speed(tmp_path, base, [("m", 1, passed, wall), ("m", 2, True, 10)])
        assert result.returncode == 1
        assert "task speedup unproven" in result.stdout


def test_task_speed_requires_improved_total_and_typical_time_per_model(tmp_path):
    base = [("m", 1, True, 100), ("m", 2, True, 5), ("m", 3, True, 5)]
    for times in [(20, 6, 6), (130, 4, 4)]:
        assert _task_speed(tmp_path, base, [("m", i, True, t) for i, t in enumerate(times, 1)]).returncode == 1
    assert _task_speed(tmp_path, base + [("b", 1, True, 5)],
                       [("m", i, True, 1) for i in range(1, 4)] + [("b", 1, True, 6)]).returncode == 1


def test_task_speed_requires_matched_power_per_trial(tmp_path):
    def row(battery, t):
        return json.dumps({"task": "t", "model": "m", "purpose": "regression",
                           "pass": True, "trial": 1, "on_battery": battery, "wall_s": t})

    for previous, current in [(True, False), (False, True), (None, False)]:
        # Ordinary quality comparisons still work with unmatched power data.
        assert _gate(tmp_path, row(previous, 10), row(current, 5)).returncode == 0
        result = subprocess.run([sys.executable, str(ROOT / "evals/gate.py"), str(tmp_path / "b"),
                                 str(tmp_path / "c"), "--require-task-speedup"], capture_output=True, text=True)
        assert result.returncode == 1
        assert "power mismatch" in result.stdout


def test_task_speed_decimal_tie_is_not_a_win(tmp_path):
    # Real paired timings. Binary addition makes the candidate look faster
    # by one ULP even though both sets total exactly 29.8 seconds.
    base = [("m", 1, True, 16.0), ("m", 2, True, 13.8)]
    candidate = [("m", 1, True, 16.4), ("m", 2, True, 13.4)]
    result = _task_speed(tmp_path, base, candidate)
    assert result.returncode == 1
    assert "shared pass time 29.8s -> 29.8s" in result.stdout
    assert _task_speed(tmp_path, base, [candidate[0], ("m", 2, True, 13.3)]).returncode == 0


def test_failed_attempts_count_toward_cost_but_never_prove_a_speedup(tmp_path):
    base = [("m", 1, True, 30), ("m", 2, False, 100)]
    result = _task_speed(tmp_path, base, [("m", 1, True, 31), ("m", 2, False, 2)])
    assert result.returncode == 1
    assert "time spent on failed attempts 100.0s -> 2.0s" in result.stdout
    assert "total time per success including failures 130.0s -> 33.0s" in result.stdout
    assert "reproducible regressions confirmed" not in result.stdout
    result = _task_speed(tmp_path, base, [("m", 1, False, 1), ("m", 2, False, 1)])
    assert result.returncode == 1
    assert "total time per success" not in result.stdout
