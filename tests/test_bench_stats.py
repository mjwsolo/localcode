"""LocalCode Bench statistics against values worked out by hand."""
import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")
pytest.importorskip("statsmodels")
pytest.importorskip("localcode_bench")
from localcode_bench import stats  # noqa: E402


def test_clustered_mean_matches_the_hand_formula():
    # mean 0.5; cluster residual sums a: 0, b: +1, c: -1; G = 3, N = 6, K = 1
    # var = G/(G-1) * (N-1)/(N-K) * sum(e_g^2) / N^2 = 1.5 * 1 * 2 / 36 = 1/12
    e = stats.clustered_mean([1, 0, 1, 1, 0, 0], list("aabbcc"))
    assert e.mean == 0.5 and e.clusters == 3 and e.n == 6
    assert e.se == pytest.approx(math.sqrt(1 / 12))
    t = 4.302652729911275          # t(0.975, df = G - 1 = 2)
    assert e.low == pytest.approx(0.5 - t * math.sqrt(1 / 12)) and e.high == pytest.approx(0.5 + t * math.sqrt(1 / 12))


def test_one_observation_per_cluster_is_the_ordinary_standard_error():
    xs = [1, 0, 1, 1]
    e = stats.clustered_mean(xs, ["a", "b", "c", "d"])
    # sd with ddof=1 is 0.5, se = 0.5 / 2 = 0.25; the G/(G-1) factor reproduces ddof=1
    assert e.se == pytest.approx(0.25)


def test_degenerate_inputs():
    assert stats.clustered_mean([1, 1, 1], ["a", "b", "c"]).se == 0.0
    single = stats.clustered_mean([1, 0], ["a", "a"])
    assert math.isinf(single.high) and single.clusters == 1
    with pytest.raises(ValueError):
        stats.clustered_mean([], [])


def test_pass_hat_k_is_the_tau_bench_estimator():
    # task a: 4 of 5 -> C(4,3)/C(5,3) = 4/10; task b: 1 of 5 -> 0
    assert stats.pass_hat_k({"a": [1, 1, 0, 1, 1], "b": [1, 0, 0, 0, 0]}, 3) == pytest.approx(0.2)
    assert stats.pass_hat_k({"a": [1, 1, 0, 1, 1]}, 1) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        stats.pass_hat_k({"a": [1, 0]}, 3)


def test_paired_difference_clusters_on_task():
    rows = [("a", 1, 1), ("a", 0, 1), ("b", 1, 0), ("b", 1, 1), ("c", 0, 0), ("c", 0, 1)]
    p = stats.paired_difference(rows)
    # diffs a: 0, 1; b: -1, 0; c: 0, 1 -> mean 1/6; residual sums 2/3, -4/3, 2/3
    # var = 1.5 * (4/9 + 16/9 + 4/9) / 36 = 1/9
    assert p.diff.mean == pytest.approx(1 / 6) and p.diff.se == pytest.approx(1 / 3)
    assert p.tasks == 3 and p.pairs == 6
    # per-task rates: baseline a .5 b 1 c 0, candidate a 1 b .5 c .5 -> pearson r = 0 by hand
    assert p.correlation == pytest.approx(0.0, abs=1e-12)
    assert p.sd_task_diff == pytest.approx(math.sqrt(1 / 3))


def test_power_and_tasks_needed():
    # paired t-test, effect size d = 0.1 / 0.2 = 0.5, alpha 0.05 two-sided, power 0.8 -> n = 33.4 -> 34
    assert stats.tasks_needed(0.1, 0.2) == 34
    assert stats.power(34, 0.1, 0.2) == pytest.approx(0.8078, abs=1e-3)
    assert stats.power(34, 0.1, 0.2) > stats.power(10, 0.1, 0.2)
    with pytest.raises(ValueError):
        stats.tasks_needed(0, 0.2)


@pytest.mark.parametrize("low,high,verdict", [(0.01, 0.2, "superior"), (-0.03, 0.04, "non-inferior"),
                                              (-0.3, -0.1, "inferior"), (-0.2, 0.1, "inconclusive")])
def test_non_inferiority(low, high, verdict):
    e = stats.Estimate((low + high) / 2, 0.1, low, high, 10, 5)
    assert stats.non_inferiority(e, 0.05) == verdict


def test_time_cost_keeps_failed_attempts_apart():
    from localcode_bench.report import Row, time_cost

    def row(passed, wall):
        return Row(log="x", task="bench", arm="A", position=0, model="m", sample="s", epoch=1, family="f",
                   split="regression", kind="", passed=passed, nums={} if wall is None else {"wall_s": wall})
    c = time_cost([row(True, 100), row(True, 300), row(False, 50), row(False, 70)])
    assert c["time_per_success_s"] == 200          # median of passes only
    assert c["wasted_s"] == 120 and c["failed_trials"] == 2
    assert c["time_per_success_incl_failures_s"] == 260   # (100 + 300 + 50 + 70) / 2
    # One trial without a wall time: totals are unavailable, never undercounted.
    c = time_cost([row(True, 100), row(False, None)])
    assert c["wasted_s"] is None and c["time_per_success_incl_failures_s"] is None and c["untimed"] == 1
    assert c["time_per_success_s"] == 100


def test_pass_rate_intervals_stay_inside_zero_to_one():
    single = stats.clustered_mean([1.0, 0.0], ["a", "a"], bounds=(0.0, 1.0))
    assert (single.low, single.high) == (0.0, 1.0)
    wide = stats.clustered_mean([1, 1, 1, 0], list("abcd"), bounds=(0.0, 1.0))
    assert 0.0 <= wide.low <= wide.mean <= wide.high <= 1.0
    assert stats.clustered_mean([1.0, 0.0], ["a", "a"]).high == math.inf
