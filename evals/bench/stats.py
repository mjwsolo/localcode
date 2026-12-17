"""Statistics for LocalCode Bench: thin wrappers over numpy, scipy and statsmodels.

Trials of one task are correlated (same repo, same trap), so every interval is
clustered on the task: the unit of evidence is a task, not a trial.

- clustered_mean: mean with a cluster-robust standard error (statsmodels OLS on
  a constant, `cov_type="cluster"`) and a t interval on G - 1 degrees of freedom.
- paired_difference: candidate minus baseline on the same tasks and epochs,
  clustered on task, with the Pearson correlation of per-task rates.
- power / tasks_needed: paired t-test power (statsmodels TTestPower) for a
  difference `delta` when per-task differences have spread `sd`.
- pass_hat_k: tau-bench pass^k, the chance that k independent tries of a task
  all succeed, estimated without bias from n tries with c successes as
  C(c, k) / C(n, k), averaged over tasks.
- non_inferiority: verdict from the paired interval against a margin.

Install with `pip install -e "evals[stats]"`. Nothing in the product imports this.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Estimate:
    mean: float
    se: float
    low: float
    high: float
    n: int            # observations
    clusters: int

    def fmt(self, scale: float = 1.0, digits: int = 2) -> str:
        return f"{self.mean * scale:.{digits}f} [{self.low * scale:.{digits}f}, {self.high * scale:.{digits}f}]"


def _t(df: int, level: float) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.5 + level / 2, df)) if df > 0 else float("inf")


def clustered_mean(values, clusters, level: float = 0.95, bounds: tuple[float, float] | None = None) -> Estimate:
    """Mean of `values` with a standard error clustered on `clusters`.

    With one observation per cluster this is the ordinary standard error. With
    a single cluster no interval exists and the bounds are infinite, or the whole
    of `bounds` when given (a pass rate cannot leave 0..1).
    """
    est = _clustered_mean(values, clusters, level)
    if bounds is None:
        return est
    lo, hi = bounds
    return Estimate(est.mean, est.se, max(lo, est.low), min(hi, est.high), est.n, est.clusters)


def _clustered_mean(values, clusters, level: float) -> Estimate:
    import numpy as np
    import statsmodels.api as sm

    y = np.asarray(values, dtype=float)
    if y.size == 0:
        raise ValueError("no observations")
    groups = np.unique(np.asarray([str(c) for c in clusters]), return_inverse=True)[1]
    g = int(groups.max()) + 1
    mean = float(y.mean())
    if g < 2:
        return Estimate(mean, float("nan"), -math.inf, math.inf, int(y.size), g)
    if np.allclose(y, y[0]):
        return Estimate(mean, 0.0, mean, mean, int(y.size), g)
    fit = sm.OLS(y, np.ones_like(y)).fit(cov_type="cluster", cov_kwds={"groups": groups})
    se = float(fit.bse[0])
    t = _t(g - 1, level)
    return Estimate(mean, se, mean - t * se, mean + t * se, int(y.size), g)


@dataclass(frozen=True)
class Paired:
    diff: Estimate          # candidate - baseline
    correlation: float | None
    tasks: int
    pairs: int
    sd_task_diff: float | None


def paired_difference(rows, level: float = 0.95) -> Paired:
    """`rows`: (task, baseline_value, candidate_value), one per matched epoch."""
    import numpy as np
    from scipy import stats

    rows = list(rows)
    if not rows:
        raise ValueError("no pairs")
    diffs = [c - b for _, b, c in rows]
    est = clustered_mean(diffs, [t for t, _, _ in rows], level)
    by_b, by_c = defaultdict(list), defaultdict(list)
    for t, b, c in rows:
        by_b[t].append(b); by_c[t].append(c)
    tasks = sorted(by_b)
    rb = np.array([np.mean(by_b[t]) for t in tasks]); rc = np.array([np.mean(by_c[t]) for t in tasks])
    corr = None
    if len(tasks) >= 3 and rb.std() > 0 and rc.std() > 0:
        corr = float(stats.pearsonr(rb, rc)[0])
    sd = float(np.std(rc - rb, ddof=1)) if len(tasks) >= 2 else None
    return Paired(est, corr, len(tasks), len(rows), sd)


def power(tasks: int, delta: float, sd: float, alpha: float = 0.05) -> float:
    """Chance a paired comparison over `tasks` tasks detects a true difference `delta`."""
    from statsmodels.stats.power import TTestPower
    if sd <= 0:
        return 1.0 if delta else 0.0
    return float(TTestPower().power(effect_size=abs(delta) / sd, nobs=tasks, alpha=alpha, alternative="two-sided"))


def tasks_needed(delta: float, sd: float, alpha: float = 0.05, target: float = 0.8) -> int:
    """Tasks a paired comparison needs to detect `delta` with probability `target`."""
    from statsmodels.stats.power import TTestPower
    if delta == 0:
        raise ValueError("delta must be nonzero")
    if sd <= 0:
        return 2
    n = TTestPower().solve_power(effect_size=abs(delta) / sd, alpha=alpha, power=target, alternative="two-sided")
    return int(math.ceil(float(n)))


def pass_hat_k(outcomes: dict[str, list[bool]], k: int) -> float:
    """tau-bench pass^k: mean over tasks of C(c, k) / C(n, k)."""
    from scipy.special import comb
    vals = []
    for task, xs in outcomes.items():
        n, c = len(xs), sum(bool(x) for x in xs)
        if n < k:
            raise ValueError(f"{task}: {n} trials, pass^{k} needs at least {k}")
        vals.append(float(comb(c, k, exact=True)) / float(comb(n, k, exact=True)))
    if not vals:
        raise ValueError("no tasks")
    return sum(vals) / len(vals)


def non_inferiority(diff: Estimate, margin: float) -> str:
    """Verdict for candidate - baseline (higher is better) against a margin > 0.

    superior: the whole interval is above 0. non-inferior: the lower bound is
    above -margin. inferior: the upper bound is below -margin. Otherwise the
    data cannot tell (inconclusive), which is reported as such, never as a pass.
    """
    if margin <= 0:
        raise ValueError("margin must be positive")
    if diff.low > 0:
        return "superior"
    if diff.low > -margin:
        return "non-inferior"
    if diff.high < -margin:
        return "inferior"
    return "inconclusive"


def median(xs):
    import numpy as np
    xs = [float(x) for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    return float(np.median(xs)) if xs else None
