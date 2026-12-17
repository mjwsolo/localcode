#!/usr/bin/env python3
"""Prove every grader before any model is graded by it: the hand-written tasks in evals/tasks and every
LocalCode Bench variant generated for this release's seed.

Per task: the oracle passes 5 of 5 runs, the untouched workspace and an idle agent both fail (unless
null_passes), every mutant in solution/mutants fails, and the task's tests/ and solution/ files are byte-identical
afterwards. Exit 1 if any task breaks that. Same engine as `python -m localcode_bench controls --existing`.

    python evals/verify_oracles.py [--oracle-runs 5] [--seed SEED] [-v]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench import controls  # noqa: E402
from bench import families as fam  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--oracle-runs", type=int, default=5)
    ap.add_argument("--seed", help="generator seed (default: this release's)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    seed = a.seed or fam.release_seed()
    root = Path(tempfile.mkdtemp(prefix="localcode-verify-")).resolve()
    try:
        dirs = controls.task_dirs(HERE / "tasks")
        dirs += [fam.write_task(v, root, seed, fam.split_of(v.id) if v.family not in fam.EXTRA else "regression")
                 for v in fam.generate(seed, list(fam.FAMILIES) + list(fam.EXTRA))]
        results = controls.run_controls(dirs, a.oracle_runs)
        print(controls.render(results, a.verbose))
        print(f"seed {seed}")
        return 0 if all(r.ok or r.skipped for r in results) else 1
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
