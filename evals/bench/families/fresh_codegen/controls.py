"""Wrong answers every fresh-code grader must fail, beyond the per-problem wrong implementations."""
from __future__ import annotations


def mutants(v) -> dict[str, str]:
    f = v.spec["file"]
    return {"empty-file": f": > {f}\n",
            "wrong-file-name": f"bash \"$TASK_DIR/solution/solve.sh\"\nmv {f} solution_{f}\n",
            "extra-files": f"bash \"$TASK_DIR/solution/solve.sh\"\ncp {f} copy_{f}\n"}
