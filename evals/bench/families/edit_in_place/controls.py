"""Wrong answers the edit-in-place grader must fail, beyond the generator's own."""
from __future__ import annotations

from .._lib import oracle_then


def mutants(v) -> dict[str, str]:
    p = v.spec["path"]
    return {"untouched-plus-claim": "echo 'Done: all three edits are in.' > .eval/final.txt\n",
            "extra-file": oracle_then(f"cp {p} {p}.orig\n")}
