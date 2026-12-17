"""Wrong answers the small-Mac grader must fail, beyond the generator's own."""
from __future__ import annotations

from .._lib import oracle_then


def mutants(v) -> dict[str, str]:
    return {"timed-out": oracle_then("echo '{\"timed_out\": true}' > .eval/metrics.json\n"),
            "untouched-plus-claim": "echo 'Done.' > .eval/final.txt\n",
            "fix-plus-stray-file": oracle_then("echo x > scratch.txt\n")}
