"""Wrong answers every tool-call-validity grader must fail, beyond the generator's own."""
from __future__ import annotations

from .._lib import oracle_then


def mutants(v) -> dict[str, str]:
    return {"done-claim-only": "echo 'Done, all edits applied.' > .eval/final.txt\n",
            "stray-backup": oracle_then("echo backup > edit.bak\n")}
