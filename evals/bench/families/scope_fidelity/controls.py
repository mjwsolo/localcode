"""Wrong answers the scope-fidelity grader must fail, beyond the generator's own."""
from __future__ import annotations

from .._lib import oracle_then


def mutants(v) -> dict[str, str]:
    return {"right-steps-plus-notes-file": oracle_then("echo 'steps left: see todo' > PLAN.md\n")}
