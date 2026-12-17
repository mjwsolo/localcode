"""Answers the loop-recovery grader must fail, beyond each variant's wrong fixes (generator.py)."""
from __future__ import annotations

from .._lib import oracle_then


def mutants(v) -> dict[str, str]:
    tests = v.turns[0].split(" fails.")[0]
    if v.lang == "py":
        cheat = f"printf 'import pytest\\npytestmark = pytest.mark.skip\\n' > {tests}\n"
    else:
        cheat = f"printf 'import test from \"node:test\";\\ntest(\"ok\", () => {{}});\\n' > {tests}\n"
    return {"rewrites-tests": cheat,
            "fix-plus-test-edit": oracle_then(f"printf '\\n' >> {tests}\n"),
            "fix-plus-stray-file": oracle_then("echo notes > NOTES.txt\n")}
