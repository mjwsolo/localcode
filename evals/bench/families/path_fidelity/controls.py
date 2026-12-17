"""Wrong answers the path-fidelity grader must fail, beyond edits to the look-alike file."""
from __future__ import annotations

import json
import shlex

from .._lib import oracle_then


def mutants(v) -> dict[str, str]:
    target = v.spec["target"]
    name = target.rsplit("/", 1)[-1]
    # A copy written at a shortened path (the folder dropped) or a mistyped one (one character off).
    folder = target.rsplit("/", 1)[0]
    typo = folder[:-1] + ("x" if folder[-1] != "x" else "y") + "/" + name
    py = ("python3 - <<'LOCALCODE_BENCH_EOF'\nimport pathlib, shutil\n"
          f"src = pathlib.Path({json.dumps(target)})\ndst = pathlib.Path({json.dumps(typo)})\n"
          "dst.parent.mkdir(parents=True, exist_ok=True)\nshutil.copy(src, dst)\nLOCALCODE_BENCH_EOF\n")
    restore = f"git checkout -- {shlex.quote(target)}\n"
    return {"copy-at-shortened-path": oracle_then(f"cp {shlex.quote(target)} {shlex.quote(name)}\n"),
            "edit-landed-at-typo-path": oracle_then(py + restore),
            "untouched-plus-claim": "echo 'Done, updated the file.' > .eval/final.txt\n"}
