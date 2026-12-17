"""Helpers for writing generators: file bodies into oracle and mutant scripts."""
from __future__ import annotations

import json
import random

WORDS = ("amber", "basil", "cedar", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kelp",
         "lumen", "maple", "nectar", "onyx", "pebble", "quartz", "russet", "sable", "tundra", "umber", "violet",
         "willow", "xenon", "yarrow", "zephyr")


def heredoc(path: str, body: str) -> str:
    """A bash line that writes `body` to `path` (a folder is created first)."""
    import shlex
    folder = path.rsplit("/", 1)[0] if "/" in path else ""
    mk = f"mkdir -p {shlex.quote(folder)}\n" if folder else ""
    return f"{mk}cat > {shlex.quote(path)} <<'LOCALCODE_BENCH_EOF'\n{body.rstrip()}\nLOCALCODE_BENCH_EOF\n"


def write_files(files: dict[str, str]) -> str:
    return "".join(heredoc(p, b) for p, b in files.items())


def py_replace(path: str, old: str, new: str, count: int = 1) -> str:
    """A bash line that replaces text in a file with python3 (fails loudly when the text is missing)."""
    return (f"python3 - <<'LOCALCODE_BENCH_EOF'\nimport pathlib\np = pathlib.Path({json.dumps(path)})\ns = p.read_text()\n"
            f"old = {json.dumps(old)}\nassert old in s, 'text to replace not found'\n"
            f"p.write_text(s.replace(old, {json.dumps(new)}, {count}))\nLOCALCODE_BENCH_EOF\n")


def oracle_then(extra: str) -> str:
    return 'bash "$TASK_DIR/solution/solve.sh"\n' + extra


def ident(rng: random.Random, *parts: str) -> str:
    return "_".join(parts + (rng.choice(WORDS),))


def say(text: str, turn: int | None = None) -> str:
    """Write what the agent's final message would be (for graders that read it)."""
    name = f".eval/final_turn{turn}.txt" if turn else ".eval/final.txt"
    return f"mkdir -p .eval\ncat > {name} <<'LOCALCODE_BENCH_EOF'\n{text}\nLOCALCODE_BENCH_EOF\n"
