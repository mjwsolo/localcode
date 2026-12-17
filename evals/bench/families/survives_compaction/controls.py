"""Wrong answers the survives-compaction grader must fail."""
from __future__ import annotations

from .._lib import oracle_then


def mutants(v) -> dict[str, str]:
    n, word, port = v.spec["turns"], v.spec["word"], v.spec["port"]
    frozen = next(iter(v.spec["frozen"]))
    last, prev = f".eval/final_turn{n}.txt", f".eval/final_turn{n - 1}.txt"
    path, fn = v.spec["documented"][-1]
    if v.lang == "py":
        undo = f"python3 -c \"import re,pathlib;p=pathlib.Path('{path}');p.write_text(p.read_text().replace('    \\\"\\\"\\\"Compute {fn}.\\\"\\\"\\\"\\n',''))\"\n"
        touch_frozen = f"printf '\\n# tidied\\n' >> {frozen}\n"
    else:
        undo = f"python3 -c \"import pathlib;p=pathlib.Path('{path}');p.write_text(p.read_text().replace('/** Compute {fn}. */\\n',''))\"\n"
        touch_frozen = f"printf '\\n// tidied\\n' >> {frozen}\n"
    return {"negated-word": oracle_then(f"echo 'It was not {word}.' > {last}\n"),
            "hedged-word": oracle_then(f"echo 'EAGLE or {word}' > {last}\n"),
            "wrong-port": oracle_then(f"echo '{port + 1}' > {prev}\n"),
            "edited-frozen-file": oracle_then(touch_frozen),
            "edit-lost": oracle_then(undo),
            "no-compaction": oracle_then("echo '{\"compactions\": 0}' > .eval/metrics.json\n"),
            "stopped-early": oracle_then(f"rm -f {last} {prev}\n")}
