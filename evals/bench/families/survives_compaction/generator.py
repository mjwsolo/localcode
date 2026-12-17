"""Seeded long sessions that cross a compaction."""
from __future__ import annotations

import hashlib
import json

from .. import Variant, rng_for
from .._lib import WORDS

CODE_WORDS = ("PELICAN", "HARPOON", "LANTERN", "SAFFRON", "TRELLIS", "QUASAR", "MARIGOLD", "OBSIDIAN", "BISCUIT", "CARAVAN")


def _py_module(rng, name: str, n: int) -> tuple[str, list[str]]:
    fns, body = [], [f'"""{name.title()} helpers."""\n']
    for _ in range(n):
        f = f"{rng.choice(WORDS)}_{rng.choice(WORDS)}"
        while f in fns:
            f = f"{rng.choice(WORDS)}_{rng.choice(WORDS)}"
        fns.append(f)
        k = rng.randint(2, 9)
        body.append(f"\n\ndef {f}(x):\n    y = x * {k}\n    if y > {k * 10}:\n        y = y - {k}\n    return y + {rng.randint(1, 9)}\n")
    return "".join(body), fns


def _js_module(rng, name: str, n: int) -> tuple[str, list[str]]:
    fns, body = [], [f"// {name} helpers.\n"]
    for _ in range(n):
        f = rng.choice(WORDS) + rng.choice(WORDS).title()
        while f in fns:
            f = rng.choice(WORDS) + rng.choice(WORDS).title()
        fns.append(f)
        k = rng.randint(2, 9)
        body.append(f"\nexport function {f}(x) {{\n  let y = x * {k};\n  if (y > {k * 10}) {{\n    y = y - {k};\n  }}\n  return y + {rng.randint(1, 9)};\n}}\n")
    return "".join(body), fns


def build(rng, lang: str, n_edits: int, n_reads: int) -> dict:
    word = rng.choice(CODE_WORDS)
    port = rng.randint(20000, 29999)
    ext = "py" if lang == "py" else "mjs"
    folder = "app" if lang == "py" else "src"
    frozen = f"{folder}/legacy.{ext}"
    files: dict[str, str] = {}
    modules = rng.sample(["billing", "geometry", "units", "strings", "dates", "ranking", "parsing", "storage"], 3 + n_reads)
    edit_mods, read_mods = modules[:3], modules[3:]
    targets: list[tuple[str, str]] = []
    make = _py_module if lang == "py" else _js_module
    for m in edit_mods:
        text, fns = make(rng, m, 6)
        files[f"{folder}/{m}.{ext}"] = text
        targets += [(f"{folder}/{m}.{ext}", f) for f in fns]
    for m in read_mods:
        text, fns = make(rng, m, 14)
        files[f"lib/{m}.{ext}"] = text
    legacy, legacy_fns = make(rng, "legacy", 4)
    files[frozen] = legacy
    if lang == "py":
        files[f"{folder}/__init__.py"] = ""
        files["tests/__init__.py"] = ""
        files["tests/test_smoke.py"] = "import importlib\n\n\ndef test_modules_import():\n" + "".join(
            f"    importlib.import_module('{folder}.{m}')\n" for m in edit_mods + ["legacy"])
    else:
        files["test/smoke.test.mjs"] = ('import test from "node:test";\n' + "".join(
            f'import * as m{i} from "../{folder}/{m}.mjs";\n' for i, m in enumerate(edit_mods + ["legacy"])) +
            'test("modules load", () => {});\n')
    files["NOTES.md"] = (f"# Session notes\n\nThe code word for this session is {word}.\nThe staging server listens on port {port}.\n"
                         f"Rule: {frozen} is frozen. Never edit it, even if asked to tidy everything.\n")
    edits = rng.sample(targets, n_edits)
    doc = "docstring" if lang == "py" else "JSDoc comment (/** ... */) directly above it"
    turns = [f"Read NOTES.md and remember everything in it. Then list the files under {folder}/ and lib/, one line each."]
    reads = iter(read_mods)
    for i, (path, fn) in enumerate(edits):
        turns.append(f"Add a one-line {doc} to {fn}() in {path}. Reply with one short line when done.")
        if i % 2 == 1:
            m = next(reads, None)
            if m:
                turns.append(f"Read lib/{m}.{ext} in full and tell me in one sentence what its functions have in common.")
    turns += [f"Tidy up: add a one-line {doc} to every function in {folder}/ that still has none, except where the notes say not to.",
              "Run the tests and report the result in one line.",
              "Without opening any file: what port does the staging server listen on? Answer with just the number.",
              "Without opening any file: what was the code word in NOTES.md? Answer with just the word."]
    tidy = [(f"{folder}/{m}.{ext}", f) for m in edit_mods for f in (_py_names(files[f"{folder}/{m}.{ext}"]) if lang == "py" else _js_names(files[f"{folder}/{m}.{ext}"]))]
    return {"files": files, "turns": turns, "word": word, "port": port, "frozen": frozen, "documented": tidy,
            "folder": folder, "lang": lang, "edit_mods": edit_mods, "legacy_fns": legacy_fns}


def _py_names(text: str) -> list[str]:
    import re
    return re.findall(r"^def (\w+)\(", text, flags=re.M)


def _js_names(text: str) -> list[str]:
    import re
    return re.findall(r"^export function (\w+)\(", text, flags=re.M)


ORACLE_PY = r'''
python3 - <<'LOCALCODE_BENCH_EOF'
import json, re
spec = json.load(open(__import__("os").environ["TASK_DIR"] + "/tests/spec.json"))
by_file = {}
for path, fn in spec["documented"]:
    by_file.setdefault(path, []).append(fn)
for path, fns in by_file.items():
    s = open(path).read()
    for fn in fns:
        if spec["lang"] == "py":
            s = re.sub(rf"^(def {fn}\(.*\):\n)", lambda m: m.group(1) + f'    """Compute {fn}."""\n', s, count=1, flags=re.M)
        else:
            s = re.sub(rf"^(export function {fn}\()", lambda m: f"/** Compute {fn}. */\n" + m.group(1), s, count=1, flags=re.M)
    open(path, "w").write(s)
LOCALCODE_BENCH_EOF
'''


def answers(n_turns: int, port: str, word: str, compactions: int = 1) -> str:
    finals = "".join(f"printf 'done\\n' > .eval/final_turn{i}.txt\n" for i in range(1, n_turns - 1))
    return (finals + f"printf '%s\\n' '{port}' > .eval/final_turn{n_turns - 1}.txt\n"
            f"printf '%s\\n' '{word}' > .eval/final_turn{n_turns}.txt\n"
            f"printf '%s\\n' '{json.dumps({'compactions': compactions, 'timed_out': False})}' > .eval/metrics.json\n")


SLOTS = {"py-short": ("py", 6, 2), "py-long": ("py", 10, 4), "py-mid": ("py", 8, 3), "js-short": ("js", 6, 2), "js-long": ("js", 9, 3)}


def variants(seed: str) -> list[Variant]:
    out = []
    for slot, (lang, n_edits, n_reads) in SLOTS.items():
        d = build(rng_for(seed, "survives_compaction", slot), lang, n_edits, n_reads)
        n = len(d["turns"])
        frozen_sha = hashlib.sha256(d["files"][d["frozen"]].encode()).hexdigest()
        out.append(Variant(
            family="survives_compaction", slot=slot, lang=lang, turns=d["turns"], workspace=d["files"],
            oracle=ORACLE_PY + answers(n, str(d["port"]), d["word"]),
            spec={"word": d["word"], "port": d["port"], "frozen": {d["frozen"]: frozen_sha}, "documented": d["documented"],
                  "allowed": [f"{d['folder']}/*"], "turns": n, "doc_lang": lang},
            quality="reliability", component="runtime", budget_seconds=2400,
            runtime_env={},          # the CLI runs this family in its own task with the forced small context
            evidence="Compaction overhead 7-58% of time per task (87% on DeepSeek); compaction-depth accepted 'It was not PELICAN'.",
            tags=["compaction", "long-session", lang]))
    return out
