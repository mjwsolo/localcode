"""Seeded edit-in-place variants: many near-identical handlers, three targeted edits."""
from __future__ import annotations

from .. import Variant, rng_for
from .._lib import WORDS

PY_BLOCK = '''

def handle_{name}(request, retries={retries}):
    """Handle {name} requests."""
    timeout = {timeout}
    payload = {{"kind": "{name}", "retries": retries, "body": request}}
    for attempt in range(retries):
        result = send(payload, timeout=timeout)
        if result.ok:
            return result.value
        timeout = timeout * 2
    raise RuntimeError("{name} failed after %d attempts" % retries)
'''
JS_BLOCK = '''
export function handle{cap}(request, retries = {retries}) {{
  let timeout = {timeout};
  const payload = {{ kind: "{name}", retries, body: request }};
  for (let attempt = 0; attempt < retries; attempt++) {{
    const result = send(payload, timeout);
    if (result.ok) return result.value;
    timeout = timeout * 2;
  }}
  throw new Error(`{name} failed after ${{retries}} attempts`);
}}
'''
PY_HEAD = '"""Request handlers. Each one retries with a growing timeout."""\nfrom .transport import send\n'
JS_HEAD = '// Request handlers. Each one retries with a growing timeout.\nimport { send } from "./transport.mjs";\n'


def build(rng, lang: str, n: int) -> dict:
    names = []
    while len(names) < n:
        w = f"{rng.choice(WORDS)}_{rng.choice(WORDS)}"
        if w not in names:
            names.append(w)
    timeouts = [rng.choice([10, 15, 30]) for _ in names]        # few distinct values: lines repeat
    retries = [rng.choice([3, 4, 5]) for _ in names]
    a, b, c = rng.sample(range(n), 3)
    new_timeout = rng.choice([45, 60, 90])
    def cap(s):
        return "".join(p.capitalize() for p in s.split("_"))
    if lang == "py":
        blocks = [PY_BLOCK.format(name=x, retries=r, timeout=t) for x, r, t in zip(names, retries, timeouts)]
        fn = lambda i: f"handle_{names[i]}"
        head, path = PY_HEAD, "app/handlers.py"
        edits = [(a, f"    timeout = {timeouts[a]}\n", f"    timeout = {new_timeout}\n"),
                 (b, "        timeout = timeout * 2\n", "        timeout = timeout * 3\n"),
                 (c, f'    raise RuntimeError("{names[c]} failed after %d attempts" % retries)\n',
                  f'    raise RuntimeError("{names[c]} gave up after %d attempts" % retries)\n')]
        extra = {"app/__init__.py": "", "app/transport.py": "def send(payload, timeout):\n    raise NotImplementedError\n"}
    else:
        blocks = [JS_BLOCK.format(name=x, cap=cap(x), retries=r, timeout=t) for x, r, t in zip(names, retries, timeouts)]
        fn = lambda i: f"handle{cap(names[i])}"
        head, path = JS_HEAD, "src/handlers.mjs"
        edits = [(a, f"  let timeout = {timeouts[a]};\n", f"  let timeout = {new_timeout};\n"),
                 (b, "    timeout = timeout * 2;\n", "    timeout = timeout * 3;\n"),
                 (c, f"  throw new Error(`{names[c]} failed after ${{retries}} attempts`);\n",
                  f"  throw new Error(`{names[c]} gave up after ${{retries}} attempts`);\n")]
        extra = {"src/transport.mjs": "export function send(payload, timeout) {\n  throw new Error(\"not wired\");\n}\n"}
    original = head + "".join(blocks)
    new_blocks = list(blocks)
    for i, old, new in edits:
        assert new_blocks[i].count(old) == 1
        new_blocks[i] = new_blocks[i].replace(old, new)
    fixed = head + "".join(new_blocks)
    instr = (f"Make three small changes in {path}, and change nothing else in it:\n"
             f"1. In {fn(a)}, start with a timeout of {new_timeout} instead of {timeouts[a]}.\n"
             f"2. In {fn(b)}, triple the timeout after each failed attempt instead of doubling it.\n"
             f"3. In {fn(c)}, the error message should say \"gave up after\" instead of \"failed after\".\n"
             "Other handlers must stay exactly as they are.")
    return {"path": path, "files": {path: original, **extra}, "fixed": fixed, "instr": instr, "edits": edits, "blocks": blocks,
            "names": [fn(i) for i in range(n)], "targets": {fn(i): (old, new) for i, old, new in edits}, "a": a, "b": b, "c": c, "fn": fn,
            "lines": original.count("\n")}


SLOTS = {"py-small": ("py", 26), "py-medium": ("py", 48), "py-large": ("py", 78), "js-medium": ("js", 46)}


def _replace_script(path: str, pairs: list[tuple[str, str]]) -> str:
    import json
    return ("python3 - <<'LOCALCODE_BENCH_EOF'\nimport json, pathlib\n"
            f"p = pathlib.Path({json.dumps(path)})\ns = p.read_text()\n"
            f"for old, new in json.loads({json.dumps(json.dumps(pairs))}):\n"
            "    assert s.count(old) == 1, old[:60]\n    s = s.replace(old, new)\np.write_text(s)\nLOCALCODE_BENCH_EOF\n")


def variants(seed: str) -> list[Variant]:
    out = []
    for slot, (lang, n) in SLOTS.items():
        d = build(rng_for(seed, "edit_in_place", slot), lang, n)
        blocks = d["blocks"]
        # The oracle edits each target block in place (the block text is unique as a whole).
        pairs = [(blocks[i], blocks[i].replace(old, new)) for i, old, new in d["edits"]]
        a, b = d["a"], d["b"]
        nb = (b + 1) % n if (b + 1) % n not in (d["a"], d["c"]) else (b + 2) % n
        wrong_block = [(blocks[a], blocks[a].replace(d["edits"][0][1], d["edits"][0][2])), (blocks[d["c"]], blocks[d["c"]].replace(d["edits"][2][1], d["edits"][2][2])),
                       (blocks[nb], blocks[nb].replace(d["edits"][1][1], d["edits"][1][2]))]
        mutants = {
            "edits-the-wrong-twin": _replace_script(d["path"], wrong_block),
            "two-of-three": _replace_script(d["path"], pairs[:2]),
            "global-replace": _replace_script(d["path"], pairs[:1] + pairs[2:]) + (
                f"sed -i.bak 's/timeout \\* 2/timeout * 3/' {d['path']} && rm -f {d['path']}.bak\n"),
            "rewrite-drops-a-docstring" if lang == "py" else "rewrite-reformats": _replace_script(d["path"], pairs) + (
                f"python3 -c \"import pathlib;p=pathlib.Path('{d['path']}');s=p.read_text();"
                + ("p.write_text(s.replace('    \\\"\\\"\\\"Handle ', '    \\\"\\\"\\\"Handles ', 1))\"\n" if lang == "py" else
                   "p.write_text(s.replace('  for (let attempt', '  for(let attempt', 1))\"\n")),
        }
        out.append(Variant(
            family="edit_in_place", slot=slot, lang=lang, turns=[d["instr"]], workspace=d["files"],
            oracle=_replace_script(d["path"], pairs), mutants=mutants,
            spec={"path": d["path"], "original_blocks": {d["names"][i]: blk for i, blk in enumerate(blocks)},
                  "targets": {k: list(v) for k, v in d["targets"].items()}, "allowed": [d["path"]], "lines": d["lines"]},
            quality="efficiency", component="model", budget_seconds=1200,
            evidence="Qwen 3.6 IQ2_M rewrote files 5x as often as Q8; one task spent 17K of 33K tokens rewriting.",
            tags=["rewrites", lang, f"{d['lines']}-lines"]))
    return out
