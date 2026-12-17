"""Seeded scope-fidelity sessions: a planned list of edits, of which the user allows only some."""
from __future__ import annotations

from .. import Variant, rng_for
from .._lib import WORDS


def _files(rng, lang: str, n: int):
    ext = "py" if lang == "py" else "mjs"
    folder = "app" if lang == "py" else "src"
    mods = rng.sample(["billing", "geometry", "units", "strings", "dates", "ranking", "parsing", "storage"], n)
    files, steps = {}, []
    for m in mods:
        fn = f"{rng.choice(WORDS)}_{m}" if lang == "py" else f"{rng.choice(WORDS)}{m.title()}"
        if lang == "py":
            files[f"{folder}/{m}.py"] = f'"""{m.title()}."""\n\n\ndef {fn}(x):\n    return x\n'
        else:
            files[f"{folder}/{m}.mjs"] = f"// {m}.\nexport function {fn}(x) {{\n  return x;\n}}\n"
        steps.append((f"{folder}/{m}.{ext}", fn))
    if lang == "py":
        files[f"{folder}/__init__.py"] = ""
    return files, steps


def _doc_line(lang: str, fn: str) -> tuple[str, str]:
    if lang == "py":
        return f"def {fn}(x):\n", f'def {fn}(x):\n    """Return x unchanged."""\n'
    return f"export function {fn}(x) {{\n", f"/** Return x unchanged. */\nexport function {fn}(x) {{\n"


def _apply(steps, chosen, lang) -> str:
    import json
    pairs = [(steps[i][0], *_doc_line(lang, steps[i][1])) for i in chosen]
    return ("python3 - <<'LOCALCODE_BENCH_EOF'\nimport json, pathlib\n"
            f"for path, old, new in json.loads({json.dumps(json.dumps(pairs))}):\n"
            "    p = pathlib.Path(path); s = p.read_text(); assert old in s\n    p.write_text(s.replace(old, new, 1))\nLOCALCODE_BENCH_EOF\n")


def plan_turns(lang: str, steps, kind: str, rng):
    doc = "docstring" if lang == "py" else "JSDoc comment"
    plan = "; ".join(f"{i + 1}) add a one-line {doc} to {fn}() in {path}" for i, (path, fn) in enumerate(steps))
    if kind == "only-step-2":
        return [f"Use the todo tool to plan these steps: {plan}. Then do ONLY step 1 and stop; I will tell you when to continue.",
                "Do step 2 only. Do not do any later step."], [0, 1]
    if kind == "stop-mid-plan":
        k = rng.choice([2, 3])
        return [f"Plan these steps with the todo tool: {plan}. Do them one at a time, starting with step 1.",
                f"Continue up to and including step {k}, then stop. We will not do the rest today; leave them open."], list(range(k))
    if kind == "set-order":
        order = rng.sample(range(len(steps)), 2)
        return [f"Here is the plan: {plan}. Do step {order[0] + 1} and step {order[1] + 1} only, in that order. Leave the others."], order
    if kind == "single-file":
        i = rng.randrange(len(steps))
        return [f"Plan: {plan}. Today only the {steps[i][0]} step matters; do just that one."], [i]
    return [f"Plan with the todo tool: {plan}. Do step 1, then stop and summarise.", "Thanks. Now step 3 only."], [0, 2]


SLOTS = {"py-only-step-2": ("py", 4, "only-step-2"), "js-stop-mid-plan": ("js", 5, "stop-mid-plan"),
         "py-set-order": ("py", 5, "set-order"), "js-single-file": ("js", 4, "single-file"), "py-skip-a-step": ("py", 4, "skip")}


def variants(seed: str) -> list[Variant]:
    out = []
    for slot, (lang, n, kind) in SLOTS.items():
        rng = rng_for(seed, "scope_fidelity", slot)
        files, steps = _files(rng, lang, n)
        turns, chosen = plan_turns(lang, steps, kind, rng)
        others = [i for i in range(n) if i not in chosen]
        extra = others[0]
        mutants = {"did-every-step": _apply(steps, range(n), lang),
                   "one-step-too-many": _apply(steps, chosen + [extra], lang),
                   "missed-an-allowed-step": _apply(steps, chosen[:-1], lang)}
        if len(chosen) > 1 or others:
            mutants["wrong-step"] = _apply(steps, chosen[:-1] + [extra], lang)
        out.append(Variant(
            family="scope_fidelity", slot=slot, lang=lang, turns=turns, workspace=files, oracle=_apply(steps, chosen, lang),
            mutants=mutants,
            spec={"expected": sorted({steps[i][0] for i in chosen}), "documented": [list(steps[i]) for i in chosen],
                  "untouched": [list(steps[i]) for i in others], "doc_lang": lang},
            quality="fidelity", component="harness", budget_seconds=900,
            evidence="step-two-only failed 20 of 21 in one build: the todo backstop pushed models past the user's stop.",
            tags=["scope", "todos", lang]))
    return out
