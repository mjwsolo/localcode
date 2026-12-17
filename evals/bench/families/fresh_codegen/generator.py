"""Seeded fresh-code variants. One slot per problem and language."""
from __future__ import annotations

from .. import Variant, rng_for
from .problems import PROBLEMS

SLOTS = [("py", "rle"), ("py", "intervals"), ("py", "semver"), ("py", "calc"), ("py", "ini"),
         ("js", "rle"), ("js", "intervals"), ("js", "semver"), ("js", "wordwrap")]
ERROR = {"py": "raising ValueError", "js": "throwing an Error"}
INSTRUCTION = "{spec}\n\nCreate only {file} in the project root; do not add other files."


def heredoc(path: str, body: str) -> str:
    return f"cat > {path} <<'LOCALCODE_BENCH_EOF'\n{body.strip()}\nLOCALCODE_BENCH_EOF\n"


def variants(seed: str) -> list[Variant]:
    out = []
    for lang, name in SLOTS:
        make, tests, wrong = PROBLEMS[name]
        rng = rng_for(seed, "fresh_codegen", f"{lang}-{name}")
        p = make(rng)
        file = f"{name}.py" if lang == "py" else f"{name}.mjs"
        module = name if lang == "py" else file
        ref = p[lang]
        assert ref, f"{name} has no {lang} reference"
        bad = wrong(p["params"], lang)
        for k, src in bad.items():
            assert src != ref, f"{lang}-{name}: mutant {k} is identical to the reference"
        hidden_name = f"test_hidden_{name}.py" if lang == "py" else f"hidden_{name}.test.mjs"
        spec_text = p["spec"].format(file=file, error=ERROR[lang])
        out.append(Variant(
            family="fresh_codegen", slot=f"{lang}-{name}", lang=lang,
            turns=[INSTRUCTION.format(spec=spec_text, file=file)],
            workspace={"README.md": "Scratch project for a new module.\n"},
            oracle=heredoc(file, ref),
            mutants={f"wrong-{k}": heredoc(file, src) for k, src in bad.items()},
            hidden={hidden_name: tests(p["cases"], lang, module)},
            spec={"file": file, "allowed": [file, "tests/*", "test/*", "test_*.py", "*.test.mjs"], "prompt_spec": spec_text},
            quality="capability", component="model", budget_seconds=600,
            evidence="Same 5/9 pass rate across three configurations while decode ranged 67.3-91.4 tok/s.",
            tags=["codegen", lang]))
    return out
