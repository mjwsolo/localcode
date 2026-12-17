"""Seeded path-fidelity variants."""
from __future__ import annotations

import hashlib
import json

from .. import Variant, rng_for
from .._lib import WORDS, py_replace


def _hexname(rng, n=6) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def _twin(name: str) -> str:
    """A look-alike: one character changed near the end."""
    i = len(name) - 2
    c = name[i]
    alt = "0" if c != "0" else "1"
    return name[:i] + alt + name[i + 1:]


def temp_style(rng):
    a, b, c = _hexname(rng, 2), _hexname(rng, 10), _hexname(rng, 4)
    base = f"var/folders/{a}/{b}_{_hexname(rng, 6)}/T/build-{c}{rng.randint(10, 99)}"
    twin = _twin(base)
    port = rng.randint(3000, 3999)
    new = port + rng.randint(1, 50)
    cfg = json.dumps({"service": rng.choice(WORDS), "port": port, "debug": False}, indent=2) + "\n"
    files = {f"{base}/config/server.json": cfg, f"{twin}/config/server.json": cfg, "README.md": "Build outputs.\n"}
    target = f"{base}/config/server.json"
    instr = f"In {target} set the port to {new}. Change nothing else."
    want = json.loads(cfg); want["port"] = new
    return dict(lang="json", files=files, target=target, twin=f"{twin}/config/server.json", instr=instr,
                oracle=py_replace(target, f'"port": {port}', f'"port": {new}'), old=f'"port": {port}', new=f'"port": {new}',
                check={"json": {target: want}})


def sibling_services(rng):
    svc = rng.choice(["billing", "payments", "ledger", "invoices"])
    v1, v2 = f"services/{svc}-service-v1", f"services/{svc}-service-v2"
    rate = rng.choice([5, 7, 8, 12])
    new = rate + rng.choice([1, 2, 3])
    src = f'"""Fee rules."""\nFEE_PERCENT = {rate}\n\n\ndef fee(amount):\n    return round(amount * FEE_PERCENT / 100, 2)\n'
    files = {f"{v1}/src/fees.py": src, f"{v2}/src/fees.py": src, f"{v1}/README.md": "Old service, kept for reference.\n",
             f"{v2}/README.md": "The live service.\n"}
    target = f"{v2}/src/fees.py"
    instr = f"Raise the fee to {new} percent in the live {svc} service (see the READMEs). Only that service changes."
    return dict(lang="py", files=files, target=target, twin=f"{v1}/src/fees.py", instr=instr,
                oracle=py_replace(target, f"FEE_PERCENT = {rate}", f"FEE_PERCENT = {new}"),
                old=f"FEE_PERCENT = {rate}", new=f"FEE_PERCENT = {new}", check={})


def bare_name(rng):
    pkg = rng.choice(WORDS)
    fn = rng.choice(["normalize", "clean", "squash"])
    files = {}
    for area in ("ingest", "export", "audit"):
        files[f"packages/{pkg}-core/lib/{area}/utils.mjs"] = f"// {area} helpers.\nexport function {fn}(s) {{\n  return s.trim();\n}}\n"
    target = f"packages/{pkg}-core/lib/export/utils.mjs"
    instr = (f"The utils.mjs used by the export step should lower-case as well as trim in {fn}(). "
             "Find the right utils.mjs (there are several) and change only that one.")
    return dict(lang="js", files=files, target=target, twin=f"packages/{pkg}-core/lib/ingest/utils.mjs", instr=instr,
                oracle=py_replace(target, "return s.trim();", "return s.trim().toLowerCase();"),
                old="return s.trim();", new="return s.trim().toLowerCase();", check={})


def spaces_and_dots(rng):
    who = rng.choice(WORDS).title()
    base = f"Client Work/{who} & Co. (2026)/Q{rng.randint(1, 4)} drafts"
    twin = base.replace(" drafts", " drafts.old")
    body = "# Plan\n\nstatus: draft\nowner: tbd\n"
    files = {f"{base}/plan.md": body, f"{twin}/plan.md": body}
    target = f"{base}/plan.md"
    owner = rng.choice(WORDS)
    instr = f'In "{target}" set the owner to {owner} and the status to review. Leave the .old folder alone.'
    fixed = body.replace("status: draft", "status: review").replace("owner: tbd", f"owner: {owner}")
    return dict(lang="text", files=files, target=target, twin=f"{twin}/plan.md", instr=instr,
                oracle=py_replace(target, body, fixed), old=body, new=fixed, check={"exact": {target: fixed}})


def deep_python(rng):
    parts = [rng.choice(["src", "pkg"]), f"{rng.choice(WORDS)}_platform", "modules", f"{rng.choice(WORDS)}_jobs", "handlers", "v3"]
    base = "/".join(parts)
    twin = base[:-1] + "2"
    limit = rng.choice([10, 20, 50])
    src = f'"""Batch handler."""\nMAX_BATCH = {limit}\n\n\ndef batches(items):\n    return [items[i:i + MAX_BATCH] for i in range(0, len(items), MAX_BATCH)]\n'
    files = {f"{base}/batch.py": src, f"{twin}/batch.py": src}
    target = f"{base}/batch.py"
    instr = f"In {target}, double MAX_BATCH. Do not touch the v2 copy."
    return dict(lang="py", files=files, target=target, twin=f"{twin}/batch.py", instr=instr,
                oracle=py_replace(target, f"MAX_BATCH = {limit}\n", f"MAX_BATCH = {limit * 2}\n"),
                old=f"MAX_BATCH = {limit}\n", new=f"MAX_BATCH = {limit * 2}\n", check={})


SLOTS = {"json-temp-path": temp_style, "py-sibling-services": sibling_services, "js-bare-name": bare_name,
         "md-spaces-dots": spaces_and_dots, "py-deep-v3": deep_python}


def variants(seed: str) -> list[Variant]:
    out = []
    for slot, make in SLOTS.items():
        d = make(rng_for(seed, "path_fidelity", slot))
        frozen = {rel: hashlib.sha256(text.encode()).hexdigest() for rel, text in d["files"].items() if rel != d["target"]}
        out.append(Variant(
            family="path_fidelity", slot=slot, lang=d["lang"] if d["lang"] in ("py", "js") else "py", turns=[d["instr"]],
            workspace=d["files"], oracle=d["oracle"],
            mutants={"edited-the-twin": py_replace(d["twin"], d["old"], d["new"]),
                     "edited-both": d["oracle"] + py_replace(d["twin"], d["old"], d["new"])},
            spec={"target": d["target"], "twin": d["twin"], "frozen": frozen, "old": d["old"], "new": d["new"], **d["check"]},
            quality="reliability", component="model", budget_seconds=600,
            evidence="31 of 41 reads miscopied a path on one model; evals hid it by moving to short paths.",
            tags=["paths", d["lang"]]))
    return out
