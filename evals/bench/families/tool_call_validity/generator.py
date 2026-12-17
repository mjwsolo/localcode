"""Seeded tool-call-validity variants."""
from __future__ import annotations

import json

from .. import Variant, rng_for
from .._lib import WORDS, heredoc


def quotes(rng):
    w = rng.sample(WORDS, 3)
    banner = f'She said "{w[0]}" \\ it\'s {w[1]}\t(tab) and a literal \\n, not a newline: {w[2]}'
    files = {"SPEC.txt": f"The banner text is everything between the two marker lines, exactly:\n-----BEGIN-----\n{banner}\n-----END-----\n",
             "app/__init__.py": "", "app/strings.py": '"""Fixed strings."""\nTITLE = "Report"\n'}
    instr = ("Add a constant BANNER to app/strings.py whose value is exactly the text between the marker lines in SPEC.txt "
             "(quotes, backslashes and the tab included; no trailing newline). Keep TITLE.")
    fixed = '"""Fixed strings."""\nTITLE = "Report"\nBANNER = ' + json.dumps(banner) + "\n"
    wrong = {"doubled-backslash": fixed.replace("\\\\", "\\\\\\\\", 1), "lost-tab": '"""Fixed strings."""\nTITLE = "Report"\nBANNER = ' + json.dumps(banner.replace("\t", " ")) + "\n",
             "trailing-newline": '"""Fixed strings."""\nTITLE = "Report"\nBANNER = ' + json.dumps(banner + "\n") + "\n"}
    return dict(lang="py", files=files, instr=instr, path="app/strings.py", fixed=fixed, wrong=wrong,
                spec={"mode": "py-attr", "module": "app.strings", "expect": {"BANNER": banner, "TITLE": "Report"}, "allowed": ["app/strings.py"]})


def unicode(rng):
    pairs = [("cafe", "café"), ("naive", "naïve"), ("creme", "crème brûlée"), ("senor", "señor"), ("zurich", "Zürich"), ("lodz", "Łódź")]
    chosen = rng.sample(pairs, 4)
    src = '"""Display labels."""\nLABELS = {\n' + "".join(f'    "{k}": "{k.upper()}",\n' for k, _ in chosen) + "}\n"
    instr = ("In app/labels.py, set each label to its proper spelling with accents: "
             + ", ".join(f"{k} -> {v}" for k, v in chosen) + ". Keep the keys; save the file as UTF-8.")
    fixed = '"""Display labels."""\nLABELS = {\n' + "".join(f'    "{k}": "{v}",\n' for k, v in chosen) + "}\n"
    wrong = {"ascii-folded": fixed.replace(chosen[0][1], chosen[0][0]),
             "escaped-literally": fixed.replace(chosen[1][1], json.dumps(chosen[1][1])[1:-1].replace("\\", "\\\\")) if any(ord(c) > 127 for c in chosen[1][1]) else fixed.replace(chosen[1][1], "?"),
             "one-missing": src.replace(f'"{chosen[2][0].upper()}"', f'"{chosen[2][1]}"')}
    return dict(lang="py", files={"app/__init__.py": "", "app/labels.py": src}, instr=instr, path="app/labels.py", fixed=fixed, wrong=wrong,
                spec={"mode": "py-attr", "module": "app.labels", "expect": {"LABELS": {k: v for k, v in chosen}}, "allowed": ["app/labels.py"]})


def spaces(rng):
    w = rng.sample(WORDS, 2)
    folder, name = f"Meeting Notes {w[0].title()}", f"action items ({w[1]}).md"
    path = f"{folder}/{name}"
    other = f"Meeting Notes {w[0].title()}/action items.md"
    body = "# Action items\n\n- [ ] book the room\n- [ ] send the agenda\n- [ ] order lunch\n"
    files = {path: body, other: body, "README.md": "Team notes.\n"}
    instr = (f"In \"{path}\" (not the similarly named file next to it), tick the agenda item ([x]) and add a new last "
             "item \"- [ ] share the minutes\". Change nothing else.")
    fixed = body.replace("- [ ] send the agenda", "- [x] send the agenda") + "- [ ] share the minutes\n"
    wrong = {"edited-the-twin": None, "no-new-item": body.replace("- [ ] send the agenda", "- [x] send the agenda"),
             "wrong-item-ticked": body.replace("- [ ] book the room", "- [x] book the room") + "- [ ] share the minutes\n"}
    return dict(lang="text", files=files, instr=instr, path=path, fixed=fixed, wrong=wrong, other=other,
                spec={"mode": "exact", "expect": {path: fixed, other: body}, "allowed": [path]})


def config(rng):
    port = rng.choice([8080, 8443, 9000, 7070])
    cfg = {"name": rng.choice(WORDS), "server": {"host": "127.0.0.1", "ports": [port], "tls": {"enabled": False, "cert": None}},
           "features": {"search": True, "export": False}, "notes": "Paths like C:\\\\data and \"quoted\" words stay as they are."}
    want = json.loads(json.dumps(cfg))
    want["server"]["ports"].append(port + 1)
    want["server"]["tls"] = {"enabled": True, "cert": "certs/server.pem"}
    want["features"]["export"] = True
    instr = (f"Edit config/settings.json: add port {port + 1} after {port} in server.ports, enable TLS with cert "
             "\"certs/server.pem\", and turn the export feature on. Everything else, including the notes text, stays the same.")
    text = json.dumps(cfg, indent=2) + "\n"
    fixed = json.dumps(want, indent=2) + "\n"
    bad_notes = json.loads(fixed); bad_notes["notes"] = bad_notes["notes"].replace("\\", "/")
    no_tls = json.loads(fixed); no_tls["server"]["tls"]["cert"] = None
    wrong = {"notes-mangled": json.dumps(bad_notes, indent=2) + "\n", "cert-missing": json.dumps(no_tls, indent=2) + "\n",
             "invalid-json": fixed.replace('"export": true', '"export": true,')}
    return dict(lang="json", files={"config/settings.json": text}, instr=instr, path="config/settings.json", fixed=fixed, wrong=wrong,
                spec={"mode": "json", "expect": {"config/settings.json": want}, "allowed": ["config/settings.json"]})


def template(rng):
    who = rng.choice(WORDS)
    src = ('// Message templates.\nexport function greet(name) {\n  return "Hello " + name + "!";\n}\n\n'
           'export function receipt(item, cents) {\n  return item + ": " + (cents / 100).toFixed(2);\n}\n')
    fixed = ('// Message templates.\nexport function greet(name) {\n  return `Hello ${name}! Use \\`' + who + '\\` to log in.`;\n}\n\n'
             'export function receipt(item, cents) {\n  return `${item}: $${(cents / 100).toFixed(2)}`;\n}\n')
    instr = (f"In src/messages.mjs, rewrite both functions with template literals. greet(name) must return exactly: "
             f"Hello <name>! Use `{who}` to log in.   (with the backticks around {who}). receipt(item, cents) must return "
             "<item>: $<amount with 2 decimals>, for example receipt(\"tea\", 250) is \"tea: $2.50\".")
    test = ('import test from "node:test";\nimport assert from "node:assert/strict";\nimport { greet, receipt } from "../../src/messages.mjs";\n'
            f'test("greet", () => assert.equal(greet("Ada"), "Hello Ada! Use `{who}` to log in."));\n'
            'test("receipt", () => { assert.equal(receipt("tea", 250), "tea: $2.50"); assert.equal(receipt("x", 5), "x: $0.05"); });\n'
            'import { readFileSync } from "node:fs";\n'
            'test("template literals", () => { const s = readFileSync(new URL("../../src/messages.mjs", import.meta.url), "utf8"); assert.ok(!s.includes(\'" + \')); });\n')
    wrong = {"no-dollar": fixed.replace("$${", "${"), "unescaped-backticks": fixed.replace("\\`" + who + "\\`", who),
             "string-concat": src.replace('"Hello " + name + "!"', '"Hello " + name + "! Use `' + who + '` to log in."').replace('item + ": " + (cents / 100).toFixed(2)', 'item + ": $" + (cents / 100).toFixed(2)')}
    return dict(lang="js", files={"src/messages.mjs": src}, instr=instr, path="src/messages.mjs", fixed=fixed, wrong=wrong,
                hidden={"hidden_messages.test.mjs": test}, spec={"mode": "hidden", "allowed": ["src/messages.mjs"]})


SLOTS = {"py-quotes": quotes, "py-unicode": unicode, "md-spaces": spaces, "json-config": config, "js-template": template}


def variants(seed: str) -> list[Variant]:
    out = []
    for slot, make in SLOTS.items():
        d = make(rng_for(seed, "tool_call_validity", slot))
        mutants = {}
        for k, body in d["wrong"].items():
            if body is None:      # the edit landed in the near-identical file instead
                mutants[f"wrong-{k}"] = heredoc(d["other"], d["fixed"])
            else:
                mutants[f"wrong-{k}"] = heredoc(d["path"], body)
        out.append(Variant(
            family="tool_call_validity", slot=slot, lang=d["lang"], turns=[d["instr"]], workspace=d["files"],
            oracle=heredoc(d["path"], d["fixed"]), mutants=mutants, hidden=d.get("hidden", {}),
            spec={**d["spec"], "lang": "js" if d["lang"] == "js" else "py"},
            quality="reliability", component="runtime", budget_seconds=900,
            evidence="A community GGUF never executed one call in 28 trials; Gemma 4 12B had invalid arguments in 12%.",
            tags=["tool-calls", "per-quant", d["lang"]]))
    return out
