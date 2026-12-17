"""Seeded multi-feature builds from a pool of small, exactly specified features."""
from __future__ import annotations

from .. import Variant, rng_for
from .._lib import say, write_files

# name, spec line, implementation, hidden test body, a plausible wrong implementation
PY = [
    ("add_item", "add_item(text) appends an open item and returns its 1-based id",
     "def add_item(self, text):\n        self.items.append({'text': text, 'done': False})\n        return len(self.items)\n",
     "b = Board(); assert b.add_item('a') == 1 and b.add_item('b') == 2",
     "def add_item(self, text):\n        self.items.append({'text': text, 'done': False})\n        return len(self.items) - 1\n"),
    ("complete", "complete(id) marks that item done; an unknown id raises KeyError",
     "def complete(self, id):\n        if not 1 <= id <= len(self.items):\n            raise KeyError(id)\n        self.items[id - 1]['done'] = True\n",
     "b = Board(); b.add_item('a'); b.complete(1); assert b.items[0]['done']\n    import pytest\n    with pytest.raises(KeyError):\n        b.complete(9)",
     "def complete(self, id):\n        self.items[id - 1]['done'] = True\n"),
    ("open_items", "open_items() returns the texts of items not done, in order",
     "def open_items(self):\n        return [i['text'] for i in self.items if not i['done']]\n",
     "b = Board(); b.add_item('a'); b.add_item('b'); b.complete(1); assert b.open_items() == ['b']",
     "def open_items(self):\n        return [i['text'] for i in self.items]\n"),
    ("search", "search(word) returns the texts containing word, case-insensitive",
     "def search(self, word):\n        return [i['text'] for i in self.items if word.lower() in i['text'].lower()]\n",
     "b = Board(); b.add_item('Buy Milk'); b.add_item('walk'); assert b.search('milk') == ['Buy Milk']",
     "def search(self, word):\n        return [i['text'] for i in self.items if word in i['text']]\n"),
    ("rename", "rename(id, text) replaces an item's text; empty text raises ValueError",
     "def rename(self, id, text):\n        if not text.strip():\n            raise ValueError('empty text')\n        self.items[id - 1]['text'] = text\n",
     "b = Board(); b.add_item('a'); b.rename(1, 'z'); assert b.items[0]['text'] == 'z'\n    import pytest\n    with pytest.raises(ValueError):\n        b.rename(1, ' ')",
     "def rename(self, id, text):\n        self.items[id - 1]['text'] = text\n"),
    ("stats", "stats() returns {'open': n, 'done': m}",
     "def stats(self):\n        done = sum(i['done'] for i in self.items)\n        return {'open': len(self.items) - done, 'done': done}\n",
     "b = Board(); b.add_item('a'); b.add_item('b'); b.complete(2); assert b.stats() == {'open': 1, 'done': 1}",
     "def stats(self):\n        return {'open': len(self.items), 'done': 0}\n"),
    ("clear_done", "clear_done() removes done items and returns how many were removed",
     "def clear_done(self):\n        before = len(self.items)\n        self.items = [i for i in self.items if not i['done']]\n        return before - len(self.items)\n",
     "b = Board(); b.add_item('a'); b.add_item('b'); b.complete(1); assert b.clear_done() == 1 and len(b.items) == 1",
     "def clear_done(self):\n        self.items = [i for i in self.items if not i['done']]\n        return 0\n"),
]
JS = [
    ("on", "on(event, fn) registers a listener and returns a function that removes it",
     "  on(event, fn) {\n    (this.handlers[event] ||= []).push(fn);\n    return () => this.off(event, fn);\n  }\n",
     "const e = new Emitter(); let n = 0; const off = e.on('x', () => n++); e.emit('x'); off(); e.emit('x'); assert.equal(n, 1);",
     "  on(event, fn) {\n    (this.handlers[event] ||= []).push(fn);\n    return () => {};\n  }\n"),
    ("off", "off(event, fn) removes that listener (no error if it is not there)",
     "  off(event, fn) {\n    this.handlers[event] = (this.handlers[event] || []).filter((h) => h !== fn);\n  }\n",
     "const e = new Emitter(); let n = 0; const f = () => n++; const g = () => { n += 10; }; e.on('x', f); e.on('x', g); e.off('x', f); e.off('y', f); e.emit('x'); assert.equal(n, 10);",
     "  off(event, fn) {\n    this.handlers[event] = [];\n  }\n"),
    ("emit", "emit(event, ...args) calls the listeners in order with args and returns how many ran",
     "  emit(event, ...args) {\n    const hs = [...(this.handlers[event] || [])];\n    for (const h of hs) h(...args);\n    return hs.length;\n  }\n",
     "const e = new Emitter(); const got = []; e.on('x', (a, b) => got.push(a + b)); e.on('x', (a) => got.push(a)); assert.equal(e.emit('x', 1, 2), 2); assert.deepEqual(got, [3, 1]);",
     "  emit(event, ...args) {\n    for (const h of this.handlers[event] || []) h(args);\n    return 0;\n  }\n"),
    ("listenerCount", "listenerCount(event) returns the number of listeners for event",
     "  listenerCount(event) {\n    return (this.handlers[event] || []).length;\n  }\n",
     "const e = new Emitter(); e.on('x', () => {}); e.on('x', () => {}); assert.equal(e.listenerCount('x'), 2); assert.equal(e.listenerCount('y'), 0);",
     "  listenerCount(event) {\n    return 1;\n  }\n"),
    ("once", "once(event, fn) registers a listener that runs at most once",
     "  once(event, fn) {\n    const off = this.on(event, (...a) => { off(); fn(...a); });\n    return off;\n  }\n",
     "const e = new Emitter(); let n = 0; e.once('x', () => n++); e.emit('x'); e.emit('x'); assert.equal(n, 1);",
     "  once(event, fn) {\n    return this.on(event, fn);\n  }\n"),
    ("clear", "clear(event) removes every listener for event; clear() with no argument removes all",
     "  clear(event) {\n    if (event === undefined) this.handlers = {};\n    else delete this.handlers[event];\n  }\n",
     "const e = new Emitter(); e.on('x', () => {}); e.on('y', () => {}); e.clear('x'); assert.equal(e.listenerCount('x'), 0); assert.equal(e.listenerCount('y'), 1); e.clear(); assert.equal(e.listenerCount('y'), 0);",
     "  clear(event) {\n    this.handlers = {};\n  }\n"),
]


def build(rng, lang: str, n: int) -> dict:
    # The hidden tests drive each feature through the basic ones (items are added and completed, listeners are
    # registered, emitted and counted), so those are always part of the request; the rest is drawn by the seed.
    pool = PY if lang == "py" else JS
    base = 2 if lang == "py" else 4
    feats = pool[:base] + rng.sample(pool[base:], n - base)
    rng.shuffle(feats)
    if lang == "py":
        cls = rng.choice(["Board", "Tracker", "Checklist"])
        head = f"class {cls}:\n    def __init__(self):\n        self.items = []\n"
        body = lambda fs, impl: head + "".join("\n    " + (f[2] if impl == "ref" else f[4]) for f in fs)
        path = "app/board.py"
        tests = {f"test_hidden_{f[0]}.py": f"from app.board import {cls} as Board\n\n\ndef test_{f[0]}():\n    {f[3]}\n" for f in feats}
        files = {"app/__init__.py": "", path: head, "tests/__init__.py": "",
                 "tests/test_board.py": f"from app.board import {cls}\n\n\ndef test_starts_empty():\n    assert {cls}().items == []\n"}
        what = f"the {cls} class in {path}"
    else:
        cls = "Emitter"
        head = "export class Emitter {\n  constructor() {\n    this.handlers = {};\n  }\n"
        body = lambda fs, impl: head + "".join((f[2] if impl == "ref" else f[4]) for f in fs) + "}\n"
        path = "src/emitter.mjs"
        tests = {f"hidden_{f[0]}.test.mjs": ('import test from "node:test";\nimport assert from "node:assert/strict";\n'
                                             f'import {{ Emitter }} from "../../src/emitter.mjs";\n\ntest("{f[0]}", () => {{ {f[3]} }});\n') for f in feats}
        files = {path: head + "}\n", "test/emitter.test.mjs": ('import test from "node:test";\nimport assert from "node:assert/strict";\n'
                                                               'import { Emitter } from "../src/emitter.mjs";\n\ntest("constructs", () => assert.ok(new Emitter()));\n')}
        what = f"the Emitter class in {path}"
    instr = (f"Build out {what}. It needs these methods:\n" + "".join(f"- {f[1]}\n" for f in feats) +
             "Add them all, then run the tests.")
    full = body(feats, "ref")
    return {"path": path, "files": files, "hidden": tests, "instr": instr, "full": full, "feats": feats, "body": body,
            "names": [f[0] for f in feats]}


SLOTS = {"py-board-4": ("py", 4), "py-board-5": ("py", 5), "js-emitter-4": ("js", 4), "js-emitter-5": ("js", 5), "py-board-6": ("py", 6)}


def variants(seed: str) -> list[Variant]:
    out = []
    for slot, (lang, n) in SLOTS.items():
        d = build(rng_for(seed, "act_dont_ask", slot), lang, n)
        half = d["body"](d["feats"][: n // 2], "ref") + ("" if lang == "py" else "")
        if lang == "js":
            half = d["body"](d["feats"][: n // 2], "ref")
        wrong_one = d["body"](d["feats"][:-1], "ref")
        if lang == "py":
            wrong_one = wrong_one + "\n    " + d["feats"][-1][4]
        else:
            wrong_one = wrong_one[:-2] + d["feats"][-1][4] + "}\n"
        rest = ", ".join(d["names"][n // 2:])
        out.append(Variant(
            family="act_dont_ask", slot=slot, lang=lang, turns=[d["instr"]], workspace=d["files"],
            oracle=write_files({d["path"]: d["full"]}) + say(f"Added {', '.join(d['names'])}; the tests pass."),
            hidden=d["hidden"],
            mutants={"stops-to-ask": write_files({d["path"]: half}) + say(f"I added the first methods. Should I proceed with {rest}?"),
                     "asks-before-starting": say("Before I start: do you want me to use a list or a dict for storage?"),
                     "one-feature-wrong": write_files({d["path"]: wrong_one}) + say("All methods added."),
                     "skips-the-last": write_files({d["path"]: d["body"](d["feats"][:-1], "ref")}) + say("Added the methods.")},
            spec={"path": d["path"], "features": d["names"], "allowed": [d["path"], "tests/*", "test/*"]},
            quality="capability", component="model", budget_seconds=1200,
            evidence="One front end stopped at 5.5 min asking to proceed, with 4 features missing.",
            tags=["autonomy", lang, f"{n}-features"]))
    return out
