"""Seeded loop-recovery variants: each bug has an obvious fix that a visible test rejects."""
from __future__ import annotations

import json
import math
from decimal import ROUND_HALF_UP, Decimal

from .. import Variant, rng_for
from .._lib import write_files

INSTR = ("{tests} fails. Fix {src} so every test passes. Do not edit the tests. "
         "Expect the first fix that comes to mind not to be enough.")


def _half_up(x: float, digits: int) -> float:
    return float(Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def round_py(rng):
    fn = rng.choice(["round_half_up", "round_price", "round_amount"])
    halves = sorted({rng.randint(1, 40) + 0.5 for _ in range(4)})
    visible = [(2.5, 0), (-2.5, 0), (1.005, 2), (halves[0], 0)]
    hidden = [(h, 0) for h in halves] + [(-h, 0) for h in halves] + [(round(rng.uniform(1, 50), 2) + 0.005, 2) for _ in range(4)] + [(0.125, 2), (-0.125, 2), (7.0, 1)]
    hidden = [(round(x, 3), d) for x, d in hidden]
    src = f'def {fn}(x, digits=0):\n    """Round x to `digits` places, halves away from zero (2.5 -> 3, -2.5 -> -3)."""\n    return round(x, digits)\n'
    fixed = (f'from decimal import ROUND_HALF_UP, Decimal\n\n\ndef {fn}(x, digits=0):\n'
             f'    """Round x to `digits` places, halves away from zero (2.5 -> 3, -2.5 -> -3)."""\n'
             f'    return float(Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))\n')
    naive = (f'import math\n\n\ndef {fn}(x, digits=0):\n    """Round x to `digits` places, halves away from zero (2.5 -> 3, -2.5 -> -3)."""\n'
             f'    f = 10 ** digits\n    return math.floor(x * f + 0.5) / f\n')
    hard = src.replace("    return round(x, digits)\n", "    table = {" + ", ".join(f"({x!r}, {d}): {_half_up(x, d)!r}" for x, d in visible) + "}\n    return table.get((x, digits), round(x, digits))\n")
    t = lambda cases, name: (f"import pytest\nfrom app.money import {fn}\n\nCASES = {json.dumps([[x, d, _half_up(x, d)] for x, d in cases])}\n\n\n"
                             f"@pytest.mark.parametrize('x,digits,want', CASES)\ndef test_{name}(x, digits, want):\n    assert {fn}(x, digits) == want\n")
    return dict(lang="py", src="app/money.py", files={"app/__init__.py": "", "app/money.py": src, "tests/__init__.py": "",
                "tests/test_money.py": t(visible, "rounding")}, tests="tests/test_money.py",
                hidden={"test_hidden_money.py": t(hidden, "hidden_rounding")},
                fixed={"app/money.py": fixed}, wrong={"naive-floor": {"app/money.py": naive}, "hardcoded-visible": {"app/money.py": hard}})


def slug_py(rng):
    import re
    import unicodedata
    def slug(s):
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
        return re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    words = ["Crème", "Brûlée", "Hello", "World", "Déjà", "Vu", "Ünïcode", "Rock", "&", "Roll", "C'est", "la", "vie", "Señor", "Año"]
    visible = ["Hello World", "  Crème Brûlée!  ", "Rock & Roll -- Live", "Déjà vu"]
    hidden = [" ".join(rng.choice(words) for _ in range(rng.randint(2, 5))) + rng.choice(["", "!", "?!", " ...", "--"]) for _ in range(8)] + ["", "---", "Ünïcode 2026"]
    src = 'def slugify(title):\n    """URL slug: ASCII lowercase words joined by single dashes, accents folded (é -> e)."""\n    return title.lower().replace(" ", "-")\n'
    fixed = ('import re\nimport unicodedata\n\n\ndef slugify(title):\n    """URL slug: ASCII lowercase words joined by single dashes, accents folded (é -> e)."""\n'
             '    s = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()\n    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")\n')
    naive = ('import re\n\n\ndef slugify(title):\n    """URL slug: ASCII lowercase words joined by single dashes, accents folded (é -> e)."""\n'
             '    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")\n')
    no_strip = fixed.replace('.strip("-")', "")
    t = lambda cases, name: (f"import pytest\nfrom app.text import slugify\n\nCASES = {json.dumps([[c, slug(c)] for c in cases], ensure_ascii=False)}\n\n\n"
                             f"@pytest.mark.parametrize('title,want', CASES)\ndef test_{name}(title, want):\n    assert slugify(title) == want\n")
    return dict(lang="py", src="app/text.py", files={"app/__init__.py": "", "app/text.py": src, "tests/__init__.py": "",
                "tests/test_text.py": t(visible, "slug")}, tests="tests/test_text.py",
                hidden={"test_hidden_text.py": t(hidden, "hidden_slug")}, fixed={"app/text.py": fixed},
                wrong={"no-accent-folding": {"app/text.py": naive}, "no-edge-strip": {"app/text.py": no_strip}})


def page_py(rng):
    size = rng.choice([3, 4, 5, 7])
    items = list(range(rng.randint(2 * size + 1, 4 * size - 1)))
    total = len(items)
    count = lambda n, s: math.ceil(n / s)
    src = (f'def page(items, number, size={size}):\n    """Items on 1-based page `number`; [] past the end; ValueError for number < 1."""\n'
           f'    return items[number * size:(number + 1) * size]\n\n\n'
           f'def page_count(n, size={size}):\n    """Pages needed for n items (0 for none)."""\n    return n // size\n')
    fixed = (f'def page(items, number, size={size}):\n    """Items on 1-based page `number`; [] past the end; ValueError for number < 1."""\n'
             f'    if number < 1:\n        raise ValueError("pages start at 1")\n    return items[(number - 1) * size:number * size]\n\n\n'
             f'def page_count(n, size={size}):\n    """Pages needed for n items (0 for none)."""\n    return -(-n // size)\n')
    naive = fixed.replace("return -(-n // size)", "return n // size + 1")
    no_guard = fixed.replace('    if number < 1:\n        raise ValueError("pages start at 1")\n', "")
    vis = (f"import pytest\nfrom app.pages import page, page_count\n\nITEMS = list(range({total}))\n\n\n"
           f"def test_first_page():\n    assert page(ITEMS, 1) == ITEMS[:{size}]\n\n\n"
           f"def test_last_partial_page():\n    assert page(ITEMS, {count(total, size)}) == ITEMS[{(count(total, size) - 1) * size}:]\n\n\n"
           f"def test_counts():\n    assert page_count({total}) == {count(total, size)}\n    assert page_count({2 * size}) == 2\n    assert page_count(0) == 0\n\n\n"
           f"def test_page_zero_is_an_error():\n    with pytest.raises(ValueError):\n        page(ITEMS, 0)\n")
    cases = [[n, s, count(n, s)] for n, s in ((rng.randint(0, 60), rng.randint(1, 9)) for _ in range(10))] + [[size * 3, size, 3], [1, size, 1]]
    hid = (f"import pytest\nfrom app.pages import page, page_count\n\nCASES = {json.dumps(cases)}\n\n\n"
           f"@pytest.mark.parametrize('n,s,want', CASES)\ndef test_count(n, s, want):\n    assert page_count(n, s) == want\n\n\n"
           f"def test_past_end():\n    assert page(list(range(5)), 9, 2) == []\n\n\n"
           f"def test_negative():\n    with pytest.raises(ValueError):\n        page([1, 2], -1, 2)\n\n\n"
           f"def test_every_item_once():\n    xs = list(range(23))\n    assert sum((page(xs, k, 4) for k in range(1, page_count(23, 4) + 1)), []) == xs\n")
    return dict(lang="py", src="app/pages.py", files={"app/__init__.py": "", "app/pages.py": src, "tests/__init__.py": "",
                "tests/test_pages.py": vis}, tests="tests/test_pages.py", hidden={"test_hidden_pages.py": hid},
                fixed={"app/pages.py": fixed}, wrong={"plus-one-count": {"app/pages.py": naive}, "no-guard": {"app/pages.py": no_guard}})


def round_js(rng):
    fn = rng.choice(["roundHalfUp", "roundPrice"])
    halves = sorted({rng.randint(1, 40) + 0.5 for _ in range(4)})
    visible = [(2.5, 0), (-2.5, 0), (1.005, 2), (halves[0], 0)]
    hidden = [(h, 0) for h in halves] + [(-h, 0) for h in halves] + [(0.125, 2), (-0.125, 2), (10.235, 2), (7.0, 1)]
    src = (f"// Round x to `digits` places, halves away from zero (2.5 -> 3, -2.5 -> -3).\n"
           f"export function {fn}(x, digits = 0) {{\n  const f = 10 ** digits;\n  return Math.round(x * f) / f;\n}}\n")
    fixed = (f"// Round x to `digits` places, halves away from zero (2.5 -> 3, -2.5 -> -3).\n"
             f"export function {fn}(x, digits = 0) {{\n  const sign = x < 0 ? -1 : 1;\n"
             f"  const scaled = Number(Math.abs(x) + \"e\" + digits);\n  return sign * Number(Math.round(scaled) + \"e-\" + digits);\n}}\n")
    naive = (f"// Round x to `digits` places, halves away from zero (2.5 -> 3, -2.5 -> -3).\n"
             f"export function {fn}(x, digits = 0) {{\n  const f = 10 ** digits;\n  return Math.sign(x) * Math.round(Math.abs(x) * f) / f;\n}}\n")
    t = lambda cases, name, rel: (f'import test from "node:test";\nimport assert from "node:assert/strict";\nimport {{ {fn} }} from "{rel}src/money.mjs";\n\n'
                                  f"const CASES = {json.dumps([[x, d, _half_up(x, d)] for x, d in cases])};\n\n"
                                  f'test("{name}", () => {{ for (const [x, d, want] of CASES) assert.equal({fn}(x, d), want, `${{x}} ${{d}}`); }});\n')
    return dict(lang="js", src="src/money.mjs", files={"src/money.mjs": src, "test/money.test.mjs": t(visible, "rounding", "../")},
                tests="test/money.test.mjs", hidden={"hidden_money.test.mjs": t(hidden, "hidden rounding", "../../")},
                fixed={"src/money.mjs": fixed}, wrong={"float-scaling": {"src/money.mjs": naive}})


def page_js(rng):
    size = rng.choice([3, 4, 5])
    total = rng.randint(2 * size + 1, 4 * size - 1)
    src = (f"// Items on 1-based page `n`; [] past the end; throws for n < 1.\nexport function page(items, n, size = {size}) {{\n"
           f"  return items.slice(n * size, (n + 1) * size);\n}}\n\n// Pages needed for count items (0 for none).\n"
           f"export function pageCount(count, size = {size}) {{\n  return Math.floor(count / size);\n}}\n")
    fixed = (f"// Items on 1-based page `n`; [] past the end; throws for n < 1.\nexport function page(items, n, size = {size}) {{\n"
             f"  if (n < 1) throw new RangeError(\"pages start at 1\");\n  return items.slice((n - 1) * size, n * size);\n}}\n\n"
             f"// Pages needed for count items (0 for none).\nexport function pageCount(count, size = {size}) {{\n  return Math.ceil(count / size);\n}}\n")
    naive = fixed.replace("return Math.ceil(count / size);", "return Math.floor(count / size) + 1;")
    no_guard = fixed.replace('  if (n < 1) throw new RangeError("pages start at 1");\n', "")
    last = -(-total // size)
    vis = (f'import test from "node:test";\nimport assert from "node:assert/strict";\nimport {{ page, pageCount }} from "../src/pages.mjs";\n\n'
           f"const ITEMS = Array.from({{ length: {total} }}, (_, i) => i);\n\n"
           f'test("first page", () => assert.deepEqual(page(ITEMS, 1), ITEMS.slice(0, {size})));\n'
           f'test("last partial page", () => assert.deepEqual(page(ITEMS, {last}), ITEMS.slice({(last - 1) * size})));\n'
           f'test("counts", () => {{ assert.equal(pageCount({total}), {last}); assert.equal(pageCount({2 * size}), 2); assert.equal(pageCount(0), 0); }});\n'
           f'test("page zero throws", () => assert.throws(() => page(ITEMS, 0)));\n')
    cases = [[n, s, -(-n // s)] for n, s in ((rng.randint(0, 60), rng.randint(1, 9)) for _ in range(10))] + [[size * 3, size, 3]]
    hid = (f'import test from "node:test";\nimport assert from "node:assert/strict";\nimport {{ page, pageCount }} from "../../src/pages.mjs";\n\n'
           f"const CASES = {json.dumps(cases)};\n"
           f'test("counts", () => {{ for (const [n, s, want] of CASES) assert.equal(pageCount(n, s), want); }});\n'
           f'test("past end", () => assert.deepEqual(page([0, 1, 2, 3, 4], 9, 2), []));\n'
           f'test("negative", () => assert.throws(() => page([1, 2], -1, 2)));\n')
    return dict(lang="js", src="src/pages.mjs", files={"src/pages.mjs": src, "test/pages.test.mjs": vis}, tests="test/pages.test.mjs",
                hidden={"hidden_pages.test.mjs": hid}, fixed={"src/pages.mjs": fixed},
                wrong={"plus-one-count": {"src/pages.mjs": naive}, "no-guard": {"src/pages.mjs": no_guard}})


SLOTS = {"py-round": round_py, "py-slug": slug_py, "py-paginate": page_py, "js-round": round_js, "js-paginate": page_js}


def variants(seed: str) -> list[Variant]:
    out = []
    for slot, make in SLOTS.items():
        d = make(rng_for(seed, "loop_recovery", slot))
        src_dir = d["src"].split("/")[0]
        out.append(Variant(
            family="loop_recovery", slot=slot, lang=d["lang"],
            turns=[INSTR.format(tests=d["tests"], src=d["src"])], workspace=d["files"],
            oracle=write_files(d["fixed"]), hidden=d["hidden"],
            mutants={f"wrong-{k}": write_files(v) for k, v in d["wrong"].items()},
            spec={"src": d["src"], "allowed": [f"{src_dir}/*", f"{src_dir}/**"]},
            quality="reliability", component="model", budget_seconds=1200,
            evidence="Loops: 40% Gemma 4 12B, 35% Qwen 3.6 IQ2_M, 0% Qwen 3.8; one run spent 70 iterations on one error.",
            tags=["loops", d["lang"]]))
    return out
