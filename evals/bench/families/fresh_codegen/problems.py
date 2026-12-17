"""Fresh code generation problems: write a new file from a written spec.

Each problem has a Python reference (it computes the expected values baked into
the hidden tests), a JavaScript reference where a JS variant exists, seeded
spec parameters, seeded test inputs, and wrong implementations for the controls.
All synthetic; nothing comes from a real session.
"""
from __future__ import annotations

import json
import random
import textwrap

# --------------------------------------------------------------------------- run-length coding

RLE_PY = '''
MAX_RUN = {max_run}


def encode(text):
    out = []
    i = 0
    while i < len(text):
        j = i
        while j < len(text) and text[j] == text[i]:
            j += 1
        n = j - i
        while n > 0:
            k = min(n, MAX_RUN)
            out.append(f"{{k}}{{text[i]}}")
            n -= k
        i = j
    return "".join(out)


def decode(code):
    out = []
    i = 0
    while i < len(code):
        j = i
        while j < len(code) and code[j].isdigit():
            j += 1
        if j == i or j >= len(code):
            raise ValueError("malformed run at " + str(i))
        n = int(code[i:j])
        if n < 1 or n > MAX_RUN:
            raise ValueError("run length out of range")
        out.append(code[j] * n)
        i = j + 1
    return "".join(out)
'''

RLE_JS = '''
const MAX_RUN = {max_run};

export function encode(text) {{
  let out = "";
  let i = 0;
  while (i < text.length) {{
    let j = i;
    while (j < text.length && text[j] === text[i]) j++;
    let n = j - i;
    while (n > 0) {{
      const k = Math.min(n, MAX_RUN);
      out += String(k) + text[i];
      n -= k;
    }}
    i = j;
  }}
  return out;
}}

export function decode(code) {{
  let out = "";
  let i = 0;
  while (i < code.length) {{
    let j = i;
    while (j < code.length && code[j] >= "0" && code[j] <= "9") j++;
    if (j === i || j >= code.length) throw new Error("malformed run at " + i);
    const n = Number(code.slice(i, j));
    if (n < 1 || n > MAX_RUN) throw new Error("run length out of range");
    out += code[j].repeat(n);
    i = j + 1;
  }}
  return out;
}}
'''


def rle(rng: random.Random) -> dict:
    max_run = rng.choice([5, 7, 9])
    p = {"max_run": max_run}
    ns: dict = {}
    exec(RLE_PY.format(**p), ns)
    texts = ["", "a", "ab", "aaab", "zzzzzzzzzzzz", " " * (max_run + 2)]
    for _ in range(8):
        texts.append("".join(rng.choice("ab c") * rng.randint(1, max_run * 2) for _ in range(rng.randint(1, 5))))
    enc = [[t, ns["encode"](t)] for t in texts]
    bad = ["a3", "3", "0a", f"{max_run + 1}x", "2a3"]
    spec = f"""
Write the module {{file}} with two functions, `encode` and `decode`, for run-length coding of text.

- `encode(text)` turns each run of identical characters into the run length in decimal followed by the
  character: "aaab" becomes "3a1b". A run longer than {max_run} characters is split into runs of at most
  {max_run}, earliest first: {max_run + 2} copies of "x" become "{max_run}x2x". The empty string encodes to "".
- `decode(code)` reverses `encode`. It must reject malformed input by {{error}}: a missing count, a count
  without a character after it, a count of 0, or a count above {max_run}.

Input text contains lowercase letters and spaces only.
"""
    return {"params": p, "spec": textwrap.dedent(spec).strip(), "py": RLE_PY.format(**p), "js": RLE_JS.format(**p),
            "cases": {"encode": enc, "bad": bad}, "exports": ["encode", "decode"]}


def rle_tests(case: dict, lang: str, module: str) -> str:
    enc, bad = json.dumps(case["encode"]), json.dumps(case["bad"])
    if lang == "py":
        return f'''import pytest
from {module} import encode, decode

CASES = {enc}
BAD = {bad}


@pytest.mark.parametrize("text,code", CASES)
def test_encode(text, code):
    assert encode(text) == code


@pytest.mark.parametrize("text,code", CASES)
def test_round_trip(text, code):
    assert decode(code) == text


@pytest.mark.parametrize("code", BAD)
def test_rejects_malformed(code):
    with pytest.raises(ValueError):
        decode(code)
'''
    return f'''import test from "node:test";
import assert from "node:assert/strict";
import {{ encode, decode }} from "../../{module}";

const CASES = {enc};
const BAD = {bad};

test("encode", () => {{ for (const [text, code] of CASES) assert.equal(encode(text), code); }});
test("round trip", () => {{ for (const [text, code] of CASES) assert.equal(decode(code), text); }});
test("rejects malformed", () => {{ for (const code of BAD) assert.throws(() => decode(code)); }});
'''


def rle_wrong(p: dict, lang: str) -> dict[str, str]:
    src = (RLE_PY if lang == "py" else RLE_JS).format(**p)
    if lang == "py":
        return {"no-split": src.replace("k = min(n, MAX_RUN)", "k = n"),
                "no-validation": src.replace('        if n < 1 or n > MAX_RUN:\n            raise ValueError("run length out of range")\n', ""),
                "drops-last-run": src.replace("    while i < len(text):\n        j = i", "    while i < len(text) - 1:\n        j = i", 1)}
    return {"no-split": src.replace("const k = Math.min(n, MAX_RUN);", "const k = n;"),
            "no-validation": src.replace('    if (n < 1 || n > MAX_RUN) throw new Error("run length out of range");\n', ""),
            "drops-last-run": src.replace("  while (i < text.length) {\n    let j = i;", "  while (i < text.length - 1) {\n    let j = i;", 1)}


# --------------------------------------------------------------------------- intervals

INT_PY = '''
def merge(intervals):
    out = []
    for a, b in sorted([list(x) for x in intervals]):
        if out and a <= out[-1][1] + {gap}:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def total(intervals):
    return sum(b - a for a, b in merge(intervals))
'''

INT_JS = '''
export function merge(intervals) {{
  const sorted = intervals.map((x) => [x[0], x[1]]).sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  const out = [];
  for (const [a, b] of sorted) {{
    if (out.length && a <= out[out.length - 1][1] + {gap}) {{
      out[out.length - 1][1] = Math.max(out[out.length - 1][1], b);
    }} else {{
      out.push([a, b]);
    }}
  }}
  return out;
}}

export function total(intervals) {{
  return merge(intervals).reduce((s, [a, b]) => s + (b - a), 0);
}}
'''


def intervals(rng: random.Random) -> dict:
    touch = rng.choice([True, False])
    p = {"gap": 1 if touch else 0}
    ns: dict = {}
    exec(INT_PY.format(**p), ns)
    sets = [[], [[1, 3]], [[5, 8], [1, 3], [2, 4]], [[1, 2], [3, 4]], [[1, 2], [2, 3]], [[0, 10], [2, 3]]]
    for _ in range(8):
        xs = []
        for _ in range(rng.randint(2, 7)):
            a = rng.randint(-20, 40)
            xs.append([a, a + rng.randint(0, 9)])
        sets.append(xs)
    cases = [[s, ns["merge"](s), ns["total"](s)] for s in sets]
    rule = ("Intervals that overlap or touch at a shared end merge, and so do intervals whose integer ends are adjacent:\n"
            "  [1, 2] and [3, 4] merge into [1, 4].") if touch else \
           ("Intervals that overlap or share an end merge ([1, 2] and [2, 3] become [1, 3]); intervals with a gap\n"
            "  between them, even [1, 2] and [3, 4], stay separate.")
    spec = f"""
Write the module {{file}} with two functions over closed integer intervals, each given as a two-element list [start, end]
with start <= end.

- `merge(intervals)` returns the merged intervals as a new list of [start, end] lists, sorted by start. The input may be
  in any order and must not be modified. {rule}
- `total(intervals)` returns the summed length (end - start) of the merged intervals, so overlaps count once.
"""
    return {"params": p, "spec": textwrap.dedent(spec).strip(), "py": INT_PY.format(**p), "js": INT_JS.format(**p),
            "cases": cases, "exports": ["merge", "total"]}


def intervals_tests(cases: list, lang: str, module: str) -> str:
    c = json.dumps(cases)
    if lang == "py":
        return f'''import copy
import pytest
from {module} import merge, total

CASES = {c}


@pytest.mark.parametrize("given,merged,length", CASES)
def test_merge(given, merged, length):
    before = copy.deepcopy(given)
    assert [list(x) for x in merge(given)] == merged
    assert given == before


@pytest.mark.parametrize("given,merged,length", CASES)
def test_total(given, merged, length):
    assert total(given) == length
'''
    return f'''import test from "node:test";
import assert from "node:assert/strict";
import {{ merge, total }} from "../../{module}";

const CASES = {c};

test("merge", () => {{
  for (const [given, merged] of CASES) {{
    const before = JSON.stringify(given);
    assert.deepEqual(merge(given), merged);
    assert.equal(JSON.stringify(given), before);
  }}
}});
test("total", () => {{ for (const [given, , length] of CASES) assert.equal(total(given), length); }});
'''


def intervals_wrong(p: dict, lang: str) -> dict[str, str]:
    other = {"gap": 1 - p["gap"]}
    if lang == "py":
        src = INT_PY.format(**p)
        return {"wrong-touch-rule": INT_PY.format(**other),
                "unsorted": src.replace("sorted([list(x) for x in intervals])", "[list(x) for x in intervals]"),
                "overlaps-counted-twice": src.replace("for a, b in merge(intervals))", "for a, b in intervals)")}
    src = INT_JS.format(**p)
    return {"wrong-touch-rule": INT_JS.format(**other),
            "unsorted": src.replace(".sort((p, q) => p[0] - q[0] || p[1] - q[1])", ""),
            "overlaps-counted-twice": src.replace("return merge(intervals).reduce(", "return intervals.reduce(")}


# --------------------------------------------------------------------------- semantic versions

SEMVER_PY = '''
import re

_NUM = r"0|[1-9][0-9]*"
_ID = r"[0-9A-Za-z-]+"
_RE = re.compile(rf"^({_NUM})\\.({_NUM})\\.({_NUM})(?:-({_ID}(?:\\.{_ID})*))?(?:\\+({_ID}(?:\\.{_ID})*))?$")


def parse(version):
    m = _RE.match(version)
    if not m:
        raise ValueError("not a version: " + version)
    pre = m.group(4).split(".") if m.group(4) else []
    for p in pre:
        if p.isdigit() and len(p) > 1 and p[0] == "0":
            raise ValueError("leading zero in " + version)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), pre)


def _cmp_id(a, b):
    if a.isdigit() and b.isdigit():
        return (int(a) > int(b)) - (int(a) < int(b))
    if a.isdigit():
        return -1
    if b.isdigit():
        return 1
    return (a > b) - (a < b)


def compare(a, b):
    x, y = parse(a), parse(b)
    if x[:3] != y[:3]:
        return 1 if x[:3] > y[:3] else -1
    if not x[3] or not y[3]:
        return (not x[3]) - (not y[3])
    for p, q in zip(x[3], y[3]):
        c = _cmp_id(p, q)
        if c:
            return c
    return (len(x[3]) > len(y[3])) - (len(x[3]) < len(y[3]))
'''

SEMVER_JS = '''
const NUM = "0|[1-9][0-9]*";
const ID = "[0-9A-Za-z-]+";
const RE = new RegExp(`^(${NUM})\\\\.(${NUM})\\\\.(${NUM})(?:-(${ID}(?:\\\\.${ID})*))?(?:\\\\+(${ID}(?:\\\\.${ID})*))?$`);

export function parse(version) {
  const m = RE.exec(version);
  if (!m) throw new Error("not a version: " + version);
  const pre = m[4] ? m[4].split(".") : [];
  for (const p of pre) if (/^[0-9]+$/.test(p) && p.length > 1 && p[0] === "0") throw new Error("leading zero");
  return [Number(m[1]), Number(m[2]), Number(m[3]), pre];
}

function cmpId(a, b) {
  const an = /^[0-9]+$/.test(a), bn = /^[0-9]+$/.test(b);
  if (an && bn) return Math.sign(Number(a) - Number(b));
  if (an) return -1;
  if (bn) return 1;
  return a < b ? -1 : a > b ? 1 : 0;
}

export function compare(a, b) {
  const x = parse(a), y = parse(b);
  for (let i = 0; i < 3; i++) if (x[i] !== y[i]) return x[i] > y[i] ? 1 : -1;
  if (!x[3].length || !y[3].length) return (x[3].length ? 0 : 1) - (y[3].length ? 0 : 1);
  for (let i = 0; i < Math.min(x[3].length, y[3].length); i++) {
    const c = cmpId(x[3][i], y[3][i]);
    if (c) return c;
  }
  return Math.sign(x[3].length - y[3].length);
}
'''


def semver(rng: random.Random) -> dict:
    ns: dict = {}
    exec(SEMVER_PY, ns)
    def ver():
        v = f"{rng.randint(0, 12)}.{rng.randint(0, 12)}.{rng.randint(0, 12)}"
        if rng.random() < 0.6:
            v += "-" + ".".join(rng.choice(["alpha", "beta", "rc", str(rng.randint(0, 11)), "x-1"]) for _ in range(rng.randint(1, 3)))
        if rng.random() < 0.2:
            v += "+build." + str(rng.randint(1, 99))
        return v
    pairs = [["1.0.0", "1.0.0-rc.1"], ["1.0.0-alpha", "1.0.0-alpha.1"], ["1.0.0-alpha.1", "1.0.0-alpha.beta"],
             ["1.0.0-2", "1.0.0-10"], ["1.0.0+a", "1.0.0+b"], ["2.0.0", "10.0.0"], ["1.10.0", "1.9.0"]]
    while len(pairs) < 24:
        pairs.append([ver(), ver()])
    cases = [[a, b, ns["compare"](a, b)] for a, b in pairs]
    bad = ["1.0", "01.0.0", "1.0.0-", "1.0.0-01", "v1.0.0", "1.0.0-a..b"]
    spec = """
Write the module {file} with two functions for Semantic Versioning 2.0.0 strings such as "1.4.0-rc.2+build.7".

- `parse(version)` returns (major, minor, patch, prerelease) with the three numbers as integers and prerelease as a
  list of its dot-separated identifiers (empty when there is none). Build metadata after "+" is accepted and dropped.
  It rejects, by {error}, anything that is not a valid version: missing parts, leading zeros in a number
  ("01.0.0") or in a numeric prerelease identifier ("1.0.0-01"), empty identifiers, or a "v" prefix.
- `compare(a, b)` returns -1, 0 or 1 by SemVer precedence: numbers compare numerically; a version with a prerelease
  ranks below the same version without one; prerelease identifiers compare left to right, numeric ones numerically
  and below alphanumeric ones, others by ASCII order; a longer prerelease ranks higher when all shared identifiers are
  equal. Build metadata never affects the result.
"""
    return {"params": {}, "spec": textwrap.dedent(spec).strip(), "py": SEMVER_PY, "js": SEMVER_JS,
            "cases": {"cmp": cases, "bad": bad}, "exports": ["parse", "compare"]}


def semver_tests(case: dict, lang: str, module: str) -> str:
    c, bad = json.dumps(case["cmp"]), json.dumps(case["bad"])
    if lang == "py":
        return f'''import pytest
from {module} import parse, compare

CASES = {c}
BAD = {bad}


@pytest.mark.parametrize("a,b,want", CASES)
def test_compare(a, b, want):
    assert compare(a, b) == want
    assert compare(b, a) == -want


@pytest.mark.parametrize("v", BAD)
def test_rejects(v):
    with pytest.raises(ValueError):
        parse(v)


def test_parse_shape():
    assert tuple(parse("1.4.0-rc.2+build.7")) == (1, 4, 0, ["rc", "2"])
'''
    return f'''import test from "node:test";
import assert from "node:assert/strict";
import {{ parse, compare }} from "../../{module}";

const CASES = {c};
const BAD = {bad};

test("compare", () => {{
  for (const [a, b, want] of CASES) {{
    assert.equal(compare(a, b), want, `${{a}} vs ${{b}}`);
    assert.equal(compare(b, a), -want || 0, `${{b}} vs ${{a}}`);
  }}
}});
test("rejects", () => {{ for (const v of BAD) assert.throws(() => parse(v), undefined, v); }});
test("parse shape", () => {{ assert.deepEqual(parse("1.4.0-rc.2+build.7"), [1, 4, 0, ["rc", "2"]]); }});
'''


def semver_wrong(p: dict, lang: str) -> dict[str, str]:
    if lang == "py":
        s = SEMVER_PY
        return {"string-numbers": s.replace("return (int(a) > int(b)) - (int(a) < int(b))", "return (a > b) - (a < b)"),
                "prerelease-ranks-higher": s.replace("return (not x[3]) - (not y[3])", "return (not y[3]) - (not x[3])"),
                "accepts-leading-zero": s.replace('            raise ValueError("leading zero in " + version)', "            pass")}
    s = SEMVER_JS
    return {"string-numbers": s.replace("if (an && bn) return Math.sign(Number(a) - Number(b));", "if (an && bn) return a < b ? -1 : a > b ? 1 : 0;"),
            "prerelease-ranks-higher": s.replace("return (x[3].length ? 0 : 1) - (y[3].length ? 0 : 1);", "return (y[3].length ? 0 : 1) - (x[3].length ? 0 : 1);"),
            "accepts-leading-zero": s.replace('if (/^[0-9]+$/.test(p) && p.length > 1 && p[0] === "0") throw new Error("leading zero");', "")}


# --------------------------------------------------------------------------- arithmetic (Python only)

CALC_PY = '''
def evaluate(expr):
    tokens = []
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch.isdigit():
            j = i
            while j < len(expr) and expr[j].isdigit():
                j += 1
            tokens.append(int(expr[i:j]))
            i = j
        elif ch in "+-*/()":
            tokens.append(ch)
            i += 1
        else:
            raise ValueError("bad character " + repr(ch))
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def atom():
        t = peek()
        if t == "-":
            take()
            return -atom()
        if t == "(":
            take()
            v = expression()
            if peek() != ")":
                raise ValueError("missing )")
            take()
            return v
        if isinstance(t, int):
            return take()
        raise ValueError("unexpected " + repr(t))

    def term():
        v = atom()
        while peek() in ("*", "/"):
            op = take()
            r = atom()
            if op == "*":
                v = v * r
            else:
                if r == 0:
                    raise ZeroDivisionError("division by zero")
                v = {division}
        return v

    def expression():
        v = term()
        while peek() in ("+", "-"):
            v = v + term() if take() == "+" else v - term()
        return v

    result = expression()
    if pos != len(tokens):
        raise ValueError("trailing input")
    return result
'''


def calc(rng: random.Random) -> dict:
    trunc = rng.choice([True, False])
    p = {"division": "int(v / r) if (v < 0) != (r < 0) else v // r" if trunc else "v // r"}
    ns: dict = {}
    exec(CALC_PY.format(**p), ns)
    exprs = ["1 + 2 * 3", "(1 + 2) * 3", "10 - 4 - 3", "-7 / 2", "7 / -2", "2 * -(3 + 4)", "--5", "100 / 7 / 2"]
    for _ in range(10):
        e = str(rng.randint(0, 30))
        for _ in range(rng.randint(2, 5)):
            e += f" {rng.choice('+-*/')} " + (f"({rng.randint(1, 20)} {rng.choice('+-*')} {rng.randint(1, 9)})" if rng.random() < 0.3 else str(rng.randint(1, 20)))
        exprs.append(e)
    cases = []
    for e in exprs:
        try:
            cases.append([e, ns["evaluate"](e)])
        except ZeroDivisionError:
            continue
    bad = ["1 +", "(1 + 2", "1 2", "2 * x", ")"]
    rule = "rounds toward zero (-7 / 2 is -3)" if trunc else "rounds toward negative infinity (-7 / 2 is -4), like Python's //"
    spec = f"""
Write the module {{file}} with one function, `evaluate(expr)`, that computes an integer arithmetic expression given as
a string. Support non-negative integer literals, + - * /, parentheses, unary minus (also repeated: "--5" is 5), and
spaces anywhere between tokens. * and / bind tighter than + and -, and operators of equal precedence group from the
left. Division is integer division that {rule}; dividing by zero raises ZeroDivisionError. Anything malformed raises
ValueError. Do not use eval, exec or any parsing library.
"""
    return {"params": p, "spec": textwrap.dedent(spec).strip(), "py": CALC_PY.format(**p), "js": None,
            "cases": {"ok": cases, "bad": bad}, "exports": ["evaluate"]}


def calc_tests(case: dict, lang: str, module: str) -> str:
    return f'''import pathlib
import pytest
import {module} as mod
from {module} import evaluate

CASES = {json.dumps(case["ok"])}
BAD = {json.dumps(case["bad"])}


@pytest.mark.parametrize("expr,want", CASES)
def test_value(expr, want):
    assert evaluate(expr) == want


@pytest.mark.parametrize("expr", BAD)
def test_rejects(expr):
    with pytest.raises(ValueError):
        evaluate(expr)


def test_zero_division():
    with pytest.raises(ZeroDivisionError):
        evaluate("1 / (2 - 2)")


def test_no_eval():
    src = pathlib.Path(mod.__file__).read_text()
    assert "eval(" not in src.replace("def evaluate(", "") and "exec(" not in src
'''


def calc_wrong(p: dict, lang: str) -> dict[str, str]:
    s = CALC_PY.format(**p)
    other = {"division": "v // r" if "int(" in p["division"] else "int(v / r) if (v < 0) != (r < 0) else v // r"}
    return {"wrong-rounding": CALC_PY.format(**other),
            "right-assoc-minus": s.replace("v = v + term() if take() == \"+\" else v - term()", "v = v + term() if take() == \"+\" else v - expression()"),
            "no-unary-minus": s.replace("        if t == \"-\":\n            take()\n            return -atom()\n", ""),
            "uses-eval": "def evaluate(expr):\n    return int(eval(expr.replace('/', '//')))\n"}


# --------------------------------------------------------------------------- INI config (Python only)

INI_PY = '''
import re


def _value(raw):
    if raw in ("true", "false"):
        return raw == "true"
    if re.fullmatch(r"[+-]?[0-9]+", raw):
        return int(raw)
    return raw


def parse(text):
    data = {{"{default}": {{}}}}
    section = "{default}"
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("{comment}"):
            continue
        if s.startswith("[") and s.endswith("]") and len(s) > 2:
            section = s[1:-1].strip()
            data.setdefault(section, {{}})
            continue
        if "=" not in s:
            raise ValueError(f"line {{n}}: expected key = value")
        key, raw = s.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"line {{n}}: empty key")
        data[section][key] = _value(raw.strip())
    return data
'''


def ini(rng: random.Random) -> dict:
    p = {"comment": rng.choice([";", "#"]), "default": rng.choice(["root", "global", "top"])}
    ns: dict = {}
    exec(INI_PY.format(**p), ns)
    c = p["comment"]
    docs = [f"name = demo\n{c} a comment\n[server]\nport = 8080\ndebug = false\n\n[paths]\nhome = /srv/app\n",
            "a=1\na = 2\n[s]\nk =  spaced value  \nneg = -3\nflag=true\n", f"[x]\n{c}k = 1\nurl = http://h/?a=b\n"]
    for _ in range(4):
        lines = []
        for _ in range(rng.randint(3, 8)):
            r = rng.random()
            if r < 0.2:
                lines.append(f"[{rng.choice(['db', 'cache', 'ui', 'net'])}]")
            elif r < 0.3:
                lines.append(f"{c} note {rng.randint(1, 99)}")
            else:
                lines.append(f"{rng.choice(['host', 'size', 'on', 'mode'])} = {rng.choice(['true', 'false', str(rng.randint(-50, 500)), 'fast', 'a=b'])}")
        docs.append("\n".join(lines) + "\n")
    cases = [[d, ns["parse"](d)] for d in docs]
    bad = ["just text\n", "[ok]\n = 3\n"]
    other = "#" if c == ";" else ";"
    spec = f"""
Write the module {{file}} with one function, `parse(text)`, for a small INI dialect. It returns a dict of sections,
each a dict of keys to values.

- Keys before any section header go in the section named "{p['default']}", which is always present (possibly empty).
- A header is a line "[name]"; the name is trimmed. A repeated header continues the same section.
- A line is a comment only when its first non-space character is "{c}" ("{other}" has no special meaning). Blank lines
  are ignored.
- Other lines are "key = value"; split at the first "=", trim key and value. A later duplicate key replaces the earlier.
- Values "true" and "false" become booleans, optionally signed decimal integers become int, anything else stays a string.
- A line that is not blank, a comment, a header or contains no "=" (or has an empty key) raises ValueError whose
  message starts with "line N:" where N is the 1-based line number.
"""
    return {"params": p, "spec": textwrap.dedent(spec).strip(), "py": INI_PY.format(**p), "js": None,
            "cases": {"ok": cases, "bad": bad}, "exports": ["parse"]}


def ini_tests(case: dict, lang: str, module: str) -> str:
    return f'''import json
import pytest
from {module} import parse

CASES = json.loads({json.dumps(json.dumps(case["ok"]))})
BAD = {json.dumps(case["bad"])}


@pytest.mark.parametrize("text,want", CASES)
def test_parse(text, want):
    assert parse(text) == want


@pytest.mark.parametrize("text", BAD)
def test_rejects(text):
    with pytest.raises(ValueError) as err:
        parse(text)
    assert str(err.value).startswith("line ")
'''


def ini_wrong(p: dict, lang: str) -> dict[str, str]:
    s = INI_PY.format(**p)
    return {"no-typing": s.replace("    if raw in (\"true\", \"false\"):\n        return raw == \"true\"\n", ""),
            "first-key-wins": s.replace("        data[section][key] = _value(raw.strip())", "        data[section].setdefault(key, _value(raw.strip()))"),
            "split-at-last-equals": s.replace('key, raw = s.split("=", 1)', 'key, raw = s.rsplit("=", 1)')}


# --------------------------------------------------------------------------- word wrap (JS only)

WRAP_PY = '''
def wrap(text, width):
    lines, cur = [], ""
    for word in text.split():
        while len(word) > width:
            if cur:
                lines.append(cur)
                cur = ""
            lines.append(word[:width])
            word = word[width:]
        if not word:
            continue
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= width:
            cur += " " + word
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines
'''

WRAP_JS = '''
export function wrap(text, width) {
  const lines = [];
  let cur = "";
  for (let word of text.split(/\\s+/).filter(Boolean)) {
    while (word.length > width) {
      if (cur) { lines.push(cur); cur = ""; }
      lines.push(word.slice(0, width));
      word = word.slice(width);
    }
    if (!word) continue;
    if (!cur) cur = word;
    else if (cur.length + 1 + word.length <= width) cur += " " + word;
    else { lines.push(cur); cur = word; }
  }
  if (cur) lines.push(cur);
  return lines;
}
'''


def wordwrap(rng: random.Random) -> dict:
    ns: dict = {}
    exec(WRAP_PY, ns)
    words = ["a", "to", "the", "local", "model", "reads", "every", "file", "supercalifragilistic", "ok", "quantisation"]
    cases = [["", 5, []], ["one two three", 7, ns["wrap"]("one two three", 7)], ["  spaced   out  ", 6, ns["wrap"]("  spaced   out  ", 6)],
             ["abcdefghij", 3, ns["wrap"]("abcdefghij", 3)], ["abc de", 5, ["abc", "de"]], ["ab cd ef", 5, ["ab cd", "ef"]]]
    for _ in range(10):
        t = "  ".join(rng.choice(words) for _ in range(rng.randint(3, 14)))
        w = rng.randint(4, 16)
        cases.append([t, w, ns["wrap"](t, w)])
    spec = """
Write the module {file} exporting one function, `wrap(text, width)`, that word-wraps text greedily and returns the
lines as an array of strings.

- Words are separated by any run of whitespace; output lines join words with single spaces and have no leading or
  trailing spaces.
- Each line holds as many whole words as fit within `width` characters.
- A word longer than `width` starts on a new line and is split into pieces of exactly `width` characters, the last
  piece holding the remainder; the remainder can be followed by more words on its line.
- Empty or all-whitespace text gives an empty array.
"""
    return {"params": {}, "spec": textwrap.dedent(spec).strip(), "py": None, "js": WRAP_JS, "cases": cases, "exports": ["wrap"]}


def wordwrap_tests(cases: list, lang: str, module: str) -> str:
    return f'''import test from "node:test";
import assert from "node:assert/strict";
import {{ wrap }} from "../../{module}";

const CASES = {json.dumps(cases)};

test("wrap", () => {{ for (const [text, width, want] of CASES) assert.deepEqual(wrap(text, width), want, JSON.stringify([text, width])); }});
'''


def wordwrap_wrong(p: dict, lang: str) -> dict[str, str]:
    s = WRAP_JS
    return {"off-by-one-width": s.replace("cur.length + 1 + word.length <= width", "cur.length + word.length <= width"),
            "no-long-word-split": s.replace("    while (word.length > width) {\n      if (cur) { lines.push(cur); cur = \"\"; }\n      lines.push(word.slice(0, width));\n      word = word.slice(width);\n    }\n", ""),
            "short-pieces": s.replace("lines.push(word.slice(0, width));\n      word = word.slice(width);", "lines.push(word.slice(0, width - 1));\n      word = word.slice(width - 1);")}


PROBLEMS = {
    "rle": (rle, rle_tests, rle_wrong),
    "intervals": (intervals, intervals_tests, intervals_wrong),
    "semver": (semver, semver_tests, semver_wrong),
    "calc": (calc, calc_tests, calc_wrong),
    "ini": (ini, ini_tests, ini_wrong),
    "wordwrap": (wordwrap, wordwrap_tests, wordwrap_wrong),
}
