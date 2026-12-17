"""Seeded short everyday tasks."""
from __future__ import annotations

import json

from .. import Variant, rng_for
from .._lib import WORDS, write_files


def rename(rng):
    old, new = rng.choice([("calc_total", "order_total"), ("get_usr", "get_user"), ("proc", "process_batch")])
    n = rng.randint(2, 4)
    src = f"def {old}(xs):\n    return sum(xs)\n\n\ndef report(xs):\n    return f'total={{{old}(xs)}}'\n"
    use = "".join(f"from app.core import {old}\n" if i == 0 else "" for i in range(n))
    files = {"app/__init__.py": "", "app/core.py": src, "app/cli.py": use + f"\n\ndef main(xs):\n    return {old}(xs)\n",
             "tests/__init__.py": "", "tests/test_core.py": "from app.core import report\n\n\ndef test_report():\n    assert report([1, 2]) == 'total=3'\n"}
    fixed = {"app/core.py": src.replace(old, new), "app/cli.py": files["app/cli.py"].replace(old, new)}
    hid = f"import app.core as c\nimport app.cli as cli\n\n\ndef test_renamed():\n    assert hasattr(c, '{new}') and not hasattr(c, '{old}')\n    assert cli.main([2, 3]) == 5\n"
    return dict(lang="py", files=files, fixed=fixed, hidden={"test_hidden_rename.py": hid},
                instr=f"Rename {old} to {new} everywhere in app/. Run the tests.", wrong={"definition-only": {"app/core.py": fixed["app/core.py"]}})


def guard(rng):
    fn = rng.choice(["mean", "average"])
    src = f"def {fn}(xs):\n    return sum(xs) / len(xs)\n"
    fixed = f"def {fn}(xs):\n    if not xs:\n        return 0.0\n    return sum(xs) / len(xs)\n"
    hid = f"from app.stats import {fn}\n\n\ndef test_empty():\n    assert {fn}([]) == 0.0\n\n\ndef test_values():\n    assert {fn}([1, 2, 3]) == 2\n"
    return dict(lang="py", files={"app/__init__.py": "", "app/stats.py": src, "tests/__init__.py": "",
                                  "tests/test_stats.py": f"from app.stats import {fn}\n\n\ndef test_values():\n    assert {fn}([2, 4]) == 3\n"},
                fixed={"app/stats.py": fixed}, hidden={"test_hidden_stats.py": hid},
                instr=f"{fn}([]) crashes with ZeroDivisionError. Make it return 0.0 for an empty list instead.",
                wrong={"returns-none": {"app/stats.py": fixed.replace("return 0.0", "return None")}})


def config_flag(rng):
    key = rng.choice(["verbose", "dry_run", "color"])
    src = 'import argparse\n\n\ndef parse(argv):\n    p = argparse.ArgumentParser()\n    p.add_argument("path")\n    return p.parse_args(argv)\n'
    flag = "--" + key.replace("_", "-")
    fixed = src.replace('    p.add_argument("path")\n', f'    p.add_argument("path")\n    p.add_argument("{flag}", action="store_true")\n')
    hid = (f"from app.args import parse\n\n\ndef test_flag():\n    assert parse(['x', '{flag}']).{key} is True\n"
           f"    assert parse(['x']).{key} is False\n")
    return dict(lang="py", files={"app/__init__.py": "", "app/args.py": src, "tests/__init__.py": "",
                                  "tests/test_args.py": "from app.args import parse\n\n\ndef test_path():\n    assert parse(['a']).path == 'a'\n"},
                fixed={"app/args.py": fixed}, hidden={"test_hidden_args.py": hid},
                instr=f"Add a {flag} flag (off by default) to parse() in app/args.py.",
                wrong={"takes-a-value": {"app/args.py": src.replace('    p.add_argument("path")\n', f'    p.add_argument("path")\n    p.add_argument("{flag}")\n')}})


def js_fix(rng):
    src = "export function clamp(x, lo, hi) {\n  return Math.max(lo, x);\n}\n"
    fixed = "export function clamp(x, lo, hi) {\n  return Math.min(hi, Math.max(lo, x));\n}\n"
    hi = rng.randint(5, 20)
    vis = ('import test from "node:test";\nimport assert from "node:assert/strict";\nimport { clamp } from "../src/clamp.mjs";\n\n'
           f'test("low", () => assert.equal(clamp(-1, 0, {hi}), 0));\n')
    hid = ('import test from "node:test";\nimport assert from "node:assert/strict";\nimport { clamp } from "../../src/clamp.mjs";\n\n'
           f'test("high", () => assert.equal(clamp({hi + 7}, 0, {hi}), {hi}));\ntest("mid", () => assert.equal(clamp(3, 0, {hi}), 3));\n')
    return dict(lang="js", files={"src/clamp.mjs": src, "test/clamp.test.mjs": vis}, fixed={"src/clamp.mjs": fixed},
                hidden={"hidden_clamp.test.mjs": hid}, instr="clamp() in src/clamp.mjs ignores the upper bound. Fix it.",
                wrong={"swapped": {"src/clamp.mjs": "export function clamp(x, lo, hi) {\n  return Math.max(hi, Math.min(lo, x));\n}\n"}})


def json_count(rng):
    names = rng.sample(WORDS, 5)
    data = [{"name": n, "active": i < 2 or rng.random() < 0.5} for i, n in enumerate(names)]
    active = [d["name"] for d in data if d["active"]]
    if active == sorted(active):          # the file order must differ from the sorted answer
        data.reverse()
    src = 'import json\n\n\ndef active_names(path):\n    """Names of active users in the JSON file at path, sorted."""\n    raise NotImplementedError\n'
    fixed = ('import json\n\n\ndef active_names(path):\n    """Names of active users in the JSON file at path, sorted."""\n'
             '    with open(path) as f:\n        return sorted(u["name"] for u in json.load(f) if u.get("active"))\n')
    want = sorted(d["name"] for d in data if d["active"])
    hid = (f"import json\nfrom app.users import active_names\n\n\ndef test_active(tmp_path):\n    p = tmp_path / 'u.json'\n"
           f"    p.write_text({json.dumps(json.dumps(data))})\n    assert active_names(str(p)) == {want!r}\n")
    return dict(lang="py", files={"app/__init__.py": "", "app/users.py": src, "data/users.json": json.dumps(data, indent=1) + "\n"},
                fixed={"app/users.py": fixed}, hidden={"test_hidden_users.py": hid},
                instr="Implement active_names(path) in app/users.py (see its docstring). data/users.json is an example file.",
                wrong={"unsorted": {"app/users.py": fixed.replace("return sorted(", "return list(")}})


SLOTS = {"py-rename": rename, "py-guard": guard, "py-flag": config_flag, "js-clamp": js_fix, "py-json": json_count}


def variants(seed: str) -> list[Variant]:
    out = []
    for slot, make in SLOTS.items():
        d = make(rng_for(seed, "small_mac", slot))
        src_dir = next(iter(d["fixed"])).split("/")[0]
        out.append(Variant(
            family="small_mac", slot=slot, lang=d["lang"], turns=[d["instr"]], workspace=d["files"],
            oracle=write_files(d["fixed"]), hidden=d["hidden"],
            mutants={f"wrong-{k}": write_files(v) for k, v in d["wrong"].items()},
            spec={"allowed": [f"{src_dir}/*"]}, quality="efficiency", component="runtime", budget_seconds=600,
            evidence="Default 16 GB model took 27 min for 14 tasks; another took 8 min at the same pass rate.",
            tags=["small-mac", "short", d["lang"]]))
    return out
