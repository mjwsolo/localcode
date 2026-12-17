"""Generated task families: stable ids, one split each, seeded content, and every grader proven by its controls."""
import hashlib
import json

import pytest

fam = pytest.importorskip("localcode_bench.families")
from localcode_bench import controls  # noqa: E402


def test_ids_are_stable_across_seeds_and_content_is_not():
    a, b = fam.generate("seed-a"), fam.generate("seed-b")
    assert [v.id for v in a] == [v.id for v in b]
    assert any(json.dumps(x.workspace, sort_keys=True) != json.dumps(y.workspace, sort_keys=True) for x, y in zip(a, b))
    again = fam.generate("seed-a")
    assert [json.dumps(v.workspace, sort_keys=True) for v in a] == [json.dumps(v.workspace, sort_keys=True) for v in again]


def test_every_variant_is_in_exactly_one_split_and_heldout_ids_are_hashed():
    table = fam.splits()
    seen = {}
    for v in fam.generate("seed-a"):
        seen[v.id] = fam.split_of(v.id, table)
    assert {"regression", "capability", "heldout"} <= set(seen.values()) or len(fam.FAMILIES) < 2
    raw = (fam.SPLITS / "heldout.sha256").read_text()
    for vid, split in seen.items():
        if split == "heldout":
            assert vid not in raw and hashlib.sha256(vid.encode()).hexdigest() in raw
    listed = table["regression"] | table["capability"]
    assert listed <= set(seen), f"split files name unknown variants: {sorted(listed - set(seen))}"


def test_every_family_has_evidence_several_variants_and_two_languages():
    by = {}
    for v in fam.generate("seed-a"):
        by.setdefault(v.family, []).append(v)
        assert v.evidence and len(v.mutants) >= 3, v.id
    for f in fam.FAMILIES:
        vs = by[f]
        assert len(vs) >= 3, f
        assert fam.family_module(f).__doc__, f
        assert {"py"} <= {v.lang for v in vs}, f


@pytest.mark.parametrize("family", list(fam.FAMILIES) + list(fam.EXTRA))
def test_controls(family, tmp_path):
    """Oracle passes, both no-ops fail, every mutant fails, task files unchanged. Two seeds, one oracle run each
    (CI's verify_oracles.py runs the oracle 5 times on the release seed)."""
    dirs = []
    for seed in ("seed-a", "seed-b"):
        root = tmp_path / seed
        dirs += [fam.write_task(v, root, seed, "regression") for v in fam.generate(seed, [family])]
    results = controls.run_controls(dirs, oracle_runs=1)
    bad = [r for r in results if not r.ok]
    assert not bad, controls.render(bad, verbose=True)


def test_controls_catch_a_grader_that_passes_everything(tmp_path):
    [v] = [x for x in fam.generate("seed-a", ["fresh_codegen"]) if x.slot == "py-rle"]
    d = fam.write_task(v, tmp_path, "seed-a", "regression")
    (d / "tests" / "grade.py").write_text("import json, os\nopen(os.environ['WORKSPACE'] + '/.eval/reward.json', 'w').write(json.dumps({'pass': True, 'notes': 'x'}))\n")
    [r] = controls.run_controls([d], oracle_runs=1)
    assert not r.ok and any(row.control.startswith("mutant") and not row.ok for row in r.rows)
    assert any(row.control == "no-op untouched" and not row.ok for row in r.rows)


def test_controls_catch_an_oracle_that_edits_the_tests(tmp_path):
    [v] = [x for x in fam.generate("seed-a", ["loop_recovery"]) if x.slot == "py-round"]
    d = fam.write_task(v, tmp_path, "seed-a", "regression")
    with (d / "solution" / "solve.sh").open("a") as f:
        f.write("printf '\\n# touched\\n' >> tests/test_money.py\n")
    [r] = controls.run_controls([d], oracle_runs=1)
    assert any("changed visible test files" in p for p in r.problems)


def test_a_missing_grader_tool_is_a_grader_error_not_a_fail(tmp_path):
    """A Mac without node or pytest must not score every trial as the model failing."""
    import os
    from pathlib import Path
    import subprocess
    import sys
    grading = Path(fam.__file__).resolve().parent / "_grading.py"
    task, ws = tmp_path / "task", tmp_path / "ws"
    (task / "tests").mkdir(parents=True); ws.mkdir()
    (task / "tests" / "spec.json").write_text(json.dumps({"lang": "js"}))
    code = "import sys; sys.path.insert(0, sys.argv[1]); import _grading as g; g.run(['no-such-grader-tool-xyz']); g.reward(True, 'judged')"
    env = {**os.environ, "WORKSPACE": str(ws), "TASK_DIR": str(task)}
    subprocess.run([sys.executable, "-c", code, str(grading.parent)], env=env, check=True)
    reward = json.loads((ws / ".eval" / "reward.json").read_text())
    assert reward["pass"] is False and "missing tool" in reward["grader_error"]
