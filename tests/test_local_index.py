"""evals/local_index: the task sets, reading Harbor's results, the score and the release comparison."""
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

if sys.version_info < (3, 11):
    pytest.skip("the index runner reads TOML with Python 3.11's tomllib", allow_module_level=True)
sys.path.insert(0, str(Path(__file__).parents[1] / "evals/local_index"))
import index  # noqa: E402


def test_the_release_set_is_part_of_the_standard_one():
    release, standard = index.INDEX["sets"]["release"], index.INDEX["sets"]["standard"]
    assert len(standard["deepswe"]) == 39 and len(release["deepswe"]) == len(release["terminal-bench"]) == 12
    assert set(release["deepswe"]) <= set(standard["deepswe"])
    assert not set(release["terminal-bench"]) & {*index.INDEX["terminal-bench"]["exclude"], *index.INDEX["terminal-bench"]["reference_fails"]}
    assert all(len(index.INDEX[b]["revision"]) == 40 for b in index.BENCHES)


def trial(out, bench, task, reward, when, steps=1, command="ls", job="j"):
    d = out / "jobs" / bench / job / f"{task}__{when}"
    (d / "agent").mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({
        "task_name": f"x/{task}", "finished_at": f"2026-01-01T00:{when:02d}:00Z",
        "verifier_result": None if reward is None else {"rewards": {"reward": reward}},
        "agent_execution": {"started_at": "2026-01-01T00:00:00Z", "finished_at": "2026-01-01T00:02:00Z"}}))
    events = [{"type": "tool_use", "part": {"tool": "shell", "state": {"input": {"command": command}}}}]
    events += [{"type": "step_finish", "part": {"tokens": {"output": 10}}}] * steps
    (d / "agent/localcode.jsonl").write_text("\n".join(map(json.dumps, events)) + "\nnot json\n")


def run_dir(tmp_path, tasks):
    (tmp_path / "run.json").write_text(json.dumps({"index": "v", "set": "release", "model": "m", "context": 1, "localcode": "1", "tasks": tasks}))
    return tmp_path


def test_score_takes_the_last_grade_and_fails_what_has_none(tmp_path):
    out = run_dir(tmp_path, {"terminal-bench": ["a", "b", "c", "d"]})
    trial(out, "terminal-bench", "a", 0, 1)
    trial(out, "terminal-bench", "a", 1, 2)          # run again: the later grade counts
    trial(out, "terminal-bench", "b", 1, 1, steps=0) # the agent never ran, so its grade says nothing
    trial(out, "terminal-bench", "c", 1, 1, command="curl https://github.com/laude-institute/terminal-bench")
    r = index.score(out)
    rows = r["tasks"]["terminal-bench"]
    assert [rows[t]["passed"] for t in "abcd"] == [True, False, False, False]
    assert [rows[t]["graded"] for t in "abcd"] == [True, False, True, False]
    assert rows["c"]["leak"] and rows["a"]["agent_s"] == 120 and rows["a"]["output_tokens"] == 10
    assert r["scores"]["terminal-bench"]["score"] == 25.0 and "index" not in r["scores"]
    assert "no grade" in index.render(r) and "benchmark's sources" in index.render(r)


def test_the_index_is_the_mean_of_both_halves(tmp_path):
    out = run_dir(tmp_path, {"terminal-bench": ["a", "b"], "deepswe": ["c", "d"]})
    for t, reward in (("a", 1), ("b", 1)):
        trial(out, "terminal-bench", t, reward, 1)
    for t, reward in (("c", 1), ("d", 0)):
        trial(out, "deepswe", t, reward, 1)
    s = index.score(out)["scores"]
    assert s["index"]["score"] == 75.0 and s["index"]["low"] < 75 < s["index"]["high"]


def test_interval_matches_the_published_one():
    # 62 of 113, on the leaderboard as 45.7 to 63.7
    assert [round(x, 1) for x in index.wilson(62, 113)] == [45.7, 63.7]


def result(passed, seconds=100, **kw):
    return {"index": "v", "set": "release", "model": "m", "context": 1,
            "tasks": {"terminal-bench": {str(i): {"graded": True, "passed": bool(p), "agent_s": seconds} for i, p in enumerate(passed)}}, **kw}


def test_compare_blocks_a_real_drop_and_lets_noise_through():
    base = result([1] * 12 + [0] * 12)
    noise = index.compare(base, result([1] * 9 + [0] * 3 + [1] * 2 + [0] * 10))
    assert noise["ok"] and len(noise["lost"]) == 3 and len(noise["won"]) == 2
    drop = index.compare(base, result([1] * 7 + [0] * 17))
    assert drop["worse"] and not drop["ok"] and "REGRESSION" in index.render_compare(drop)
    assert index.compare(base, base)["ok"]
    assert index.compare(result([0] * 24), result([1] * 24))["ok"]


def test_compare_blocks_slower_passes():
    base = result([1] * 24)
    assert index.compare(base, result([1] * 24, seconds=120))["ok"]
    assert index.compare(base, result([1] * 24, seconds=140))["slower"]
    # The same mean from a few wild tasks is noise.
    wild = result([1] * 24)
    for i in range(2):
        wild["tasks"]["terminal-bench"][str(i)]["agent_s"] = 2000
    r = index.compare(base, wild)
    assert r["time_ratio"] > 1.25 and not r["slower"]


@pytest.mark.parametrize("other", [result([1] * 3), result([1, 1], model="other"), result([1, 1], index="v2"), result([1, 1], context=2)])
def test_compare_refuses_runs_that_do_not_match(other):
    with pytest.raises(index.NotComparable):
        index.compare(result([1, 1]), other)


def test_compare_refuses_a_task_without_a_grade():
    bad = result([1, 1])
    bad["tasks"]["terminal-bench"]["1"]["graded"] = False
    with pytest.raises(index.NotComparable):
        index.compare(result([1, 1]), bad)


def test_the_container_config_keeps_what_a_user_gets():
    cfg = {"mcp": {"servers": {"computer": {}}}, "providers": {"localcode": {"settings": {"baseURL": "http://127.0.0.1:1/v1", "apiKey": "k"}}}, "plugins": ["/x"], "tool_output": {"max_bytes": 5},
           "permissions": [{"action": "doom_loop", "resource": "*", "effect": "ask"}, {"action": "subagent", "resource": "*", "effect": "deny"}]}
    got = index.container_config(cfg, 7)
    assert got["providers"]["localcode"]["settings"] == {"baseURL": "http://host.docker.internal:7/v1", "apiKey": "k"}
    assert got["tool_output"] == {"max_bytes": 5}
    assert [p["effect"] for p in got["permissions"]] == ["allow", "deny", "deny"]
    assert got["permissions"][-1]["action"] == "question" and "mcp" not in got


def test_a_lfs_placeholder_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(index, "DATA", tmp_path)
    t = index.task_dir("terminal-bench") / "a"
    t.mkdir(parents=True)
    (t / "task.toml").write_text("")
    with pytest.raises(SystemExit, match="ripgrep"):
        index.check_data("terminal-bench", ["a"])
    (tmp_path / "rg").write_bytes(b"")
    index.check_data("terminal-bench", ["a"])
    (t / "model.pth").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\n")
    with pytest.raises(SystemExit):
        index.check_data("terminal-bench", ["a"])


def test_ripgrep_is_taken_only_from_the_pinned_release(monkeypatch):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        entry = tarfile.TarInfo("ripgrep-1/rg")
        entry.size = 2
        tar.addfile(entry, io.BytesIO(b"rg"))
    with pytest.raises(SystemExit, match="not the pinned file"):
        index.ripgrep(buf.getvalue())
    monkeypatch.setitem(index.INDEX["ripgrep"], "sha256", hashlib.sha256(buf.getvalue()).hexdigest())
    assert index.ripgrep(buf.getvalue()) == b"rg"


# -- scripts/release_eval.sh ---------------------------------------------------------------------------------------

SCRIPT = Path(__file__).parents[1] / "scripts/release_eval.sh"


def release_eval(tmp_path, *args, baseline=None, passed=(1, 1)):
    """The script with harbor, docker, the model server's process list and the run itself stubbed."""
    bin_dir, results = tmp_path / "bin", tmp_path / "results"
    bin_dir.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    tasks = tmp_path / "data/local-index" / index.task_dir("terminal-bench").parent.name / "tasks"
    for t in ("0", "1"):
        (tasks / t).mkdir(parents=True, exist_ok=True)
        (tasks / t / "task.toml").write_text("")
    (tmp_path / "data/local-index/rg").write_bytes(b"")
    for name, code in (("harbor", 0), ("docker", 0), ("pgrep", 1)):
        (bin_dir / name).write_text(f"#!/bin/sh\nexit {code}\n")
        (bin_dir / name).chmod(0o755)
    if baseline:
        (results / "m.json").write_text(json.dumps(baseline))
    (tmp_path / "cand.json").write_text(json.dumps(result(passed, index=index.INDEX["version"])))
    (bin_dir / "py").write_text(f"""#!/bin/sh
if [ "$2" = run ]; then
  while [ $# -gt 0 ]; do [ "$1" = --out ] && out="$2"; shift; done
  mkdir -p "$out" && cp {tmp_path}/cand.json "$out/result.json"
else exec {sys.executable} "$@"; fi
""")
    (bin_dir / "py").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "RELEASE_EVAL_PYTHON": str(bin_dir / "py"),
           "LOCALCODE_INDEX_RESULTS": str(results), "LOCALCODE_EVALS_DATA": str(tmp_path / "data")}
    return subprocess.run(["bash", str(SCRIPT), "--model", "m", "--ui-linux", "/ui", "--work", str(tmp_path / "w"), *args],
                          env=env, capture_output=True, text=True)


def test_release_eval_passes_and_blocks_on_the_comparison(tmp_path):
    base = result([1] * 2, index=index.INDEX["version"])
    ok = release_eval(tmp_path, baseline=base)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "no regression found" in ok.stdout and "next baseline" in ok.stdout
    # Two tasks cannot show a regression, so a different task list stands in for a failed comparison.
    other = release_eval(tmp_path, passed=(1, 1, 1))
    assert other.returncode == 2 and "not comparable" in other.stdout


def test_release_eval_needs_a_matching_saved_result(tmp_path):
    none = release_eval(tmp_path, "--check")
    assert none.returncode == 2 and "--record" in none.stderr
    old = release_eval(tmp_path, "--check", baseline=result([1, 1], index="v0"))
    assert old.returncode == 2 and "record a new one" in old.stderr
    assert release_eval(tmp_path, "--check", baseline=result([1, 1], index=index.INDEX["version"])).returncode == 0
    assert not (tmp_path / "w").exists()


def test_release_eval_dry_run_runs_nothing(tmp_path):
    r = release_eval(tmp_path, "--dry-run", "--candidate-venv", "/venv")
    assert r.returncode == 0, r.stderr
    assert "index.py run --model m --like" in r.stdout and "index.py compare" in r.stdout
    assert not (tmp_path / "w").exists()
