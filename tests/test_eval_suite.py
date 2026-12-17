"""The Inspect AI suite must cover every model task on disk, without loading a model."""
from pathlib import Path

import pytest

pytest.importorskip("inspect_ai")
ROOT = Path(__file__).resolve().parents[1]


def test_every_task_directory_is_a_sample_of_exactly_one_task():
    import tomllib

    from localcode_evals.suite import regression, samples, tracking

    on_disk = {d.name: tomllib.loads((d / "task.toml").read_text()) for d in (ROOT / "evals/tasks").iterdir() if (d / "task.toml").is_file()}
    model_tasks = {name for name, meta in on_disk.items() if "kind=check" not in meta.get("notes", "")}
    reg = {s.id for s in regression().dataset}
    trk = {s.id for s in tracking().dataset}
    assert reg and trk and not (reg & trk)
    assert reg | trk == model_tasks
    one = samples(ids="fix-one-bug")[0]
    assert "app/calc.py" in one.files and one.metadata["purpose"] == "regression"
    with pytest.raises(ValueError):
        samples(ids="no-such-task")


def test_model_provider_names_a_gguf_and_refuses_to_generate():
    import asyncio

    from inspect_ai.model import get_model

    model = get_model("localcode/some-model")
    assert model.name == "some-model" and model.api.__class__.__name__ == "LocalCodeAPI"
    with pytest.raises(Exception):
        asyncio.run(model.generate("hi"))


def test_gate_reads_inspect_logs(tmp_path):
    import subprocess
    import sys

    from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
    from inspect_ai.scorer import Score

    def log(path, passed, prompt="x"):
        samples = [EvalSample(id="fix", epoch=1, input=prompt, target="t", metadata={"purpose": "regression"},
                              scores={"hidden_tests": Score(value="C" if passed else "I"),
                                      "measurements": Score(value={"decode_tps": 50.0, "steps": 3.0, "wall_s": 9.0})})]
        write_eval_log(EvalLog(status="success", eval=EvalSpec(created="2026-01-01T00:00:00+00:00", task="regression", dataset=EvalDataset(),
                                                                model="localcode/m", config=EvalConfig()), samples=samples), str(path))
    log(tmp_path / "b.eval", True); log(tmp_path / "ok.eval", True); log(tmp_path / "bad.eval", False)
    run = lambda c: subprocess.run([sys.executable, str(ROOT / "evals/gate.py"), str(tmp_path / "b.eval"), str(tmp_path / c)], capture_output=True, text=True)
    assert run("ok.eval").returncode == 0
    assert run("bad.eval").returncode == 1
    log(tmp_path / "other.eval", True, prompt="private diagnostic variation")
    mismatch = run("other.eval")
    assert mismatch.returncode == 1
    assert "prompt mismatch" in mismatch.stderr
    assert "private diagnostic variation" not in mismatch.stderr + mismatch.stdout


def _harnessbench_task(root, tid, **extra):
    import yaml

    d = root / "tasks" / tid
    (d / "workspace/in").mkdir(parents=True); (d / "tests/reference").mkdir(parents=True)
    (d / "task.yaml").write_text(yaml.safe_dump({"task_id": tid, "domain": "Software Engineering", "difficulty": "hard", "timeout_sec": 7200, **extra}))
    (d / "instruction.md").write_text("Write out.txt"); (d / "workspace/in/a.txt").write_text("a")
    (d / "tests/cases.yaml").write_text("x"); (d / "tests/test_outcome.py").write_text("x")
    return d


def test_harnessbench_refuses_missing_or_old_data_and_never_fetches(tmp_path, monkeypatch):
    from localcode_evals import benchmarks

    monkeypatch.setattr(benchmarks, "DATA", tmp_path)
    with pytest.raises(benchmarks.MissingData, match="Nothing is downloaded"):
        benchmarks.harnessbench_samples()
    (tmp_path / "harness-bench/tasks").mkdir(parents=True)          # a checkout from before 3.0
    with pytest.raises(benchmarks.MissingData, match="3.0"):
        benchmarks.harnessbench_samples()


def test_harnessbench_samples_from_local_data(tmp_path, monkeypatch):
    from localcode_evals import benchmarks

    monkeypatch.setattr(benchmarks, "DATA", tmp_path)
    root = tmp_path / "harness-bench"
    (root / "src/harnessbench/grading").mkdir(parents=True); (root / "src/harnessbench/grading/outcome_cases.py").write_text("")
    plain = _harnessbench_task(root, "001-a")
    image = _harnessbench_task(root, "002-b"); (image / "environment").mkdir(); (image / "environment/Dockerfile").write_text("FROM x")
    hooked = _harnessbench_task(root, "003-c"); (hooked / "environment").mkdir(); (hooked / "environment/hooks.py").write_text("")
    data, left_out = benchmarks.harnessbench_samples()
    assert [s.id for s in data] == ["001-a"] and data[0].files == {"in/a.txt": str(plain / "workspace/in/a.txt")}
    assert left_out == {"needs a container image": 1, "needs setup hooks or a service": 1}
    # the local default budget is shorter than the benchmark's; the official one is recorded and can be asked for
    assert data[0].metadata["budget_seconds"] == benchmarks.LOCAL_BUDGET_SECONDS and data[0].metadata["official_timeout_sec"] == 7200
    assert benchmarks.harnessbench_samples(budget_seconds=7200)[0][0].metadata["budget_seconds"] == 7200
    assert benchmarks.harnessbench_samples(domains="Finance")[0] == [] and len(benchmarks.harnessbench_samples(domains="software")[0]) == 1


def test_workspace_paths_are_readable_and_unique(tmp_path, monkeypatch):
    import asyncio

    from localcode_evals.workspace import WorkspaceSandbox

    monkeypatch.setenv("LOCALCODE_EVALS_WORKROOT", str(tmp_path))
    make = lambda: asyncio.run(WorkspaceSandbox.sample_init("regression", None, {"id": "fix-one-bug"}))["default"]
    first, second = make(), make()
    # a name a model can copy: the sample id and a counter, nothing random
    assert Path(first.directory.name) == tmp_path.resolve() / "fix-one-bug-1"
    assert Path(second.directory.name) == tmp_path.resolve() / "fix-one-bug-2"
    assert asyncio.run(first.exec(["pwd", "-P"])).stdout.strip() == first.directory.name
    first.directory.cleanup()
    assert not Path(first.directory.name).exists() and Path(second.directory.name).is_dir()


def test_agent_does_not_inherit_evaluator_imports():
    from localcode_evals.agent import clean_environ

    assert clean_environ({"PATH": "/bin", "PYTHONPATH": "/evals", "LOCALCODE_CONTEXT": "custom"}) == {"PATH": "/bin"}


def test_harnessbench_prompt_uses_actual_mount_only_for_workspace_paths(tmp_path):
    from localcode_evals.agent import benchmark_prompt

    text = "Work in `/workspace/repo`. See '/workspace', /workspace-old, /opt/workspace/x and https://workspace/x."
    assert benchmark_prompt(text, tmp_path) == (
        f"Work in `{tmp_path}/repo`. See '{tmp_path}', /workspace-old, /opt/workspace/x and https://workspace/x."
    )


@pytest.mark.parametrize("overrides,expected", [({}, "minimal"), ({"LOCALCODE_CONTEXT": "full"}, "full")])
def test_trial_uses_interactive_context_default(monkeypatch, tmp_path, overrides, expected):
    import shutil
    from localcode_evals import agent

    monkeypatch.setattr(agent, "MODELS_DIR", tmp_path)
    monkeypatch.setenv("LOCALCODE_CONTEXT", "full")
    rt = object.__new__(agent.Runtime)
    rt.ram_gb, rt.overrides = None, overrides
    rt._prepare()
    try:
        assert rt.base_env["LOCALCODE_CONTEXT"] == expected
    finally:
        shutil.rmtree(rt.home)


def test_harnessbench_grader_interpreter_is_explicit(tmp_path, monkeypatch):
    import asyncio
    import sys
    from types import SimpleNamespace
    from localcode_evals import benchmarks

    for bad in ["python", str(tmp_path / "missing"), str(tmp_path)]:
        with pytest.raises(ValueError, match="grader_python"):
            benchmarks.harnessbench_outcome(bad)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    binary = tmp_path / "grader-python"
    binary.symlink_to(sys.executable)
    calls = []

    async def current_workspace():
        return workspace

    async def run(cmd, **kwargs):
        calls.append(cmd[0])
        return SimpleNamespace(stdout='HARNESSBENCH_RESULT {"task_success":true,"outcome_score":1}')

    monkeypatch.setattr(benchmarks, "sandbox", lambda: SimpleNamespace(exec=run))
    monkeypatch.setattr(benchmarks, "workspace_dir", current_workspace)
    monkeypatch.setattr(benchmarks, "harnessbench_root", lambda: tmp_path)
    state = SimpleNamespace(metadata=dict(task_dir="a", outcome_test="b", cases_file="c"), output=None)
    for python in [None, str(binary)]:
        asyncio.run(benchmarks.harnessbench_outcome(python)(state, None))
    assert calls == [sys.executable, str(binary)]


def test_completed_compactions_are_read_only_and_ignore_incomplete_summaries(tmp_path):
    import sqlite3
    from contextlib import closing
    from localcode_evals.agent import completed_compactions

    path = tmp_path / "eval #1.db"
    assert completed_compactions(path) is None and not path.exists()
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE session_message(type TEXT, data TEXT)")
        assert completed_compactions(path) == 0
        db.executemany("INSERT INTO session_message VALUES (?, ?)", [
            ("assistant", '{"status":"completed"}'), ("compaction", '{"status":"failed"}'),
            ("compaction", '{"status":"running"}'), ("compaction", '{"status":"completed"}'),
        ])
        db.commit()
        assert completed_compactions(path) == 1




def test_harnessbench_speed_gate_uses_task_success_instead_of_partial_credit(tmp_path):
    import subprocess
    import sys

    from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
    from inspect_ai.scorer import Score

    spec = EvalSpec(created="2026-01-01T00:00:00+00:00", task="harnessbench", dataset=EvalDataset(),
                    model="localcode/m", config=EvalConfig())
    paths = [tmp_path / name for name in ("base.eval", "candidate.eval")]
    for path, times in zip(paths, [(10, 80), (12, 1)]):
        samples = [
            EvalSample(id=str(i), epoch=1, input="x", target="t", scores={
                "harnessbench_outcome": Score(value={"task_success": float(i == 0), "outcome_score": 0.95}),
                "measurements": Score(value={"wall_s": float(wall)}),
            }) for i, wall in enumerate(times)
        ]
        write_eval_log(EvalLog(status="success", eval=spec, samples=samples), str(path))
    result = subprocess.run([sys.executable, str(ROOT / "evals/gate.py"), *paths,
                             "--set", "all", "--require-task-speedup"], capture_output=True, text=True)
    assert result.returncode == 1
    assert "shared pass time 10.0s -> 12.0s" in result.stdout


@pytest.mark.parametrize("flag", ["runtime_failed", "timed_out"])
def test_speed_gate_excludes_incomplete_trials_even_with_perfect_files(tmp_path, flag):
    import subprocess
    import sys

    from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
    from inspect_ai.scorer import Score

    spec = EvalSpec(created="2026-01-01T00:00:00+00:00", task="harnessbench", dataset=EvalDataset(),
                    model="localcode/m", config=EvalConfig())
    paths = [tmp_path / name for name in ("base.eval", "candidate.eval")]
    for i, path in enumerate(paths):
        samples = [
            EvalSample(id=task, epoch=1, input="x", target="t", scores={
                "harnessbench_outcome": Score(value={"task_success": 1.0, "outcome_score": 1.0}),
                "measurements": Score(value={"wall_s": 1.0 if i else 10.0},
                                      metadata={flag: bool(i and task == "incomplete")}),
            }) for task in ("completed", "incomplete")
        ]
        write_eval_log(EvalLog(status="success", eval=spec, samples=samples), str(path))
    result = subprocess.run([sys.executable, str(ROOT / "evals/gate.py"), *paths,
                             "--set", "all", "--require-task-speedup"], capture_output=True, text=True)
    assert result.returncode == 1
    assert "shared passes 1/2, lost 1, gained 0" in result.stdout




def test_gate_takes_power_from_the_bench_mac_state(tmp_path):
    import subprocess
    import sys

    from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
    from inspect_ai.scorer import Score

    def log(path, source):
        samples = [EvalSample(id="fix", epoch=1, input="x", target="t", metadata={"purpose": "regression"},
                              scores={"bench_tests": Score(value="C"),
                                      "measurements": Score(value={"decode_tps": 50.0, "wall_s": 9.0})})]
        write_eval_log(EvalLog(status="success", eval=EvalSpec(created="2026-01-01T00:00:00+00:00", task="fresh_codegen", dataset=EvalDataset(),
                                                                model="localcode/m", config=EvalConfig(),
                                                                metadata={"mac_before": {"power_source": source}}),
                               samples=samples), str(path))
    log(tmp_path / "a.eval", "ac"); log(tmp_path / "b.eval", "ac"); log(tmp_path / "c.eval", "battery")
    run = lambda x, y: subprocess.run([sys.executable, str(ROOT / "evals/gate.py"), str(tmp_path / x), str(tmp_path / y)],
                                      capture_output=True, text=True).stdout
    assert "power source unreported" not in run("a.eval", "b.eval")
    assert "power mismatch" in run("a.eval", "c.eval")


def test_a_reply_cut_off_at_the_token_cap_fails(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from localcode_evals import suite

    class Box:
        async def exec(self, cmd, **kw):
            return SimpleNamespace(returncode=0, stdout="/ws\n", stderr="")

        async def read_file(self, name):
            return '{"pass": true, "notes": "tests ran"}'

    monkeypatch.setattr(suite, "sandbox", lambda: Box())

    def grade(metrics):
        store = {"metrics": metrics}
        state = SimpleNamespace(store=SimpleNamespace(get=lambda k, d=None: store.get(k, d)), metadata={"task_dir": "/t"},
                                output=SimpleNamespace(completion="code"))
        return asyncio.run(suite.hidden_tests()(state, None))

    assert grade({}).value == "C"
    cut = grade({"truncated": True})
    assert cut.value == "I" and "token cap" in cut.explanation
