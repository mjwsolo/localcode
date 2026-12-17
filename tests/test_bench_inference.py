"""The inference bench end to end on loopback against the fake endpoint: no model, no GPU."""
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))
pytest.importorskip("localcode_bench")


def test_extract_code_prefers_the_longest_block_in_the_right_language():
    from localcode_bench.inference.client import extract_code
    reply = "Here:\n```text\nnot code\n```\n```python\nx = 1\ny = 2\n```\n```python\nz = 3\n```"
    assert extract_code(reply, "py") == "x = 1\ny = 2\n"
    assert extract_code("plain body", "js") == "plain body\n"


def test_contamination_rules():
    from localcode_bench import macstate
    clean = {"power_source": "ac", "cpu_speed_limit_pct": 100, "swap_used_mb": 100, "other_gpu_processes": []}
    assert macstate.contamination(clean, clean) == []
    hot = {**clean, "cpu_speed_limit_pct": 80}
    assert any("heat" in w for w in macstate.contamination(clean, hot))
    assert any("swap" in w for w in macstate.contamination(clean, {**clean, "swap_used_mb": 3000}))
    assert macstate.contamination({**clean, "other_gpu_processes": ["llama-server"]}, clean, own_engines=1) == []
    assert macstate.contamination({**clean, "other_gpu_processes": ["llama-server"]}, clean) != []
    batt = {**clean, "power_source": "battery"}
    assert "the two arms ran on different power sources" in macstate.pair_contamination(
        {"before": clean, "after": clean}, {"before": batt, "after": batt})
    assert macstate.tier_of(18) == 16 and macstate.tier_of(36) == 32 and macstate.tier_of(128) == 128


def test_abba_order():
    from localcode_bench.run import Arm, abba
    a, b = Arm("A", "m"), Arm("B", "m")
    assert [x.label for x in abba(a, b, 3)] == ["A", "B", "B", "A", "A", "B"]


@pytest.fixture()
def fake(tmp_path):
    from localcode_bench import families as fam
    from localcode_bench.inference.fake_server import Server, answers, make_handler
    root = tmp_path / "tasks"
    fam.materialize(root, "test-seed", ["fresh_codegen"])
    servers = {}

    def start(mode):
        srv = Server(("127.0.0.1", 0), make_handler(answers(root, mode), mode))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers[mode] = srv
        return f"http://127.0.0.1:{srv.server_address[1]}"
    yield start
    for s in servers.values():
        s.shutdown()


def test_chat_reads_server_timings(fake):
    from localcode_bench.inference.client import chat
    r = chat(fake("oracle"), "fake", "hello", max_tokens=64, ignore_eos=True)
    assert r.error is None and r.server_timings and r.decode_tps == 50.0 and r.prefill_tps == 2000.0
    assert r.completion_tokens == 64 and r.draft_acceptance == pytest.approx(0.5) and r.ttft_s is not None


def test_inspect_tasks_and_report(fake, tmp_path, monkeypatch):
    pytest.importorskip("inspect_ai")
    pytest.importorskip("scipy")
    from inspect_ai import eval as inspect_eval
    from localcode_bench import report
    from localcode_evals import bench_tasks
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALCODE_EVALS_WORKROOT", str(tmp_path / "work"))
    logs = tmp_path / "logs"
    for arm, mode in (("A", "oracle"), ("B", "wrong")):
        url = fake(mode)
        pos = 0 if arm == "A" else 1
        meta = {"bench_arm": arm, "bench_position": pos, "mac_before": {"power_source": "ac"}, "mac_after": {"power_source": "ac"}}
        for name, args in (("fresh_codegen", {"seed": "test-seed"}), ("engine_speed", {"sizes": "512"})):
            [log] = inspect_eval(getattr(bench_tasks, name)(endpoint=url, **args), model="localcode/fake", epochs=2,
                                 log_dir=str(logs / arm / name), metadata=meta, display="none")
            assert log.status == "success"
            if name.endswith("fresh_codegen"):
                acc = log.results.scores[0].metrics["accuracy"].value
                assert acc == (1.0 if mode == "oracle" else 0.0)
    rows = report.load(logs)
    assert {r.task for r in rows} == {"fresh_codegen", "engine_speed"}
    cmp = report.compare([r for r in rows if r.task == "fresh_codegen"], margin=0.05)
    assert cmp["verdict"] == "inferior" and cmp["matched_trials"] == 18
    text = report.render(rows, gate=True)
    assert "inferior" in text and "decode" in text and "gate.py" in text and "RESULT: BLOCKED" in text
    if __import__("importlib").util.find_spec("mlflow"):
        from localcode_bench import tracking
        ids = tracking.log_run(rows, f"sqlite:///{tmp_path / 'mlflow.db'}")
        assert len(ids) == 4                                    # 2 tasks x 2 arms
        assert list((tmp_path / "mlartifacts").rglob("*.eval"))  # the Inspect logs ride along as artifacts


def test_an_idle_ollama_daemon_is_not_a_model_engine(monkeypatch):
    from localcode_bench import macstate
    table = {"pid=,args=": "11 /usr/local/bin/ollama serve\n12 /usr/local/bin/llama-server -m x.gguf\n",
             "pid=,comm=": "11 /usr/local/bin/ollama\n12 /usr/local/bin/llama-server\n"}
    monkeypatch.setattr(macstate, "_out", lambda cmd: table.get(cmd[-1], ""))
    assert macstate.gpu_processes() == ["llama-server"]
    table["pid=,args="] += "13 /usr/local/bin/ollama runner --model blob\n"
    table["pid=,comm="] += "13 /usr/local/bin/ollama\n"
    assert macstate.gpu_processes() == ["llama-server", "ollama"]
