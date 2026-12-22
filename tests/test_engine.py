"""LocalCode's own engine: which launches use it, and the command it gets."""
from __future__ import annotations

from pathlib import Path

import pytest

from localcode import engine

QWEN4 = {"architecture": "qwen4exp", "n_layers": 41, "n_mtp_layers": 1}


@pytest.fixture
def ready(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "package", lambda: tmp_path / "pkg")
    monkeypatch.setattr(engine, "supported_mac", lambda: True)
    models = tmp_path / "share/models"
    draft = engine.draft_dir(models, engine.MODELS[0])
    draft.mkdir(parents=True)
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors").write_text("x")
    return models


def _cmd(*extra: str) -> list[str]:
    return ["llama-server", "--host", "127.0.0.1", "--port", "9", "--ctx-size", "65536", "--alias", "a", "--api-key", "k", *extra]


def test_command_carries_the_launch_decisions(ready):
    cmd = engine.command(_cmd("--reasoning", "off", "--parallel", "2", "--sleep-idle-seconds", "900", "--mmproj", "/m/v.gguf",
                              "--cache-disk", "/c/x", "--cache-disk-max-size", "2048"), ready / "q.gguf", ready, QWEN4)
    pairs = dict(zip(cmd, cmd[1:]))
    assert pairs["--max-context"] == "65536" and pairs["--port"] == "9" and pairs["--served-model-name"] == "a"
    assert pairs["--api-key"] == "k" and pairs["--default-reasoning-effort"] == "none"
    assert pairs["--max-concurrent-requests"] == "2" and pairs["--idle-release"] == "900s"
    assert pairs["--mmproj"] == "/m/v.gguf" and "--language-only" not in cmd
    assert pairs["--cache-dir"] == "/c/x/engine" and pairs["--max-cache-disk"] == "2048M" and "--persistent-cache" in cmd
    assert cmd[1] == f"SPLASH_DATA_DIR={ready.parent / 'engine'}"


def test_plain_launch_keeps_thinking_and_caches_nothing_on_disk(ready):
    cmd = engine.command(_cmd(), ready / "q.gguf", ready, QWEN4)
    assert "--default-reasoning-effort" not in cmd and "--language-only" in cmd
    assert dict(zip(cmd, cmd[1:]))["--max-cache-disk"] == "0"


def test_a_template_effort_is_passed_on(ready):
    cmd = engine.command(_cmd("--chat-template-kwargs", '{"reasoning_effort":"low"}'), ready / "q.gguf", ready, QWEN4)
    assert dict(zip(cmd, cmd[1:]))["--default-reasoning-effort"] == "low"


@pytest.mark.parametrize("meta", [None, {}, {"architecture": "gemma4", "n_layers": 48}, {**QWEN4, "n_layers": 60}])
def test_other_models_stay_on_llama_cpp(ready, meta):
    assert engine.command(_cmd(), ready / "q.gguf", ready, meta) is None


def test_split_experts_missing_or_partial_drafter_old_mac_stay_on_llama_cpp(ready, monkeypatch):
    assert engine.command(_cmd("--n-cpu-moe", "8"), ready / "q.gguf", ready, QWEN4) is None
    draft = engine.draft_dir(ready, engine.MODELS[0])
    (draft / "b.safetensors.part").write_text("")
    assert engine.command(_cmd(), ready / "q.gguf", ready, QWEN4) is None
    (draft / "b.safetensors.part").unlink()
    monkeypatch.setattr(engine, "supported_mac", lambda: False)
    assert engine.command(_cmd(), ready / "q.gguf", ready, QWEN4) is None


@pytest.mark.parametrize(("version", "chip", "ok"), [("26.4", "m3", True), ("26.3.1", "m5", False), ("27.0", "m2", False), ("", "", False)])
def test_supported_mac(monkeypatch, version, chip, ok):
    from types import SimpleNamespace
    monkeypatch.setattr(engine.platform, "mac_ver", lambda: (version, ("", "", ""), ""))
    monkeypatch.setattr("localcode.chip.detect_chip", lambda *a: SimpleNamespace(generation=chip))
    assert engine.supported_mac() is ok


def test_a_context_past_the_models_limit_is_lowered_to_it(ready):
    model = next(m for m in engine.MODELS if m.architecture == "inkling2_loop")
    draft = engine.draft_dir(ready, model)
    draft.mkdir(parents=True)
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors").write_text("x")
    cmd = _cmd()
    cmd[cmd.index("--ctx-size") + 1] = "1048576"
    out = engine.command(cmd, ready / "i.gguf", ready, {"architecture": "inkling2_loop", "n_layers": 24})
    assert dict(zip(out, out[1:]))["--max-context"] == "1010000"
