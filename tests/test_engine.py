"""LocalCode's own engine: which launches use it, and the command it gets."""
from __future__ import annotations

from pathlib import Path

import pytest

from localcode import engine

QWEN4 = {"architecture": "qwen4exp", "n_layers": 41, "n_mtp_layers": 1}


@pytest.fixture
def ready(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "package", lambda: tmp_path / "pkg")
    monkeypatch.setattr(engine, "mac_problem", lambda: "")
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


@pytest.mark.parametrize("meta", [None, {}, {"architecture": "gemma4", "n_layers": 20}, {**QWEN4, "n_layers": 60}])
def test_other_models_stay_on_llama_cpp(ready, meta):
    assert engine.command(_cmd(), ready / "q.gguf", ready, meta) is None


def test_split_experts_missing_or_partial_drafter_old_mac_stay_on_llama_cpp(ready, monkeypatch):
    assert engine.command(_cmd("--n-cpu-moe", "8"), ready / "q.gguf", ready, QWEN4) is None
    draft = engine.draft_dir(ready, engine.MODELS[0])
    (draft / "b.safetensors.part").write_text("")
    assert engine.command(_cmd(), ready / "q.gguf", ready, QWEN4) is None
    (draft / "b.safetensors.part").unlink()
    monkeypatch.setattr(engine, "mac_problem", lambda: "too old")
    assert engine.command(_cmd(), ready / "q.gguf", ready, QWEN4) is None


@pytest.mark.parametrize(("version", "chip", "says"), [
    ("26.4", "m3", ""), ("27.3.1", "m5", ""), ("26.3.1", "m5", "runs macOS 26.3.1"), ("15.6.1", "m4", "needs macOS 26.4 or newer"),
    ("27.0", "m2", "has an M2 chip"), ("27.0", "", "not recognised"), ("", "m4", "unknown version")])
def test_a_mac_that_cannot_run_it_is_told_why(monkeypatch, version, chip, says):
    from types import SimpleNamespace
    monkeypatch.setattr(engine, "_macos", lambda: version)
    monkeypatch.setattr(engine, "package", lambda: Path("/pkg"))
    monkeypatch.setattr("localcode.chip.detect_chip", lambda *a: SimpleNamespace(generation=chip))
    assert (says in engine.mac_problem()) if says else engine.mac_problem() == ""
    monkeypatch.setattr(engine, "package", lambda: None)
    assert engine.mac_problem()


@pytest.mark.parametrize(("stored", "on"), [(None, False), ("{", False), ("{}", False), ('{"experimental":{"enabled":true}}', False),
                                            ('{"experimental":{"engine":true}}', True)])
def test_it_is_off_until_switched_on_in_settings(tmp_path, monkeypatch, stored, on):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    if stored is not None:
        (tmp_path / "localcode-agent").mkdir()
        (tmp_path / "localcode-agent/cli.json").write_text(stored)
    assert engine.enabled() is on


def test_each_model_left_on_llama_cpp_has_a_reason(ready):
    assert "does not support this model" in engine.problem(_cmd(), ready, {"architecture": "x", "n_layers": 1})
    assert "too big" in engine.problem(_cmd("--n-cpu-moe", "8"), ready, QWEN4)
    assert "drafter" in engine.problem(_cmd(), ready, {"architecture": "gemma4", "n_layers": 30})
    assert engine.problem(_cmd(), ready, QWEN4) == ""


def _supervisor(tmp_path, monkeypatch, on=True):
    from localcode.ui import supervisor
    sup = supervisor.Supervisor.__new__(supervisor.Supervisor)
    sup.models_dir = tmp_path
    monkeypatch.setattr(engine, "enabled", lambda: on)
    monkeypatch.setattr("localcode.runtime.LocalCodeRuntimeGateway._gguf_kv_meta", lambda *a: QWEN4)
    return sup


def test_the_supervisor_keeps_the_reason_for_llama_cpp(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "mac_problem", lambda: "This Mac runs macOS 15.")
    sup = _supervisor(tmp_path, monkeypatch)
    assert sup._own_engine(_cmd(), tmp_path / "q.gguf") is None and sup.engine_note == "This Mac runs macOS 15."
    off = _supervisor(tmp_path, monkeypatch, on=False)
    assert off._own_engine(_cmd(), tmp_path / "q.gguf") is None and off.engine_note == ""


def test_a_failed_engine_is_reported_with_the_model(tmp_path, monkeypatch):
    sup = _supervisor(tmp_path, monkeypatch)
    sup._engine_failed("Qwen4", "crashed on this model")
    assert sup.engine_notice.startswith("Qwen4: ") and "llama.cpp" in sup.engine_note


@pytest.mark.parametrize("fits, llama, slots, small", [
    (7_153, 16_384, 1, True), (37_713, 65_536, 1, False), (16_384, 65_536, 1, False),
    (8_192, 8_192, 1, False), (7_153, 32_768, 2, True)])
def test_a_chat_too_short_to_work_in_goes_back_to_llama_cpp(tmp_path, monkeypatch, fits, llama, slots, small):
    sup = _supervisor(tmp_path, monkeypatch)
    sup.ctx, sup.slots = fits, slots
    assert sup._engine_ctx_too_small(["llama-server", "--ctx-size", str(llama)]) is small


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


@pytest.mark.parametrize("meta", [{"architecture": "gemma4", "n_layers": 30}, {"architecture": "nemochonk", "n_layers": 40}])
def test_mtp_models_draft_with_the_file_llama_cpp_uses(ready, meta):
    out = engine.command(_cmd("--model-draft", "/m/mtp.gguf"), ready / "g.gguf", ready, meta)
    assert dict(zip(out, out[1:]))["--mtp-model"] == "/m/mtp.gguf" and "--draft-model" not in out
    assert ("--mtp-depth" in out) == (meta["architecture"] == "nemochonk")
    assert engine.command(_cmd(), ready / "g.gguf", ready, meta) is None


@pytest.mark.parametrize("meta", [{"architecture": "cohere2moe", "n_layers": 49}, {"architecture": "kolibri1", "n_layers": 50}])
def test_models_without_a_drafter_run_without_one(ready, meta):
    out = engine.command(_cmd("--model-draft", "/m/mtp.gguf"), ready / "n.gguf", ready, meta)
    assert out and "--mtp-model" not in out and "--draft-model" not in out


def test_muse_generations_take_their_own_drafter():
    muse = {"architecture": "muse-glimmer", "n_layers": 52}
    assert "1.5" in engine.model_for({**muse, "n_ctx_train": 1_048_576}).draft_repo
    assert "1.5" not in engine.model_for({**muse, "n_ctx_train": 131_072}).draft_repo


def test_a_model_it_cannot_see_with_starts_without_images(ready):
    nemo = {"architecture": "nemochonk", "n_layers": 40, "n_ctx_train": 1_048_576}
    cmd = engine.command(_cmd("--mmproj", "/m/v.gguf", "--model-draft", "/m/mtp.gguf"), ready / "n.gguf", ready, nemo)
    assert "--language-only" in cmd and "--mmproj" not in cmd


@pytest.fixture
def release(tmp_path, monkeypatch):
    """An archive as scripts/pack_engine.sh makes it, served from disk, on a Mac that can run it."""
    import hashlib
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        entry = tarfile.TarInfo("localcode_engine/engine/splash")
        entry.size, entry.mode = 3, 0o755
        tar.addfile(entry, io.BytesIO(b"bin"))
    (tmp_path / "e.tar.gz").write_bytes(buf.getvalue())
    made = engine.Release("7", (tmp_path / "e.tar.gz").as_uri(), len(buf.getvalue()), hashlib.sha256(buf.getvalue()).hexdigest())
    monkeypatch.setattr(engine, "RELEASE", made)
    monkeypatch.setattr(engine, "install_dir", lambda: tmp_path / "engine-app")
    monkeypatch.setattr(engine, "_unsupported", lambda: "")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    return made


def _wait_for_install():
    import time
    for _ in range(200):
        if not engine.status().get("installing"):
            return engine.status()
        time.sleep(0.02)
    raise AssertionError("still installing")


def test_the_engine_is_offered_with_its_size_then_installed(release):
    assert engine.status()["download_mb"] == 1 and "not installed" in engine.mac_problem()
    engine.install()
    assert _wait_for_install() == {"problem": ""} and engine.mac_problem() == ""
    assert engine.package() == engine.install_dir() / "7/localcode_engine"
    assert (engine.package() / "engine/splash").stat().st_mode & 0o111
    assert [p.name for p in engine.install_dir().iterdir()] == ["7"]


def test_an_engine_that_is_not_the_released_one_is_not_installed(release, monkeypatch):
    monkeypatch.setattr(engine, "RELEASE", release._replace(sha256="0" * 64))
    engine.install()
    assert "checksum" in _wait_for_install()["error"] and engine.package() is None
    assert not list(engine.install_dir().iterdir())


def test_nothing_is_downloaded_on_a_mac_that_cannot_run_it(release, monkeypatch):
    monkeypatch.setattr(engine, "_unsupported", lambda: "too old")
    assert engine.install() == {"problem": "too old"} and not engine.install_dir().exists()


def test_a_missing_drafter_is_offered_only_with_the_engine_on(ready, monkeypatch):
    monkeypatch.setattr(engine, "enabled", lambda: True)
    assert engine.missing_draft(ready, QWEN4) is None   # it is there
    (engine.draft_dir(ready, engine.MODELS[0]) / "config.json").unlink()
    assert engine.missing_draft(ready, QWEN4) is engine.MODELS[0]
    monkeypatch.setattr(engine, "enabled", lambda: False)
    assert engine.missing_draft(ready, QWEN4) is None


def test_a_drafter_counts_only_once_its_checked_config_is_written(tmp_path, monkeypatch):
    import hashlib
    import io
    model = engine.MODELS[0]._replace(config_sha256=hashlib.sha256(b"{}").hexdigest())

    def download(choice, on_progress, cancel_event, dest):
        assert (choice.sha256, choice.size_bytes, choice.revision) == (model.sha256, model.size_bytes, model.revision)
        dest.write_text("x")
        return True, str(dest)
    monkeypatch.setattr("localcode.bootstrap.download_model", download)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: io.BytesIO(b"other"))
    assert engine.download_draft(tmp_path, model)[0] is False and not engine.draft_ready(engine.draft_dir(tmp_path, model))
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: io.BytesIO(b"{}"))
    assert engine.download_draft(tmp_path, model)[0] is True and engine.draft_ready(engine.draft_dir(tmp_path, model))


def test_switching_the_engine_reloads_the_loaded_model(monkeypatch):
    from localcode.ui.supervisor import Supervisor
    sup = Supervisor.__new__(Supervisor)
    monkeypatch.setattr(engine, "mac_problem", lambda: "")
    sup._engine_on = False
    monkeypatch.setattr(engine, "enabled", lambda: True)
    assert sup._engine_switched()
    monkeypatch.setattr(engine, "mac_problem", lambda: "too old")
    assert not sup._engine_switched()
    monkeypatch.setattr(engine, "enabled", lambda: False)
    assert not sup._engine_switched()
    sup._engine_on = True
    assert sup._engine_switched()


def test_the_switch_restarts_the_loaded_model_only_when_that_changes_its_engine(tmp_path, monkeypatch):
    from types import SimpleNamespace
    sup = _supervisor(tmp_path, monkeypatch)
    asked = []
    sup.current, sup.state, sup._engine_on, sup.engine = "Qwen4", {"state": "ready"}, False, "llama.cpp"
    sup._current_group = lambda: SimpleNamespace(key="qwen-4")
    sup._model_path = lambda alias: tmp_path / "Qwen4-00001-of-00002.gguf"
    sup.select = lambda *a, **k: asked.append((*a, *k)) or {"ok": True, "model": "Qwen4", "state": "loading"}
    monkeypatch.setattr(engine, "mac_problem", lambda: "")
    monkeypatch.setattr(engine, "missing_draft", lambda *a: SimpleNamespace(size_gb=0.8))
    monkeypatch.setattr(engine, "model_for", lambda *a: SimpleNamespace())
    sup._engine_draft = lambda *a: None
    assert "no memory left" in sup.engine_reload()["message"] and not asked
    sup._engine_draft = lambda *a: SimpleNamespace(size_gb=0.8)
    assert sup.engine_reload() == {"model": "Qwen4", "drafter_gb": 0.8} and not asked
    assert sup.engine_reload(True)["model"] == "Qwen4" and asked.pop()[-1] == "with_drafter"
    monkeypatch.setattr(engine, "missing_draft", lambda *a: None)
    assert sup.engine_reload() == {"model": "Qwen4", "state": "loading"}
    assert asked == [("qwen-4", "Qwen4-00001-of-00002.gguf")]
    sup.select = lambda *a: {"error": "busy", "force_required": True}
    assert sup.engine_reload() == {"waiting": "reply"}
    sup.state = {"state": "loading"}
    assert sup.engine_reload() == {"waiting": "load"}
    sup.state, sup._engine_on = {"state": "ready"}, True   # loaded after the switch: nothing to restart
    assert sup.engine_reload() == {"model": "Qwen4", "state": "ready"}
    monkeypatch.setattr(engine, "enabled", lambda: False)   # off again: it never left llama.cpp
    sup._engine_on = True
    assert sup.engine_reload() == {"message": ""}
