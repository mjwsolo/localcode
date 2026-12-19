"""Idle unload, the shared Hugging Face cache, "Recommended for this Mac" and LocalCode for other
programs (localcode run, localcode mcp serve)."""
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from localcode import bootstrap, hf_community, model_files
from localcode.hf_quants import Quant


# ---------------------------------------------------------------- idle unload

def test_idle_unload_only_on_small_macs():
    from localcode.model_config import IDLE_UNLOAD_MAX_RAM_GB, IDLE_UNLOAD_SECONDS
    from localcode.ui.server_cmd import idle_unload_seconds
    assert idle_unload_seconds(16) == IDLE_UNLOAD_SECONDS > 0
    assert idle_unload_seconds(IDLE_UNLOAD_MAX_RAM_GB) == IDLE_UNLOAD_SECONDS
    assert idle_unload_seconds(48) == 0
    assert idle_unload_seconds(128) == 0


def _sup(tmp_path):
    from localcode.ui.supervisor import Supervisor
    import threading
    s = Supervisor.__new__(Supervisor)
    s.__dict__.update(port=1, proc=None, _timing=object(), _budget_lock=threading.Lock(), _log_offset=0,
                      _bench_intervals=set(), state={"state": "ready"})
    return s


def test_sleep_state_follows_the_server_log(tmp_path):
    s = _sup(tmp_path)
    s._note_sleep(b"srv  update_slots: all slots are idle\nque start_loop: entering sleeping state\n")
    assert s._sleep == "asleep"
    s._note_sleep(b"que start_loop: exiting sleeping state\nsrv load_model: loading model\n")
    assert s._sleep == "waking"
    s._note_sleep(b"entering sleeping state\nexiting sleeping state\nentering sleeping state\n")
    assert s._sleep == "asleep"


def test_progress_never_wakes_a_sleeping_model(tmp_path, monkeypatch):
    from localcode.ui import supervisor as sv
    s = _sup(tmp_path)
    monkeypatch.setattr(s, "_server_failure", lambda: None)
    monkeypatch.setattr(s, "sleep_state", lambda: "asleep")
    asked = []
    monkeypatch.setattr(sv, "local_urlopen", lambda *a, **k: asked.append(a) or (_ for _ in ()).throw(OSError()))
    assert s.progress() == {"phase": "idle", "sleeping": True}
    assert asked == []   # /slots would have been a task, and a task loads the model again
    monkeypatch.setattr(s, "sleep_state", lambda: "waking")
    assert s.progress()["phase"] == "loading"


# ---------------------------------------------------------------- shared Hugging Face cache

def _hf_snapshot(root: Path, filename: str, content: bytes, sha: str) -> Path:
    repo = root / "models--unsloth--Test-GGUF"
    blob = repo / "blobs" / sha
    blob.parent.mkdir(parents=True)
    blob.write_bytes(content)
    snap = repo / "snapshots" / ("a" * 40)
    snap.mkdir(parents=True)
    (snap / filename).symlink_to(Path("../../blobs") / sha)
    return snap / filename


def test_hf_cache_location_respects_the_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert model_files.hf_hub_cache() == tmp_path / "hf" / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub2"))
    assert model_files.hf_hub_cache() == tmp_path / "hub2"


def test_hf_cache_blob_name_is_its_hash(tmp_path):
    sha = "ab" * 32
    link = _hf_snapshot(tmp_path, "m.gguf", b"GGUF", sha)
    assert model_files.hf_blob_sha(link) == sha
    plain = tmp_path / "plain.gguf"
    plain.write_bytes(b"GGUF")
    assert model_files.hf_blob_sha(plain) is None


def test_pinned_hash_is_read_from_the_blob_without_hashing(tmp_path, monkeypatch):
    sha = "cd" * 32
    link = _hf_snapshot(tmp_path, "m.gguf", b"GGUF", sha)
    monkeypatch.setattr(bootstrap, "_sha256_file", lambda p: pytest.fail("hashed a cache blob"))
    assert bootstrap._matches_pinned_sha(link, sha)
    assert not bootstrap._matches_pinned_sha(link, "ef" * 32)


def test_find_model_reuses_the_hf_copy_only_when_its_hash_matches(tmp_path, monkeypatch):
    content = b"GGUF" + b"\0" * 60
    good, other = "11" * 32, "22" * 32
    models = tmp_path / "models"
    models.mkdir()
    cache = tmp_path / "hub"
    _hf_snapshot(cache, "pinned.gguf", content, other)
    monkeypatch.setattr(model_files, "search_roots", lambda _: [models, cache])
    monkeypatch.setattr(model_files, "_catalog_size", lambda name: len(content))
    monkeypatch.setattr(model_files, "_catalog_sha", lambda name: good)
    # Same name and size, another upload: not this catalog file.
    assert model_files.find_model("pinned.gguf", models) is None
    monkeypatch.setattr(model_files, "_catalog_sha", lambda name: other)
    found = model_files.find_model("pinned.gguf", models)
    assert found is not None and found.name == "pinned.gguf"
    assert found.resolve().name == other


# ---------------------------------------------------------------- recommended for this Mac

def _q(name, gb, label):
    return Quant(name, gb, label, False)


def _row(repo, downloads, arch="qwen3"):
    return {"id": repo, "downloads": downloads, "gguf": {"architecture": arch, "total": 4_000_000_000,
                                                          "chat_template": "{{ tools }} tool_call"}}


def test_recommended_lists_fitting_community_models_most_downloaded_first(monkeypatch):
    monkeypatch.setenv("LOCALCODE_RAM_GB", "16")
    monkeypatch.setattr(hf_community, "support", lambda: {"archs": frozenset({"qwen3", "gemma4"}), "types": {}, "metal": frozenset()})
    from localcode.models_catalog import MODEL_GROUPS
    catalog_repo = MODEL_GROUPS[0].hf_repo
    listings = {
        "unsloth": [_row("unsloth/Small-4B-GGUF", 500), _row("unsloth/Huge-400B-GGUF", 9000),
                    _row(catalog_repo, 99999), _row("unsloth/Embed-GGUF", 800, arch="bert"),
                    _row("unsloth/Coder-9B-MTP-GGUF", 700)],
        "ggml-org": [_row("ggml-org/Tiny-1B-GGUF", 600)],
    }
    quants = {
        "unsloth/Small-4B-GGUF": [_q("Small-4B-Q4_K_M.gguf", 2.5, "Q4_K_M"), _q("Small-4B-Q8_0.gguf", 4.3, "Q8_0"),
                                  _q("Small-4B-BF16.gguf", 8.0, "BF16")],
        "unsloth/Huge-400B-GGUF": [_q("Huge-400B-Q2_K.gguf", 150.0, "Q2_K")],
        "unsloth/Coder-9B-MTP-GGUF": [_q("Coder-9B-Q4_K_M.gguf", 5.5, "Q4_K_M")],
        "ggml-org/Tiny-1B-GGUF": [_q("Tiny-1B-Q8_0.gguf", 1.1, "Q8_0")],
    }
    out = hf_community.recommended(16, listing=lambda author: listings[author], quants_for=lambda r: quants.get(r, []),
                                   projector_for=lambda r: 0.9 if r == "unsloth/Small-4B-GGUF" else 0.0)
    repos = [r["repo"] for r in out["results"]]
    assert repos == ["unsloth/Coder-9B-MTP-GGUF", "ggml-org/Tiny-1B-GGUF", "unsloth/Small-4B-GGUF"]
    small = out["results"][2]
    assert small["label"] == "Q4_K_M" and small["size_gb"] == pytest.approx(3.4)   # roomiest fit, never BF16; projector counted
    assert small["vision"] is True and small["key"] == "hf:unsloth/Small-4B-GGUF"
    assert small["note"] == "Runs with automatic settings"
    assert out["results"][0]["drafter"] is True
    assert all(r["fit"] in ("fits", "tight") for r in out["results"])


def test_recommended_offline_is_an_answer_not_a_crash():
    def down(author):
        raise OSError("offline")
    out = hf_community.recommended(16, listing=down, quants_for=lambda r: [])
    assert out["results"] == [] and out["error"]


def test_supervisor_serves_recommended_in_the_background(monkeypatch):
    import threading
    from localcode.ui.supervisor import Supervisor
    s = Supervisor.__new__(Supervisor)
    s.ram_gb = 16
    done = threading.Event()

    def slow(ram):
        done.wait(5)
        return {"results": [{"repo": "unsloth/X-GGUF"}]}
    monkeypatch.setattr(hf_community, "recommended", slow)
    first = s.hf_recommended()
    assert first["pending"] is True and first["results"] == []
    done.set()
    for _ in range(100):
        if not s.__dict__.get("_rec_running"):
            break
        threading.Event().wait(0.02)
    second = s.hf_recommended()
    assert second["pending"] is False and second["results"][0]["repo"] == "unsloth/X-GGUF"


# ---------------------------------------------------------------- localcode run / mcp serve

def test_run_refuses_a_missing_folder(capsys):
    from localcode.ui.headless import run_main
    assert run_main(["do it", "--dir", "/nonexistent-folder-xyz"]) == 2
    assert "not found" in capsys.readouterr().err


def test_run_uses_the_open_sessions_model(monkeypatch, tmp_path):
    from localcode.ui import headless, launch, ports
    import localcode.ui as ui
    import subprocess
    monkeypatch.setattr(ui, "ui_binary_path", lambda: Path("/bin/ui"))
    monkeypatch.setattr(ui, "run_dir", lambda: tmp_path)
    monkeypatch.setattr(launch, "_llama_server", lambda: Path("/bin/server"))
    monkeypatch.setattr(launch, "_models_dir", lambda: tmp_path)
    from localcode import __version__
    monkeypatch.setattr(ports, "find_running", lambda: (8400, {"version": __version__, "current": "Model-Q4"}))
    monkeypatch.setattr(launch, "attached_config", lambda ctrl, status, path: status["current"])
    monkeypatch.setattr(launch, "_window_lease", lambda ctrl, action: (200, {}))
    monkeypatch.setattr(launch, "_other_windows", lambda ctrl: 0)
    monkeypatch.setattr(launch, "runtime_env", lambda path, ctrl, trust_project=False: {})
    seen = {}

    def popen(argv, cwd, env, **kw):
        seen.update(argv=argv, cwd=cwd, env=env)
        return SimpleNamespace(wait=lambda timeout: 0)
    monkeypatch.setattr(subprocess, "Popen", popen)
    assert headless.run_task("fix the bug", tmp_path) == 0
    assert seen["argv"] == ["/bin/ui", "run", "-m", "localcode/Model-Q4", "fix the bug"]
    assert seen["cwd"] == str(tmp_path) and seen["env"]["PWD"] == str(tmp_path)


def test_mcp_server_lists_its_tools_and_answers_errors():
    from localcode.ui.headless import mcp_serve
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "localcode_task", "arguments": {"task": "x", "folder": "/nonexistent-xyz"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "nope"},
    ]
    out = io.StringIO()
    mcp_serve(io.StringIO("\n".join(json.dumps(m) for m in lines) + "\nnot json\n"), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, 4, None]
    assert replies[0]["result"]["serverInfo"]["name"] == "localcode"
    assert {t["name"] for t in replies[1]["result"]["tools"]} == {"localcode_task", "ask_local_model", "localcode_control"}
    assert replies[2]["result"]["isError"] is True
    assert replies[3]["error"]["code"] == -32601
    assert replies[4]["error"]["code"] == -32700
