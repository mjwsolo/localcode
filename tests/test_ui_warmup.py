"""Prompt warm-up: slot-file token parsing, capture merging, settle detection, store."""
import json
import struct

import pytest

from localcode.ui import warmup


def _slot_file(tmp_path, tokens, packed=True):
    if packed:
        entries = [0xFFFFFFFF, 1, len(tokens), *tokens, 0]  # marker, version, count, ids, no media keys
    else:
        entries = list(tokens)
    p = tmp_path / "warm.bin"
    with p.open("wb") as f:
        f.write(struct.pack("<III", 0x67677371, 2, len(entries)))
        f.write(struct.pack(f"<{len(entries)}I", *entries))
        f.write(b"\0" * 64)  # KV state follows; irrelevant here
    return p


def test_parse_packed_and_plain_slot_files(tmp_path):
    toks = [2, 105, 9731, 107, 3048]
    assert warmup.parse_slot_tokens(_slot_file(tmp_path, toks)) == toks
    assert warmup.parse_slot_tokens(_slot_file(tmp_path, toks, packed=False)) == toks


def test_parse_rejects_foreign_file(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"GGUF" + b"\0" * 32)
    with pytest.raises(ValueError):
        warmup.parse_slot_tokens(p)


def test_merge_keeps_shared_prefix_and_drops_user_message():
    prefix = list(range(1000))
    s1 = prefix + [7, 7, 7]          # session 1: prefix + "Say hi"
    s2 = prefix + [9, 9, 9, 9]       # session 2: prefix + another message
    assert warmup.merge_tokens(None, s1) == s1
    assert warmup.merge_tokens(s1, s2) == prefix


def test_merge_replaces_when_captures_barely_overlap():
    old = list(range(1000))
    new = list(range(300)) + list(range(5000, 6000))   # date line moved: only 300 shared
    assert warmup.merge_tokens(old, new) == new


def test_merge_caps_length():
    new = list(range(warmup.MAX_TOKENS + 500))
    assert len(warmup.merge_tokens(None, new)) == warmup.MAX_TOKENS


def _slot(n, task, processing=False, sid=0):
    return {"id": sid, "is_processing": processing, "n_prompt_tokens": n, "id_task": task}


def test_tracker_waits_for_settled_agent_sized_prompt():
    t = warmup.CaptureTracker(baseline_task=3, settle_s=3.0)
    assert t.observe([_slot(5000, 3)], 0.0) is None            # the warm-up replay itself
    assert t.observe([_slot(560, 4)], 1.0) is None             # title request finished
    assert t.observe([_slot(3600, 7, processing=True)], 2.0) is None
    assert t.observe([_slot(3600, 7)], 3.0) is None            # idle, clock starts
    assert t.observe([_slot(3600, 7)], 5.0) is None
    assert t.observe([_slot(3600, 7)], 6.1) == 0               # settled 3 s on the same task


def test_tracker_resets_when_a_new_task_lands():
    t = warmup.CaptureTracker(settle_s=3.0)
    assert t.observe([_slot(3600, 7)], 0.0) is None
    assert t.observe([_slot(3600, 7, processing=True)], 2.0) is None
    assert t.observe([_slot(4100, 9)], 2.5) is None
    assert t.observe([_slot(4100, 9)], 5.4) is None
    assert t.observe([_slot(4100, 9)], 5.6) == 0


def test_tracker_ignores_small_prompts():
    t = warmup.CaptureTracker(settle_s=0.0)
    assert t.observe([_slot(400, 2)], 0.0) is None
    assert t.observe([_slot(400, 2)], 9.0) is None


def test_store_roundtrip_and_fork_mismatch(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path))
    toks = list(range(700))
    warmup.store("gemma-4-12b-it-UD-Q4_K_XL", toks)
    assert warmup.load("gemma-4-12b-it-UD-Q4_K_XL") == toks
    f = tmp_path / "warm" / "gemma-4-12b-it-UD-Q4_K_XL.json"
    data = json.loads(f.read_text()); data["fork"] = "other"; f.write_text(json.dumps(data))
    assert warmup.load("gemma-4-12b-it-UD-Q4_K_XL") is None
    warmup.forget("gemma-4-12b-it-UD-Q4_K_XL")
    assert not f.exists()


def test_enabled_in_every_context_mode(monkeypatch):
    monkeypatch.delenv("LOCALCODE_PROMPT_WARMUP", raising=False)
    for mode in ("minimal", "full"):
        monkeypatch.setenv("LOCALCODE_CONTEXT", mode)
        assert warmup.enabled()
    monkeypatch.delenv("LOCALCODE_CONTEXT")
    assert warmup.enabled()
    monkeypatch.setenv("LOCALCODE_PROMPT_WARMUP", "0")   # the test suite's fixed launch commands
    assert not warmup.enabled()


def test_capture_does_not_cross_context_profiles_or_replay_legacy_history(tmp_path, monkeypatch):
    monkeypatch.setenv('LOCALCODE_AGENT_RUN_DIR', str(tmp_path))
    monkeypatch.setenv('LOCALCODE_CONTEXT', 'full')
    tokens = list(range(700))
    warmup.store('model', tokens)
    assert warmup.load('model') == tokens
    monkeypatch.setenv('LOCALCODE_CONTEXT', 'minimal')
    assert warmup.load('model') is None
    monkeypatch.setenv('LOCALCODE_CONTEXT', 'full')
    file = tmp_path / 'warm/model.json'
    data = json.loads(file.read_text()); data.pop('prefix_revision')
    file.write_text(json.dumps(data))
    assert warmup.load('model') is None


def test_server_command_carries_slot_save_path(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("LOCALCODE_PROMPT_WARMUP", "1")
    from localcode.ui.server_cmd import server_command
    cmd = server_command(str(tmp_path / "x.gguf"), 8123, "x")
    assert cmd[cmd.index("--slot-save-path") + 1] == str(tmp_path / "slots")
    monkeypatch.setenv("LOCALCODE_PROMPT_WARMUP", "0")
    assert "--slot-save-path" not in server_command(str(tmp_path / "x.gguf"), 8123, "x")


@pytest.mark.usefixtures("loopback_listener")
def test_replay_cancel_closes_the_socket_promptly():
    """Closing the client socket is the cancel: llama-server drops a task whose client left."""
    import socket
    import threading
    import time

    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    port = srv.getsockname()[1]
    def stall():  # accept, read the request, never answer (a prefill in progress)
        c, _ = srv.accept(); c.recv(65536); time.sleep(5); c.close()
    threading.Thread(target=stall, daemon=True).start()
    rp = warmup.Replay(port, timeout=30)
    t = threading.Timer(0.3, rp.cancel); t.start()
    t0 = time.time()
    with pytest.raises(Exception):
        rp.run(list(range(600)))
    assert rp.cancelled and time.time() - t0 < 3


def test_model_capture_survives_ui_update_but_not_model_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path))
    model = tmp_path / "model.gguf"
    model.write_bytes(b"model")
    tokens = list(range(700))
    warmup.store("model", tokens, model)
    monkeypatch.setattr(warmup, "fork_commit", lambda: "new-ui")
    assert warmup.load("model", model) == tokens
    model.write_bytes(b"replacement model")
    assert warmup.load("model", model) is None


def test_legacy_capture_migrates_only_if_model_predates_capture(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path))
    model = tmp_path / "model.gguf"
    model.write_bytes(b"model")
    os.utime(model, (100, 100))
    tokens = list(range(700))
    warmup.store("model", tokens)
    monkeypatch.setattr(warmup, "fork_commit", lambda: "new-ui")
    assert warmup.load("model", model) == tokens
    os.utime(model, (9999999999, 9999999999))
    assert warmup.load("model", model) is None


def test_progress_identifies_warmup_and_request_changes(monkeypatch):
    from localcode.ui import supervisor as sv
    from types import SimpleNamespace
    sup = sv.Supervisor.__new__(sv.Supervisor)
    sup.port = 8123
    sup._warm_replay = SimpleNamespace(cancelled=False)
    slot = {"id": 0, "id_task": 1, "is_processing": True, "n_prompt_tokens": 5500,
            "n_prompt_tokens_cache": 0, "n_prompt_tokens_processed": 5000}
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return json.dumps([slot]).encode()
    monkeypatch.setattr(sv, "server_headers", lambda: {})
    monkeypatch.setattr(sv, "local_urlopen", lambda *a, **kw: Response())
    warm = sup.progress()
    assert warm["context_ready"] is False
    assert warm["warmup"] and warm["request_id"] == "0:1" and warm["done"] == 5000
    sup._warm_replay = None
    slot.update(id_task=2, n_prompt_tokens=600, n_prompt_tokens_processed=500)
    current = sup.progress()
    assert not current["warmup"] and current["request_id"] != warm["request_id"]
    assert current["done"] == 500  # A new request's count can legitimately be smaller.
    slot.update(next_token=[{"n_decoded": 10}])
    generated = sup.progress()
    assert generated["context_ready"] is True
    slot.update(next_token=[], n_prompt_tokens=6500, n_prompt_tokens_processed=0)
    assert sup.progress()["context_ready"] is True  # Later reads do not repeat the note.
    assert generated["phase"] == "generating" and generated["request_id"] == current["request_id"]


def test_start_warmup_resets_readiness_even_when_prefetch_disabled(monkeypatch):
    from localcode.ui import supervisor as sv
    sup = sv.Supervisor.__new__(sv.Supervisor)
    sup._context_ready = True
    monkeypatch.setattr(warmup, "enabled", lambda: False)
    sup._start_warmup("new-model")
    assert sup._context_ready is False
    assert sup._warm_status == "disabled"


# ---- cut at the first user message --------------------------------------------

QWEN_HEADER = "<|im_end|>\n<|im_start|>user\n"


def _qwen_template(body):
    sys_text, user_text = (m["content"] for m in body["messages"])
    return {"prompt": f"<|im_start|>system\n{sys_text}{QWEN_HEADER}{user_text}<|im_end|>\n"}


def _pieces(*parts):
    """A fake vocabulary: token i is pieces[i]; returns (tokens, detokenize)."""
    pieces = list(parts)
    return list(range(len(pieces))), (lambda ids: "".join(pieces[i] for i in ids))


def test_user_header_from_the_models_template():
    assert warmup.user_header(_qwen_template) == QWEN_HEADER
    assert warmup.user_header(lambda body: {"prompt": "no markers"}) is None
    # A template that drops the system role has nothing usable between the markers.
    assert warmup.user_header(lambda body: {"prompt": body["messages"][1]["content"]}) is None


def test_user_start_cuts_before_the_users_text():
    toks, detok = _pieces("<|im_start|>", "system\n", "You are LocalCode.", "# Tools ...", "<|im_end|>", "\n",
                          "<|im_start|>", "user\n", "Fix", " the bug", "<|im_end|>")
    cut = warmup.user_start(_qwen_template, detok, toks)
    assert detok(toks[:cut]).endswith("<|im_start|>user\n")
    assert "Fix" not in detok(toks[:cut])


def test_user_start_drops_a_token_that_also_carries_user_text():
    toks, detok = _pieces("<|im_start|>", "system\nS", "<|im_end|>", "\n", "<|im_start|>", "user\nFix", " it")
    cut = warmup.user_start(_qwen_template, detok, toks)
    assert cut == 5 and "Fix" not in detok(toks[:cut])


def test_user_start_none_without_a_user_message():
    toks, detok = _pieces("<|im_start|>", "system\nS", "<|im_end|>")
    assert warmup.user_start(_qwen_template, detok, toks) is None


@pytest.mark.parametrize("legacy", [False, True])
def test_capture_keeps_only_the_prefix(tmp_path, monkeypatch, legacy):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path))
    pieces = ["<|im_start|>", "system\n"] + ["x"] * 600 + ["<|im_end|>", "\n", "<|im_start|>", "user\n", "secret", " words"]
    def post(port, path, body, timeout):
        if path.startswith("/slots/"):
            assert body["tokens_only"] is True
            target = tmp_path / "slots" / body["filename"]
            assert target.suffix == ".tokens"
            if legacy:
                _slot_file(target.parent, list(range(len(pieces)))).rename(target)
            else:
                target.write_bytes(struct.pack(f"<III{len(pieces)}I", 0x3154434C, 1, len(pieces), *range(len(pieces))))
            return {}
        if path == "/apply-template":
            return _qwen_template(body)
        return {"content": "".join(pieces[i] for i in body["tokens"])}
    (tmp_path / "slots").mkdir()
    monkeypatch.setattr(warmup, "_post", post)
    toks = warmup.capture(8123, 0)
    assert len(toks) == len(pieces) - 2
    assert not list((tmp_path / "slots").glob("warm-*"))   # the state file never stays


def test_capture_refuses_without_a_user_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path))
    (tmp_path / "slots").mkdir()
    def post(port, path, body, timeout):
        if path.startswith("/slots/"):
            _slot_file(tmp_path / "slots", list(range(700))).rename(tmp_path / "slots" / body["filename"])
            return {}
        if path == "/apply-template":
            return _qwen_template(body)
        return {"content": "x" * len(body["tokens"])}
    monkeypatch.setattr(warmup, "_post", post)
    with pytest.raises(ValueError):
        warmup.capture(8123, 0)


def test_old_captures_are_deleted(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path))
    warmup.store("model", list(range(700)))
    f = tmp_path / "warm" / "model.json"
    data = json.loads(f.read_text()); data["prefix_revision"] = "lean-v1"; f.write_text(json.dumps(data))
    assert warmup.load("model") is None and not f.exists()


# ---- saved prefix state ---------------------------------------------------------

def test_launch_signature_ignores_per_launch_values(tmp_path):
    a = ["bin", "--model", "m.gguf", "--port", "1", "--api-key", "k1", "--alias", "x", "--ctx-size", "65536"]
    b = ["bin", "--model", "m.gguf", "--port", "2", "--api-key", "k2", "--alias", "x", "--ctx-size", "65536"]
    c = ["bin", "--model", "m.gguf", "--port", "2", "--api-key", "k2", "--alias", "x", "--ctx-size", "32768"]
    assert warmup.launch_signature(a) == warmup.launch_signature(b) != warmup.launch_signature(c)


class _FakeServer:
    """Slot save/restore against files in the slot dir, like llama-server's endpoints."""

    def __init__(self, tmp_path, held):
        self.dir, self.held, self.busy, self.n_prompt = tmp_path / "slots", list(held), False, len(held)
        self.dir.mkdir(exist_ok=True)

    def post(self, port, path, body, timeout):
        f = self.dir / body["filename"]
        if "action=save" in path:
            assert "tokens_only" not in body
            _slot_file(self.dir, self.held).rename(f)
            return {"n_saved": len(self.held)}
        restored = warmup.parse_slot_tokens(f)
        return {"n_restored": len(restored), "timings": {"restore_ms": 812.0}}

    def slots(self, port):
        return [{"id": 0, "is_processing": self.busy, "n_prompt_tokens": self.n_prompt}]


def test_prefix_state_save_then_restore(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path))
    toks = list(range(700))
    srv = _FakeServer(tmp_path, toks)
    monkeypatch.setattr(warmup, "_post", srv.post)
    monkeypatch.setattr(warmup, "slots", srv.slots)
    assert not warmup.state_matches("m", "sig", toks)
    warmup.save_state(8123, "m", toks, "sig")
    assert warmup.state_matches("m", "sig", toks)
    assert not warmup.state_matches("m", "other-launch", toks)
    assert not warmup.state_matches("m", "sig", toks[:-1])
    srv.n_prompt = 0
    assert warmup.slot_is_fresh(8123)
    assert warmup.restore_state(8123, "m", toks) == 812.0
    with pytest.raises(OSError):
        warmup.restore_state(8123, "m", toks[:-1])   # a different prompt is refused
    warmup.forget("m")
    assert not list((tmp_path / "slots").glob("prefix-m*"))


def test_prefix_state_never_keeps_a_user_turn(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path))
    toks = list(range(700))
    srv = _FakeServer(tmp_path, toks + [9, 9, 9])   # the user's turn got in first
    monkeypatch.setattr(warmup, "_post", srv.post)
    monkeypatch.setattr(warmup, "slots", srv.slots)
    with pytest.raises(ValueError):
        warmup.save_state(8123, "m", toks, "sig")
    assert not list((tmp_path / "slots").glob("prefix-*"))
    srv.busy = True
    with pytest.raises(OSError):
        warmup.save_state(8123, "m", toks, "sig")
    assert not warmup.slot_is_fresh(8123)


def test_prefix_states_kept_for_recent_models_only(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path))
    toks = list(range(700))
    srv = _FakeServer(tmp_path, toks)
    monkeypatch.setattr(warmup, "_post", srv.post)
    monkeypatch.setattr(warmup, "slots", srv.slots)
    for i, alias in enumerate(("a", "b", "c")):
        warmup.save_state(8123, alias, toks, "sig")
        for q in (tmp_path / "slots").glob(f"prefix-{alias}.*"):
            os.utime(q, (1000 + i, 1000 + i))
    names = sorted(q.name for q in (tmp_path / "slots").glob("prefix-*"))
    assert names == ["prefix-b.bin", "prefix-b.json", "prefix-c.bin", "prefix-c.json"]


@pytest.mark.parametrize("changed", [0, 1, 2, 3])
def test_state_signature_tracks_all_weight_files(tmp_path, changed):
    files = [tmp_path / name for name in (
        "m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "vision.gguf", "draft.gguf")]
    for path in files:
        path.write_bytes(b"old")
    cmd = ["bin", "--model", str(files[0]), "--mmproj", str(files[2]), "--model-draft", str(files[3])]
    before = warmup.launch_signature(cmd)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"new")
    replacement.replace(files[changed])
    assert warmup.launch_signature(cmd) != before


def test_interrupted_save_drops_partial_state(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path))
    toks = list(range(700))
    srv = _FakeServer(tmp_path, toks)
    monkeypatch.setattr(warmup, "slots", srv.slots)
    monkeypatch.setattr(warmup, "_post", srv.post)
    warmup.save_state(8123, "m", toks, "sig")

    def interrupted(port, path, body, timeout):
        (srv.dir / body["filename"]).write_bytes(b"partial")
        raise TimeoutError

    monkeypatch.setattr(warmup, "_post", interrupted)
    with pytest.raises(TimeoutError):
        warmup.save_state(8123, "m", toks, "sig")
    assert not list(srv.dir.glob("prefix-*"))

@pytest.mark.parametrize("version,count", [(2, 1), (1, 0), (1, 2), (1, 0xffffffff)])
def test_bad_token_capture_is_deleted(tmp_path, monkeypatch, version, count):
    monkeypatch.setattr(warmup, "slot_save_dir", lambda: tmp_path)

    def post(port, path, body, timeout):
        (tmp_path / body["filename"]).write_bytes(struct.pack("<IIII", 0x3154434C, version, count, 5))

    monkeypatch.setattr(warmup, "_post", post)
    with pytest.raises(ValueError, match="invalid token capture"):
        warmup.capture(1, 0)
    assert not list(tmp_path.iterdir())
