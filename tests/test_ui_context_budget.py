"""A session uses the context the server loaded, less one step; speed never lowers it."""
from __future__ import annotations

import json
import types

import pytest

from localcode.ui import context_budget as cb
from localcode.ui.launch import write_config

LOG = """0.01 I slot print_timing: id  0 | task 1 | prompt eval time =  1000.00 ms /  2000 tokens ( 0.5 ms per token, 2000.00 tokens per second)
0.01 I slot print_timing: id  0 | task 1 |        eval time =  1000.00 ms /   80 tokens (12.5 ms per token,   80.00 tokens per second)
0.01 I slot      release: id  0 | task 1 | stop processing: n_tokens = 4000, truncated = 0
"""


def test_parses_timing_lines_in_any_chunking():
    t = cb.TimingTable()
    for i in range(0, len(LOG), 7):          # feed in 7-byte pieces
        t.feed(LOG[i:i + 7])
    assert len(t.samples) == 1
    s = t.samples[0]
    assert s.n_tokens == 4000 and s.pp_n == 2000 and s.tg_n == 80
    assert s.pp_tps == pytest.approx(2000) and s.tg_tps == pytest.approx(80)


def test_release_without_timing_is_ignored():
    t = cb.TimingTable()
    t.feed("x | task 9 | stop processing: n_tokens = 100, truncated = 0\n")
    assert t.samples == []


def test_a_session_uses_the_whole_window_less_one_step():
    for ctx in (16384, 65536, 131072, 262144):
        reserve = cb.step_reserve(ctx, cb.reply_reserve(ctx), cb.TOOL_RESULT_MAX_BYTES)
        assert cb.budget(ctx, reserve) == ctx - reserve >= ctx * 2 // 3


def test_step_reserve_scales_with_context():
    assert cb.step_reserve(131072, 8192, 50 * 1024) == 8192 + 2 * (50 * 1024 // 4)
    assert cb.step_reserve(8192, 2048, 50 * 1024) == 8192 // 3     # capped at a third of the context


def test_launch_config_leaves_the_reserve_to_the_supervisor(tmp_path):
    p = tmp_path / "c.json"
    write_config(p, port=8123, ctx=40000, alias="m")
    cfg = json.loads(p.read_text())
    assert cfg["compaction"]["buffer"] == 0
    assert cfg["providers"]["localcode"]["models"]["m"]["limit"]["context"] == 40000


def test_supervisor_status_reports_per_slot_context_and_budget(tmp_path, monkeypatch):
    from localcode.ui import supervisor as sv
    monkeypatch.setattr(sv, "HERE", tmp_path)
    monkeypatch.setattr(sv, "STATUS_CACHE_S", 0.0)   # every poll reads the log (the 1 s reuse is in test_ui_status_cache)
    (tmp_path / "server.log").write_bytes(b"")
    sup = sv.Supervisor.__new__(sv.Supervisor)
    sup.port, sup.ctx, sup.ctx_total, sup.slots = 8123, 524288, 524288, 1
    sup._timing = cb.TimingTable(); sup._log_offset = 0
    import threading
    sup._budget_lock = threading.Lock()
    # /props says two slots of 262144 each
    class R:
        def __init__(self, body): self.body = body
        def read(self): return json.dumps(self.body).encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(sv, "local_urlopen", lambda url, timeout=0: R({"default_generation_settings": {"n_ctx": 262144}, "total_slots": 2}))
    sup._probe_props()
    assert sup.ctx == 262144 and sup.slots == 2 and sup.ctx_total == 524288
    info = sup.context_info()
    assert info["ctx"] == 262144 and info["budget"] == 262144 - cb.step_reserve(262144, cb.reply_reserve(262144), cb.TOOL_RESULT_MAX_BYTES)
    # Slow requests deep in a chat do not lower it: seen 2026-12-19, 131K loaded and compacted at 65K.
    with open(tmp_path / "server.log", "ab") as f:
        for i in range(5):
            f.write(f"x task {i} | prompt eval time = 1000.00 ms / 2000 tokens (x)\nx task {i} |        eval time = 1000.00 ms / 100 tokens (x)\nx task {i} | stop processing: n_tokens = 3000, truncated = 0\n".encode())
        for i in range(5, 10):
            f.write(f"x task {i} | prompt eval time = 10000.00 ms / 2000 tokens (x)\nx task {i} |        eval time = 1000.00 ms / 100 tokens (x)\nx task {i} | stop processing: n_tokens = 40000, truncated = 0\n".encode())
    assert sup.context_info()["budget"] == info["budget"] and len(sup._timing.samples) == 10


def test_reply_reserve_is_8192_or_a_quarter_of_a_small_context():
    from localcode.ui.context_budget import reply_reserve
    assert reply_reserve(131072) == 8192
    assert reply_reserve(16384) == 4096
    assert reply_reserve(0) == 8192


def test_step_reserve_covers_the_read_tool_result():
    # The read tool returns up to 50 KiB however small the shell preview is set.
    assert cb.TOOL_RESULT_MAX_BYTES >= 50 * 1024
    assert cb.step_reserve(131072, 8192, cb.TOOL_RESULT_MAX_BYTES) >= 8192 + 2 * (50 * 1024 // 4)


