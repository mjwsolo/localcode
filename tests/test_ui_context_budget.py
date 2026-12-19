"""The context budget is measured on this machine, never a token literal."""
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


def sample(n_tokens, pp, tg, pp_n=1000, tg_n=100):
    return cb.Sample(n_tokens, pp, pp_n, tg, tg_n)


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


def test_no_measurements_means_the_full_context_minus_headroom():
    b, info = cb.budget(65536, 4096, [])
    assert b == 65536 - 4096 and info["basis"] == "cap"


def test_prior_from_warmup_prefill_speed():
    # Slow cold prefill alone never halves a small window (all but the reserve here); a large one keeps half.
    b, info = cb.budget(32768, 2048, [], prior_pp_tps=300)
    assert info["basis"] == "prior" and b == 32768 - 2048
    b2, _ = cb.budget(131072, 8192, [], prior_pp_tps=1800)
    assert b2 == 65536


def test_slow_rereads_alone_allow_half_the_window():
    n = 131072
    # prefill 2000 t/s at short prompts, 400 t/s from 40k on: 48k/400 = 120 s > 60 s; 40k/400 = 100 s; 32k/2000 ok
    samples = [sample(4000, 2000, 80)] * 5 + [sample(45000, 400, 60)] * 5 + [sample(70000, 300, 45)] * 5
    b, info = cb.budget(n, 8192, samples)
    assert info["basis"] == "measured" and info["limit"] == "reread"
    assert b == 65536


def test_decode_collapse_bounds_the_budget_even_when_prefill_is_fast():
    n = 65536
    samples = [sample(3000, 5000, 80)] * 5 + [sample(30000, 5000, 30)] * 5   # decode drops to 37% at 30k
    b, info = cb.budget(n, 4096, samples)
    assert info["limit"] == "decode" and b == n // 2   # slower decoding never cuts below half the window


def test_fast_machine_keeps_the_cap():
    n = 65536
    samples = [sample(3000, 5000, 80)] * 5 + [sample(50000, 4000, 70)] * 5
    b, info = cb.budget(n, 4096, samples)
    assert b == n - 4096 and info["basis"] == "measured" and "limit" not in info


def test_budget_is_relative_to_the_loaded_context():
    small_samples = [sample(1000, 300, 12)] * 5 + [sample(6000, 100, 9)] * 5
    b16, _ = cb.budget(16384, 2048, small_samples)
    assert 16384 // 4 <= b16 <= 16384 - 2048
    b8, _ = cb.budget(8192, 1024, small_samples)
    assert 8192 // 4 <= b8 <= 8192 - 1024


def test_floor_never_drops_below_twice_the_prompt_prefix():
    # 16k context, 4.8k prefix, very slow prefill: the re-read rule wants the floor,
    # but a budget under the prefix would compact on every step.
    # title request (631), first main request (4800), then post-compaction prefills (~900): the prefix is 4800
    samples = [cb.Sample(640, 800.0, 631, 20.0, 40), cb.Sample(5000, 100.0, 4800, 20.0, 100)] + [cb.Sample(6000, 50.0, 900, 15.0, 100)] * 6
    b, info = cb.budget(16384, 8192, samples, reread_max_s=1.0)
    assert info["prefix"] == 4800
    assert info["floor"] == 8192 and b == 8192        # 2 x 4800 exceeds the cap: the cap is the floor
    b1, info1 = cb.budget(32768, 8192, samples, reread_max_s=1.0)
    assert info1["floor"] == 9600 and b1 == 32768 - 8192
    b2, info2 = cb.budget(65536, 8192, [cb.Sample(5000, 100.0, 4800, 20.0, 100)] * 3, reread_max_s=1.0)
    assert b2 >= 2 * 4800 and info2["floor"] == max(65536 // 4, 9600)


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
    sup.pp_prior = None
    sup._timing = cb.TimingTable(); sup._log_offset = 0; sup._budget = None; sup._budget_info = {}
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
    # the server logs a slow deep request: the budget comes down on the next poll
    with open(tmp_path / "server.log", "ab") as f:
        for i in range(5):
            f.write(f"x task {i} | prompt eval time = 1000.00 ms / 2000 tokens (x)\nx task {i} |        eval time = 1000.00 ms / 100 tokens (x)\nx task {i} | stop processing: n_tokens = 3000, truncated = 0\n".encode())
        for i in range(5, 10):
            f.write(f"x task {i} | prompt eval time = 10000.00 ms / 2000 tokens (x)\nx task {i} |        eval time = 1000.00 ms / 100 tokens (x)\nx task {i} | stop processing: n_tokens = 40000, truncated = 0\n".encode())
    info2 = sup.context_info()
    assert info2["budget"] < info["budget"] and info2["budget_info"]["limit"] == "reread"


def test_reply_reserve_is_8192_or_a_quarter_of_a_small_context():
    from localcode.ui.context_budget import reply_reserve
    assert reply_reserve(131072) == 8192
    assert reply_reserve(16384) == 4096
    assert reply_reserve(0) == 8192


def test_step_reserve_covers_the_read_tool_result():
    # The read tool returns up to 50 KiB however small the shell preview is set.
    assert cb.TOOL_RESULT_MAX_BYTES >= 50 * 1024
    assert cb.step_reserve(131072, 8192, cb.TOOL_RESULT_MAX_BYTES) >= 8192 + 2 * (50 * 1024 // 4)


def test_early_burst_does_not_force_a_mid_task_compaction():
    # A power/workload slowdown was already visible in short prompts.
    samples = [sample(6000, 5000, 145)] * 30 + [sample(12000, 5000, 76)] * 10
    samples += [sample(19000, 5000, 50)] * 5 + [sample(32000, 5000, 45)] * 5
    assert cb.budget(131072, 8192, samples)[0] == 131072 - 8192


def test_isolated_slow_request_does_not_evict_context_but_sustained_slowdown_does():
    samples = [sample(6000, 5000, 120)] * 10
    slow = sample(30000, 5000, 30)
    assert cb.budget(131072, 8192, samples + [slow])[0] == 131072 - 8192
    b, info = cb.budget(131072, 8192, samples + [slow] * 5)
    assert b == 131072 - 8192          # below half the window, slower decoding is not worth a compaction
    deep = sample(90000, 5000, 30)
    b, info = cb.budget(131072, 8192, samples + [deep] * 5)
    assert 65536 <= b < 90000 and info["limit"] == "decode"


def test_drafter_speed_swings_do_not_halve_the_limit():
    """Seen live: drafted text ran at 40 to 200 tokens/s in one chat, and the limit fell to a quarter."""
    n = 131072
    samples = [sample(4000 + 500 * i, 800, 60 if i % 2 else 160) for i in range(20)]
    samples += [sample(33000 + 1000 * i, 800, 52) for i in range(8)]
    assert cb.budget(n, 33792, samples)[0] >= n // 2


def test_new_fast_short_prompts_do_not_reclassify_old_deep_requests():
    samples = [sample(5000, 5000, 75)] * 10 + [sample(32000, 5000, 50)] * 5
    before = cb.budget(131072, 8192, samples)[0]
    samples.extend([sample(6000, 5000, 150)] * 10)
    assert cb.budget(131072, 8192, samples)[0] == before == 131072 - 8192


def test_small_windows_use_two_thirds_and_the_budget_grows_with_the_window():
    # Half the window doubled the compactions of a chat on small Macs (evals/checks/cache_sim.py).
    def slow(n):
        reserve = cb.step_reserve(n, cb.reply_reserve(n), cb.TOOL_RESULT_MAX_BYTES)
        return cb.budget(n, reserve, [], prior_pp_tps=100)[0]
    for n in (16384, 32768, 65536):
        assert 0.6 * n < slow(n) <= 0.67 * n
    assert slow(131072) == 65536
    sizes = [slow(n) for n in (16384, 24576, 32768, 49152, 65536, 73728, 81920, 98304, 131072)]
    assert sizes == sorted(sizes)
