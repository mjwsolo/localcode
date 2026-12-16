"""Offline regressions for the independent RC review."""
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from localcode import bench, bootstrap, placement, split_gguf, transfer
from localcode.ui import context_budget, http, server_cmd, supervisor, turbo, warmup

GIB = 1 << 30


class Reply(io.BytesIO):
    def __init__(self, body, status=200, **headers):
        super().__init__(body)
        self.status = status
        self.headers = headers

    def geturl(self):
        return "https://test.invalid/model"


@pytest.mark.parametrize("ranged", [False, True])
def test_incomplete_fallback_preserves_destination(ranged, monkeypatch, tmp_path):
    probe = Reply(b"A", 206, **{"Content-Range": "bytes 0-0/8"}) if ranged else Reply(b"A"*8, **{"Content-Length": "8"})
    second = Reply(b"BBBB", 206, **{"Content-Range": "bytes 0-3/8"}) if ranged else Reply(b"AB")
    get = Mock(side_effect=[probe, second])
    monkeypatch.setattr(transfer.urllib.request, "urlopen", get)
    dest = tmp_path / "model"
    dest.write_bytes(b"old")
    with pytest.raises(OSError):
        transfer.download(probe.geturl(), dest)
    assert dest.read_bytes() == b"old"
    if ranged:
        assert get.call_args.args[0].get_header("Range") == "bytes=0-7"


def test_fresh_size_and_replacement_headroom(tmp_path, monkeypatch):
    path = tmp_path / "file.gguf"
    choice = SimpleNamespace(name="example", filename=path.name, local_path=path,
                             size_gb=8e-9, size_bytes=8, hf_repo="test/model")
    monkeypatch.setattr(bootstrap, "get_model_path", lambda name: None)
    fetch = Mock(side_effect=lambda *a, **kw: path.write_bytes(b"ab"))
    monkeypatch.setattr(bootstrap, "_download_parallel", fetch)
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=4*GIB))
    assert not bootstrap.download_model(choice)[0]
    assert fetch.call_count == 1
    choice.size_bytes = 8*GIB
    choice.size_gb = 8*GIB/1e9
    with path.open("wb") as f:
        f.truncate(7*GIB)
    assert not bootstrap.download_model(choice)[0]
    assert fetch.call_count == 1


def test_conflict_checked_before_any_link(tmp_path):
    root = tmp_path / "dst"
    root.mkdir()
    a, b = split_gguf.shard_paths(tmp_path / "x-00001-of-00002.gguf")
    a.write_bytes(b"new")
    b.write_bytes(b"new")
    (root / b.name).write_bytes(b"old")
    with pytest.raises(FileExistsError):
        split_gguf.link_split(a, root)
    assert not (root / a.name).exists()
    assert (root / b.name).read_bytes() == b"old"


def test_complete_split_wins_and_all_parts_count(tmp_path):
    (tmp_path / "x-00001-of-00002.gguf").touch()
    first = tmp_path / "x-00001-of-00003.gguf"
    for f in split_gguf.shard_paths(first):
        f.write_bytes(b"345")
    assert split_gguf.resolve_model_path(tmp_path, "x") == first
    assert server_cmd._weight_bytes({first}) == 9


def test_stream_budget_includes_nonexpert_bytes():
    name = "DeepSeek-V4.1-Flash-test.gguf"
    lay = placement.Layout(170*GIB, 0, (120*GIB,), True)
    plan = placement.plan(lay, 128, name)
    assert 0 < plan.stream_gib < 59
    assert placement.plan(lay, 128, name, extras_gb=80).where == "too_big"


@pytest.mark.parametrize("body", [
    b'data: {"error":{"message":"failed"}}\n\ndata: [DONE]\n',
    b'data: {"choices":[{"delta":{"content":"partial"}}]}\n',
    b'data: {"usage":{"completion_tokens":64}}\n\ndata: [DONE]\n',
])
def test_failed_streams_never_score(monkeypatch, body):
    monkeypatch.setattr(http, "local_urlopen", lambda *a, **kw: Reply(body))
    monkeypatch.setattr(bench, "thermal_snapshot", lambda: 100)
    report = bench.bench_running("demo", "http://localhost/v1", "", 8192, None, 1, (1024,))
    assert report.status == "failed" and not report.sizes


def test_history_delete_and_32k_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "results_dir", lambda: tmp_path)
    size = {"32768": {"gen_tps": 13, "prefill_tps": 88, "ttft_s": 2}}
    models = [{"model": name, "sizes": size} for name in "ABC"]
    (tmp_path / "bench-a.json").write_text(json.dumps({"models": models}))
    assert bench.delete_run("bench-a.json#0")
    assert not bench.delete_run("bench-a.json#0")
    assert bench.delete_run("bench-a.json#1")
    rows = bench.load_history()
    assert [(r["model"], r["gen_32k"]) for r in rows] == [("C", 13)]
    assert "Gen 32K" in bench.render_history(rows)
    result = bench.compare_with_history(dict(rows[0], id="new"), rows)[0]
    assert result["delta"]["gen_pct"] == 0 and result["delta"]["prompt_size"] == 32768
    assert bench.mismatch_reasons({"context": 8192}, {"context": 131072})


def test_drift_is_per_size_and_cpu_limit_is_structured(monkeypatch):
    monkeypatch.setattr(bench, "thermal_snapshot", lambda: 80)
    replies = [bench.RunResult(100, 10, 1, 100, speed) for speed in (10, 10, 10, 7, 7)]
    monkeypatch.setattr(bench, "stream_request", Mock(side_effect=replies))
    report = bench.ModelReport("demo")
    bench.measure(report, "", "", "", [1024, 8192], 2)
    assert not report.throughput_drift
    assert report.cpu_limit_pct == 80
    assert bench.current_row(report, {})["throttled"]


def test_cancel_before_headers_or_while_polling(monkeypatch):
    token = bench.CancelToken()

    def delayed(*args, **kwargs):
        token.cancel()
        return Reply(b"")

    monkeypatch.setattr(http, "local_urlopen", delayed)
    with pytest.raises(bench.Cancelled):
        bench.stream_request("http://localhost/v1", "", "m", "hello", cancel=token)
    monkeypatch.setattr(http, "local_urlopen", lambda *a, **kw: Reply(b'{"state":"cancelled"}'))
    with pytest.raises(bench.Cancelled):
        bench.bench_via_session(1, "test", 1, (1024,), timeout_s=.1, poll_s=.001)


def test_warmup_cancel_and_http_error(monkeypatch):
    monkeypatch.setattr("localcode.ui.auth.server_headers", lambda: {})
    rp = warmup.Replay(1)
    rp.conn = Mock(sock=None)
    rp.cancel()
    with pytest.raises(InterruptedError):
        rp.run([1])
    rp.conn.request.assert_not_called()
    rp = warmup.Replay(1)
    rp.conn = Mock()
    rp.conn.getresponse.return_value = Reply(b'{"error":"busy"}', 503)
    with pytest.raises(OSError):
        rp.run([1])


def test_capture_uses_unique_files(tmp_path, monkeypatch):
    monkeypatch.setattr(warmup, "slot_save_dir", lambda: tmp_path)
    names = []
    monkeypatch.setattr(warmup, "_post", lambda port, path, body, timeout: names.append(body["filename"]))
    monkeypatch.setattr(warmup, "parse_slot_tokens", lambda path: [1] * warmup.MIN_CAPTURE_TOKENS)
    monkeypatch.setattr(warmup, "user_start", lambda *a: warmup.MIN_CAPTURE_TOKENS)
    for _ in range(2):
        warmup.capture(1, 0)
    assert len(set(names)) == 2


def test_benchmark_excluded_and_prefix_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "HERE", tmp_path)
    sup = supervisor.Supervisor("x", 1, tmp_path, 8192)
    table = sup._timing = context_budget.TimingTable()
    log = tmp_path / "server.log"

    def request(n):
        return f"task 1 | prompt eval time = 123 ms / {n} tokens\ntask 1 | stop processing: n_tokens = {n}\n"

    log.write_text(request(512))
    sup._mark_benchmark(1, True)
    with log.open("a") as f:
        f.write(request(32768))
    sup._mark_benchmark(1, False)
    assert len(table.samples) == 1
    table.feed(request(256)*1500)
    assert len(table.samples) <= 512
    assert context_budget.prefix_tokens(table.samples) == 512


def test_turbo_metadata_checked_before_download(tmp_path, monkeypatch):
    import threading
    s = SimpleNamespace(models_dir=tmp_path, port=1, lock=threading.Lock(), state={"state": "ready"})
    s.lock.acquire()
    mode = turbo.Turbo(s)
    fetch = Mock()
    monkeypatch.setattr(turbo, "install", fetch)
    gateway = Mock()
    gateway.llama_server_command.return_value = []
    gateway._gguf_kv_meta.return_value = {"architecture": "wrong"}
    monkeypatch.setattr("localcode.runtime.LocalCodeRuntimeGateway", lambda cfg: gateway)
    mode._worker("alias", tmp_path / "Qwen4-35B-A3B-IQ2_S.gguf", turbo.DRAFTS[0], True, True)
    fetch.assert_not_called()
    assert "metadata" in mode.operation[1]


def test_launch_respects_explicit_context_equal_to_old_ceiling(tmp_path, monkeypatch):
    # A saved override of 16384 is numerically identical to the previous automatic ceiling.
    g = Mock()
    g._system_ram_gb.return_value = 128
    g._ram_ctx_ceiling.return_value = 131072
    g._kv_aware_ctx_ceiling.side_effect = lambda path, ram, offload=0: 65536 if offload else 16384
    g._model_max_ctx.return_value = 131072
    g._is_cohere_gguf.return_value = False
    g._kv_bytes_per_token.return_value = 0
    g._target_num_ctx_uncapped.return_value = 131072
    g.llama_server_command.return_value = ["server", "--ctx-size", "16384"]
    monkeypatch.setattr(server_cmd, "LocalCodeRuntimeGateway", lambda cfg: g)
    monkeypatch.setattr(server_cmd, "launch_plan", lambda *a: placement.Plan("split", n_cpu_moe=1, cpu_bytes=1024))
    monkeypatch.setattr(server_cmd, "validate_model_memory", lambda *a: None)
    monkeypatch.setattr(server_cmd, "mmproj_for", lambda *a: None)
    cmd = server_cmd.server_command(str(tmp_path / "tiny.gguf"), 1)
    assert cmd[cmd.index("--ctx-size") + 1] == "16384"
    assert g._offloaded_bytes == 1024


def test_progress_watch_replaces_bench_fixed_deadline(monkeypatch):
    monkeypatch.setattr(http, "local_urlopen", lambda *a, **kw: Reply(b"{}"))
    proc = SimpleNamespace(poll=lambda: None)
    watch = Mock()
    watch.progressing.return_value = True
    assert bench.wait_healthy("http://localhost/v1", proc, deadline_s=-1, watch=watch)
    watch.progressing.return_value = False
    assert not bench.wait_healthy("http://localhost/v1", proc, watch=watch)
