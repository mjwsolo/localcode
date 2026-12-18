"""A download the user started survives a restart of the LocalCode service, and is never lost from the pickers:
the supervisor records what was asked for beside the partial, resumes it when it starts again (loading it when done
if that was the request), lists it while running or paused, and never resumes one the user stopped."""
import json
import threading
import time
from types import SimpleNamespace

import pytest

import localcode.ui.supervisor as module
from localcode.ui.supervisor import MODEL_GROUPS, OFFLINE_DETAIL, Supervisor

GB = 1000 ** 3


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir()
    from localcode import models_catalog
    monkeypatch.setattr(models_catalog, "model_dir", lambda: tmp_path / "models")
    monkeypatch.setattr(module, "_online", lambda timeout=5.0: True)
    monkeypatch.setattr(module, "OFFLINE_RETRY_S", 0.01)


def _sup(tmp_path, monkeypatch, current=None):
    s = Supervisor.__new__(Supervisor)
    s.lock = threading.Lock()
    s.active = {}
    s.cancel = threading.Event()
    s._closing = threading.Event()
    s.download_cancel = threading.Event()
    s.download = None
    s.current = current
    s.models_dir = tmp_path / "models"
    s.models_dir.mkdir(exist_ok=True)
    s.state = {"state": "ready" if current else "idle", "model": current, "detail": "", "pct": None}
    s.proc = SimpleNamespace(poll=lambda: None) if current else None
    s.ram_gb = 64
    listed = [SimpleNamespace(filename=f, size_gb=4.0, shards=()) for f in ("big-a.gguf", "big-b.gguf")]
    s._quant_rows = lambda g, refresh=False: listed
    s._quant_for = lambda g, f: next((q for q in listed if q.filename == f), None)
    s._model_ready = lambda f, q=None, found=None: (s.models_dir / f).is_file()
    s._drop_retired_sidecars = lambda: None
    s._fetch_vision = lambda g, f, p: None
    s.loads = []
    s.select = lambda key, filename, **kw: s.loads.append((key, filename)) or {"ok": True}
    g = SimpleNamespace(**{**MODEL_GROUPS[0].__dict__, "drafter": None})
    monkeypatch.setattr(module, "MODEL_GROUPS", [g])
    monkeypatch.setattr(module, "choice_for_quant", lambda g, f, size, shards=(), sha256=None: SimpleNamespace(filename=f))
    return s, g


def _partial(models, filename, done_chunks, chunk=64 * 1024 ** 2):
    """What transfer.download leaves when it is interrupted: the .part and its verified-chunk manifest."""
    (models / f"{filename}.part").write_bytes(b"\0" * 16)
    (models / f"{filename}.resume.json").write_text(json.dumps({
        "identity": {"url": "x", "size": 4 * GB, "etag": "e", "chunk": chunk},
        "done": {str(i): "d" for i in range(done_chunks)}}))


def _intent(models, filename, key, **extra):
    data = {"key": key, "filename": filename, "model": filename[:-5], "display_name": "Big A",
            "load_when_done": True, "started_at": time.time(), "parts": [filename],
            "size_bytes": 4 * GB, "size_gb": 4.0, "paused": False, "error": "", **extra}
    (models / f"{filename}.intent.json").write_text(json.dumps(data))


def _wait(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def _finishing_download(models):
    calls = []

    def download_model(choice, on_progress, cancel_event):
        calls.append(choice.filename)
        on_progress("Downloading: 2000/4000 MB (50%)")
        (models / choice.filename).write_bytes(b"GGUF")
        for suffix in (".part", ".resume.json"):
            (models / f"{choice.filename}{suffix}").unlink(missing_ok=True)
        return True, str(models / choice.filename)
    return calls, download_model


def test_select_records_what_the_user_asked_to_download(tmp_path, monkeypatch):
    s, g = _sup(tmp_path, monkeypatch, current="test-model")
    gate = threading.Event()

    def download_model(choice, on_progress, cancel_event):
        on_progress("Downloading: 1200/4000 MB (30%)")
        gate.wait(5)
        return False, "cancelled"
    monkeypatch.setattr(module.bootstrap, "download_model", download_model)
    res = s._start_download(g, "big-a.gguf", "big-a")
    assert res["background"]
    intent = json.loads((s.models_dir / "big-a.gguf.intent.json").read_text())
    assert intent["key"] == g.key and intent["filename"] == "big-a.gguf" and intent["parts"] == ["big-a.gguf"]
    # A model was loaded when it started: the download does not replace it when done.
    assert intent["load_when_done"] is False and intent["started_at"] > 0
    # One figure over every file of the download: the weights are 4 of the 4 GB + image support.
    assert _wait(lambda: s.download.get("pct") == int(4.0 * 30 / (4.0 + g.mmproj_size_gb)))
    # Running: listed with its progress and what is left.
    [d] = s.unfinished_downloads()
    pct = int(4.0 * 30 / (4.0 + g.mmproj_size_gb))
    assert d["state"] == "downloading" and d["pct"] == pct and d["left_gb"] == pytest.approx(s.download["size_gb"] * (100 - pct) / 100, abs=0.1)
    gate.set()


def test_interrupted_download_resumes_when_the_supervisor_starts_and_loads(tmp_path, monkeypatch):
    s, g = _sup(tmp_path, monkeypatch)
    _partial(s.models_dir, "big-a.gguf", done_chunks=20)
    _intent(s.models_dir, "big-a.gguf", g.key, load_when_done=True)
    calls, download_model = _finishing_download(s.models_dir)
    monkeypatch.setattr(module.bootstrap, "download_model", download_model)

    started = s.resume_interrupted()
    assert started and started["filename"] == "big-a.gguf" and started["pct"] == 33  # 20 x 64 MiB of 4 GB
    assert _wait(lambda: s.download["state"] == "done")
    assert calls == ["big-a.gguf"]
    # It was asked for with nothing loaded: it loads when done, and its record is gone.
    assert _wait(lambda: s.loads == [(g.key, "big-a.gguf")])
    assert not (s.models_dir / "big-a.gguf.intent.json").exists()
    assert s.unfinished_downloads() == []


def test_resumed_download_does_not_replace_a_loaded_model_unless_asked(tmp_path, monkeypatch):
    s, g = _sup(tmp_path, monkeypatch, current="test-model")
    _partial(s.models_dir, "big-a.gguf", done_chunks=5)
    _intent(s.models_dir, "big-a.gguf", g.key, load_when_done=False)
    _, download_model = _finishing_download(s.models_dir)
    monkeypatch.setattr(module.bootstrap, "download_model", download_model)
    assert s.resume_interrupted()
    assert _wait(lambda: s.download["state"] == "done")
    assert s.loads == []


def test_a_download_the_user_stopped_never_resumes_and_is_listed_paused(tmp_path, monkeypatch):
    s, g = _sup(tmp_path, monkeypatch, current="test-model")

    def download_model(choice, on_progress, cancel_event):
        _partial(s.models_dir, choice.filename, done_chunks=20)
        on_progress("Downloading: 1280/4000 MB (31%)")
        assert cancel_event.wait(3)
        return False, "cancelled"
    monkeypatch.setattr(module.bootstrap, "download_model", download_model)
    s._start_download(g, "big-a.gguf", "big-a")
    assert _wait(lambda: s.download.get("pct") == int(4.0 * 31 / (4.0 + g.mmproj_size_gb)))
    assert s.cancel_download() == {"ok": True}
    assert _wait(lambda: s.download["state"] == "cancelled")

    # The service restarts: nothing resumes, but the partial is still listed, paused, with Resume and Remove.
    fresh, _ = _sup(tmp_path, monkeypatch)
    monkeypatch.setattr(module.bootstrap, "download_model", lambda *a, **k: pytest.fail("must not resume"))
    assert fresh.resume_interrupted() is None
    [d] = fresh.unfinished_downloads()
    assert d["state"] == "paused" and d["pct"] == 33 and d["left_gb"] == pytest.approx(d["size_gb"] * 0.67, abs=0.1)

    # Remove deletes the partial and its record.
    assert fresh.cancel_download("big-a.gguf", remove=True) == {"ok": True, "removed": "big-a.gguf"}
    assert not any(p.name.startswith("big-a.gguf") for p in fresh.models_dir.iterdir())
    assert fresh.unfinished_downloads() == []


def test_a_restart_mid_download_keeps_it_resumable(tmp_path, monkeypatch):
    # Shutting the service down stops the download the same way, but it is not the user's stop.
    s, g = _sup(tmp_path, monkeypatch, current="test-model")

    def download_model(choice, on_progress, cancel_event):
        assert cancel_event.wait(3)
        return False, "cancelled"
    monkeypatch.setattr(module.bootstrap, "download_model", download_model)
    s._start_download(g, "big-a.gguf", "big-a")
    s.download_cancel.set()  # what shutdown() does
    assert _wait(lambda: s.download["state"] == "cancelled")
    assert json.loads((s.models_dir / "big-a.gguf.intent.json").read_text())["paused"] is False


def test_catalog_lists_a_partial_download_with_its_percentage(tmp_path, monkeypatch):
    s, g = _sup(tmp_path, monkeypatch)
    _partial(s.models_dir, "big-a.gguf", done_chunks=20)
    _intent(s.models_dir, "big-a.gguf", g.key, paused=True)
    # A Hugging Face search result the list would not otherwise show.
    _partial(s.models_dir, "other.gguf", done_chunks=10)
    _intent(s.models_dir, "other.gguf", "hf:someone/Other-GGUF", display_name="Other", paused=True)
    cat = s.catalog()
    by_file = {d["filename"]: d for d in cat["downloads"]}
    assert by_file["big-a.gguf"]["state"] == "paused" and by_file["big-a.gguf"]["pct"] == 33
    assert by_file["other.gguf"]["pct"] == 16
    rows = {r["key"]: r for r in cat["groups"]}
    assert rows[g.key]["paused"] is True and rows[g.key]["pct"] == 33
    other = rows["hf:someone/Other-GGUF"]
    assert other["display_name"] == "Other" and other["section"] == "community" and other["paused"]


def test_no_internet_pauses_with_a_plain_message_and_resumes_when_back(tmp_path, monkeypatch):
    s, g = _sup(tmp_path, monkeypatch, current="test-model")
    online = threading.Event()
    monkeypatch.setattr(module, "_online", lambda timeout=5.0: online.is_set())
    attempts = []

    def download_model(choice, on_progress, cancel_event):
        attempts.append(1)
        if not online.is_set():
            return False, "Network error during download. Check your connection and retry."
        (s.models_dir / choice.filename).write_bytes(b"GGUF")
        return True, str(s.models_dir / choice.filename)
    monkeypatch.setattr(module.bootstrap, "download_model", download_model)
    s._start_download(g, "big-a.gguf", "big-a")
    assert _wait(lambda: s.download.get("offline"))
    assert s.download["state"] == "downloading" and s.download["detail"] == OFFLINE_DETAIL
    [d] = s.unfinished_downloads()
    assert d["state"] == "paused" and d["detail"] == OFFLINE_DETAIL
    online.set()
    assert _wait(lambda: s.download["state"] == "done")
    assert len(attempts) == 2


def test_resume_waits_for_the_network_to_find_a_hugging_face_repo(tmp_path, monkeypatch):
    s, g = _sup(tmp_path, monkeypatch, current="test-model")
    _intent(s.models_dir, "big-a.gguf", "hf:someone/Big-GGUF")
    online = threading.Event()
    monkeypatch.setattr(module, "_online", lambda timeout=5.0: online.is_set())
    s._group = lambda key: g if online.is_set() else None
    _, download_model = _finishing_download(s.models_dir)
    monkeypatch.setattr(module.bootstrap, "download_model", download_model)
    assert s.resume_interrupted()
    assert _wait(lambda: s.download.get("offline"))
    online.set()
    assert _wait(lambda: s.download["state"] == "done")


@pytest.mark.parametrize("bad", [{"size_bytes": []}, {"size_gb": "bad"}, {"started_at": {}},
                                 {"started_at": float("inf")}, {"paused": "false"}, {"filename": "other.gguf"}])
def test_invalid_record_does_not_break_other_downloads(tmp_path, monkeypatch, bad):
    s = _sup(tmp_path, monkeypatch)[0]
    _intent(s.models_dir, "big-b.gguf", "second", paused=True)
    s._intent_path("big-a.gguf").write_text(json.dumps({"key": "first", "filename": "big-a.gguf",
                                                       "parts": ["big-a.gguf"], **bad}))
    assert [d["filename"] for d in s.unfinished_downloads()] == ["big-b.gguf"]


def test_remove_does_not_trust_unrelated_shards(tmp_path, monkeypatch):
    s = _sup(tmp_path, monkeypatch)[0]
    other = s.models_dir / "other.gguf"
    other.write_bytes(b"kept")
    _intent(s.models_dir, "big-a.gguf", "first", parts=["big-a.gguf", other.name])
    s.remove_download("big-a.gguf")
    assert other.read_bytes() == b"kept"


def test_intent_save_does_not_follow_old_temp_link(tmp_path, monkeypatch):
    s = _sup(tmp_path, monkeypatch)[0]
    other = tmp_path / "other"
    other.write_text("kept")
    path = s._intent_path("big-a.gguf")
    path.with_name(path.name + ".tmp").symlink_to(other)
    s._write_intent({"filename": "big-a.gguf", "key": "first", "parts": ["big-a.gguf"]})
    assert other.read_text() == "kept"
    assert s._read_intent(path)["key"] == "first"


def test_valid_split_removal_cleans_up_its_own_shards(tmp_path, monkeypatch):
    s = _sup(tmp_path, monkeypatch)[0]
    parts = ["big-00001-of-00002.gguf", "big-00002-of-00002.gguf"]
    _intent(s.models_dir, parts[0], "first", parts=parts, paused=True)
    (s.models_dir / parts[0]).write_bytes(b"finished")
    partial = s.models_dir / (parts[1] + ".part")
    partial.write_bytes(b"partial")
    assert s.remove_download(parts[0])["ok"]
    assert not partial.exists() and not (s.models_dir / parts[0]).exists()


def test_resume_snapshot_precedes_worker_progress(tmp_path, monkeypatch):
    s, g = _sup(tmp_path, monkeypatch)
    _partial(s.models_dir, "big-a.gguf", done_chunks=20)
    _intent(s.models_dir, "big-a.gguf", g.key, load_when_done=True)
    monkeypatch.setattr(s, "_resume_worker", lambda intent: s.download.update(pct=50))
    monkeypatch.setattr(threading.Thread, "start", threading.Thread.run)
    assert s.resume_interrupted()["pct"] == 33
    assert s.download["pct"] == 50


@pytest.mark.parametrize("size,expected", [(1, 1), (4, 0), (5, 1)])
def test_requested_download_repairs_only_incomplete_drafters(tmp_path, monkeypatch, size, expected):
    s, g = _sup(tmp_path, monkeypatch, current="working-model")
    path = s.models_dir / "drafter.gguf"
    path.write_bytes(b"x" * size)
    g.drafter = SimpleNamespace(local_path=path, size_bytes=4)
    s._drafter_fits = lambda group, filename, drafter: True  # placement is tested in test_ui_picker_nonblocking
    _, download = _finishing_download(s.models_dir)
    monkeypatch.setattr(module.bootstrap, "download_model", download)
    repairs = []

    def repair(choice, on_progress, cancel_event):
        repairs.append(choice.filename)
        path.write_bytes(b"GGUF")
        return True, str(path)

    monkeypatch.setattr(module.bootstrap, "download_drafter", repair)
    s._start_download(g, "big-a.gguf", "big-a")
    assert _wait(lambda: s.download["state"] == "done")
    assert repairs == ["big-a.gguf"] * expected
    assert s.current == "working-model"
