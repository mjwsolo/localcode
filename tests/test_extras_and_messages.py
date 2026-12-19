"""Drafter and image-support extras (asked first, failures said plainly), and plain download messages."""
import errno
import threading
from types import SimpleNamespace

import pytest

import localcode.ui.supervisor as module
from localcode import bootstrap
from localcode.ui.supervisor import Supervisor


def _sup(tmp_path):
    s = Supervisor.__new__(Supervisor)
    s.models_dir = tmp_path
    s.lock = threading.Lock()
    s.lock.acquire()
    s.cancel = threading.Event()
    s.download_cancel = threading.Event()
    s._closing = threading.Event()
    s.active = {}
    s.current = None
    s.state = {"state": "idle", "pct": None}
    s.start = lambda _: True
    return s


def _drafter_world(monkeypatch, tmp_path):
    """A group whose paired drafter fits but is not on disk; returns the list of drafter downloads."""
    from localcode import models_catalog
    drafter = SimpleNamespace(local_path=tmp_path / "d.gguf", size_gb=1.26)
    monkeypatch.setattr(models_catalog, "drafter_for", lambda *a, **k: drafter)
    monkeypatch.setattr(module, "installed_drafter_path", lambda d: None)
    monkeypatch.setattr(module, "choice_for_quant", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(Supervisor, "_drafter_fits", lambda self, *a: True)
    calls = []
    monkeypatch.setattr(module.bootstrap, "download_drafter", lambda *a, **k: calls.append(1) or (True, ""))
    return drafter, calls


def test_a_drafter_is_fetched_on_select_only_when_the_user_agreed(tmp_path, monkeypatch):
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    _, calls = _drafter_world(monkeypatch, tmp_path)
    group = SimpleNamespace(key="g")
    s = _sup(tmp_path)
    s._select_worker(group, "m.gguf", "m")
    assert calls == [] and s.state["state"] == "ready"
    s.lock.acquire()
    s._select_worker(group, "m.gguf", "m", with_drafter=True)
    assert calls == [1] and s.state["state"] == "ready"


def test_missing_drafter_gb_is_offered_for_an_installed_version(tmp_path, monkeypatch):
    _drafter_world(monkeypatch, tmp_path)
    s = _sup(tmp_path)
    q = SimpleNamespace(filename="m.gguf", shards=())
    assert s._missing_drafter_gb(q, SimpleNamespace()) == 1.3
    monkeypatch.setattr(Supervisor, "_drafter_fits", lambda self, *a: False)
    assert s._missing_drafter_gb(q, SimpleNamespace()) == 0.0
    monkeypatch.setattr(Supervisor, "_drafter_fits", lambda self, *a: True)
    monkeypatch.setattr(module, "installed_drafter_path", lambda d: d.local_path)
    assert s._missing_drafter_gb(q, SimpleNamespace()) == 0.0


def test_select_route_takes_with_drafter_as_a_boolean():
    # The handler only passes the flag through when it is a real boolean.
    import inspect
    src = inspect.getsource(module)
    assert 'body.get("with_drafter", False)' in src and "type(with_drafter) is not bool" in src


def test_nothing_is_downloaded_in_the_background_after_a_load(tmp_path):
    s = _sup(tmp_path)
    s._closing = threading.Event()
    s.downloading = lambda *a: False
    s._current_path = tmp_path / "not-the-qwen-head.gguf"
    s._upgrade_drafter(s._current_path, [])
    assert getattr(s, "_draft_upgrade", None) is None
    assert not hasattr(module, "draft_upgrade")


def test_download_that_loses_its_drafter_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "_online", lambda timeout=5.0: True)
    s = _sup(tmp_path)
    s.download = {"filename": "m.gguf", "state": "downloading"}
    s.download_cancel = threading.Event()
    s._model_file_cache = None
    group = SimpleNamespace(key="g", community=False, mmproj_filename=None)
    _drafter_world(monkeypatch, tmp_path)
    monkeypatch.setattr(module.bootstrap, "download_drafter", lambda *a, **k: (False, "Network error: connection reset"))
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    s._quant_for = lambda g, f: None
    s._read_intent = lambda p: {}
    s._intent_path = lambda f: tmp_path / "i"
    s._drop_intent = lambda f: None
    s._update_intent = lambda *a, **k: None
    s.resume_interrupted = lambda: None
    s.state = {"state": "idle", "pct": None}
    monkeypatch.setattr(module.bootstrap, "download_model", lambda *a, **k: (True, str(tmp_path / "m.gguf")))
    s._download_worker(group, "m.gguf", "m")
    assert s.download["state"] == "done"
    assert s.download["detail"] == "Downloaded. The drafter could not be downloaded: no connection."


def test_failed_image_support_download_is_reported_not_hidden(tmp_path, monkeypatch):
    s = _sup(tmp_path)
    group = SimpleNamespace(mmproj_filename="p.gguf")
    choice = SimpleNamespace(mmproj_path=tmp_path / "p.gguf")
    monkeypatch.setattr(module, "choice_for_quant", lambda *a, **k: choice)
    monkeypatch.setattr(module.bootstrap, "download_mmproj", lambda *a, **k: (False, "Network error: timed out"))
    assert s._fetch_vision(group, "m.gguf", lambda m: None) == "no connection"


def test_adding_image_support_that_fails_ends_as_an_error(tmp_path):
    s = _sup(tmp_path)
    s.lock.release()
    s.current = "m"
    s.stop = lambda: None
    s.ensure_mmproj = lambda alias: "no connection"
    started = []
    s.start = lambda alias: started.append(alias) or True
    assert s.vision_install() == {"ok": True}
    for _ in range(100):
        if not s.lock.locked() and s.state["state"] == "error":
            break
        threading.Event().wait(0.02)
    assert s.state["state"] == "error"
    assert s.state["detail"] == "Could not add image support: no connection."
    assert started == []


def test_opening_an_installed_model_with_image_support_that_fails_is_an_error(tmp_path, monkeypatch):
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    s = _sup(tmp_path)
    s._vision_missing = lambda *a, **k: True
    s._fetch_vision = lambda g, f, p: "no connection"
    s._select_worker(SimpleNamespace(key="g"), "m.gguf", "m", vision=True)
    assert s.state["state"] == "error" and "no connection" in s.state["detail"]


# ---- plain download errors --------------------------------------------------------------

@pytest.mark.parametrize("error,category", [
    (OSError(errno.ENOSPC, "No space left on device"), "disk_full"),
    (PermissionError(errno.EACCES, "Permission denied: '/Users/x/models'"), "permission"),
    (RuntimeError("403 Forbidden"), "auth"),
])
def test_download_error_categories(error, category):
    assert bootstrap._classify_download_error(error) == category


def test_an_address_with_28_in_it_is_not_a_full_disk():
    assert bootstrap._classify_download_error(OSError("connection to 192.0.2.28 refused")) != "disk_full"


def test_our_own_folder_refusing_a_write_is_not_hugging_face_refusing_you():
    err = PermissionError(errno.EACCES, "Permission denied")
    assert bootstrap._classify_download_error(err) == "permission"
    text = bootstrap._format_download_error("permission", err)
    assert "Hugging Face" not in text and "models folder" in text


@pytest.mark.parametrize("category", ["disk_full", "permission", "auth", "not_found", "timeout", "proxy", "network", "ssl", "unknown"])
def test_download_errors_use_plain_words(category):
    text = bootstrap._format_download_error(category, RuntimeError("ConnectError: [Errno 61] /Users/x/.cache"))
    for jargon in ("ConnectError", "Errno", "/Users", "corporate CA", "catalog entry", "filename", "server.log", "—", "["):
        assert jargon not in text


def test_a_connection_failure_is_not_called_unsupported_when_checking_a_file(monkeypatch):
    import httpx
    from localcode import hf_community, gguf_header

    def boom(fetch, size=None, **k):
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(gguf_header, "read_header", boom)
    monkeypatch.setattr(hf_community, "_range_fetch", lambda url: (SimpleNamespace(close=lambda: None), None))
    verdict = hf_community.check_file("o/r", "a" * 40, "m.gguf", 10)
    assert verdict["network"] is True and "connection" in verdict["reason"]
    s = Supervisor.__new__(Supervisor)
    s._quant_for = lambda g, f: None
    monkeypatch.setattr(hf_community, "check_file", lambda *a, **k: verdict)
    assert "cannot run here" not in s._check_community_file(SimpleNamespace(hf_repo="o/r", revision="a" * 40, display_name="X"), "m.gguf")


def test_behind_a_proxy_online_means_the_proxy_answers(monkeypatch):
    import socket
    seen = []
    monkeypatch.setattr(socket, "create_connection", lambda addr, timeout=None: seen.append(addr) or (_ for _ in ()).throw(OSError()))
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    assert module._online() is False
    assert seen == [("proxy.example", 3128)]


def test_no_model_loaded_publishes_no_compaction_budget(tmp_path):
    s = _sup(tmp_path)
    s.ctx, s.ctx_total, s.slots = 0, 0, 1
    assert "budget" not in s._context_info()


def test_failed_listing_is_not_an_empty_one():
    from localcode import hf_quants
    hf_quants._failed.add("o/r")
    assert hf_quants.listing_failed("o/r")
    hf_quants._failed.discard("o/r")
    assert not hf_quants.listing_failed("o/r")


def test_entrypoint_help_has_no_em_dash_and_doctor_help_works(capsys):
    from localcode import entrypoint
    assert "—" not in entrypoint.build_parser().format_help()
    with pytest.raises(SystemExit) as stop:
        entrypoint.main(["doctor", "--help"])
    assert stop.value.code == 0 and "usage: localcode doctor" in capsys.readouterr().out


def test_models_folder_free_space_is_the_figure_the_download_check_uses(tmp_path, monkeypatch):
    from localcode import disk_space
    monkeypatch.setattr(disk_space, "free_bytes", lambda path: 42_000_000_000)
    s = Supervisor.__new__(Supervisor)
    s.models_dir = tmp_path
    assert s.models_dir_info()["free_gb"] == 42.0


def test_resume_with_no_chats_does_not_send_the_user_into_the_app(monkeypatch, capsys):
    from localcode.ui import launch
    monkeypatch.setattr(launch, "_saved_session", lambda which: None)
    src = open(launch.__file__).read()
    assert "no chats to resume yet. Run localcode to start one." in src and "Open /resume" not in src


def test_port_conflict_message_names_no_environment_variable():
    src = open(__import__("localcode.server_manager", fromlist=["x"]).__file__).read()
    assert "set LOCALCODE_PORT to a free port" not in src


def test_lost_connections_are_retried_and_other_failures_are_not():
    import errno
    import socket

    import httpx

    from localcode import bootstrap
    from localcode.ui import supervisor

    def message(error):
        return bootstrap._format_download_error(bootstrap._classify_download_error(error), error)

    for error in (ConnectionResetError(54, "Connection reset by peer"), httpx.ConnectError("x"), TimeoutError("timed out"),
                  OSError("Network is unreachable"), socket.gaierror(8, "nodename nor servname provided, or not known"),
                  httpx.RemoteProtocolError("peer closed")):
        assert supervisor._network_failure(message(error)), message(error)
    for error in (OSError(errno.ENOSPC, "No space left on device"), PermissionError(13, "denied"), RuntimeError("boom")):
        assert not supervisor._network_failure(message(error)), message(error)
    assert not supervisor._network_failure(bootstrap._format_download_error("ssl", RuntimeError("certificate verify failed")))
