"""Closing one LocalCode window must not stop the model other windows still use."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import Mock

import pytest

from localcode.ui import launch
from localcode.ui import supervisor as sv
from localcode.ui.auth import TOKEN_ENV, control_headers
from localcode.ui.http import local_urlopen
from localcode.ui.supervisor import Supervisor, WindowLeases


@pytest.fixture(autouse=True)
def isolated_run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir()


def test_model_stays_while_another_window_is_attached():
    live = {100, 200, 300}
    leases = WindowLeases(100, alive=lambda pid: pid in live)
    assert leases.attach(200) and leases.attach(300)
    live.discard(100)                       # the window that started the model closed
    assert leases.remaining() == 2
    assert leases.detach(200) == 1
    assert not leases.closing
    assert leases.detach(300) == 0          # the last window closed
    assert leases.closing
    assert not leases.attach(400)           # nobody joins a model that is stopping


def test_window_that_dies_without_detaching_is_dropped():
    live = {100, 200}
    leases = WindowLeases(100, alive=lambda pid: pid in live)
    leases.attach(200)
    assert leases.detach(100) == 1
    live.discard(200)                       # killed, never released its lease
    assert leases.remaining() == 0 and leases.closing


def test_owner_detach_reports_other_windows():
    leases = WindowLeases(100, alive=lambda pid: True)
    assert leases.detach(100) == 0
    leases = WindowLeases(100, alive=lambda pid: True)
    leases.attach(200)
    assert leases.detach(100) == 1


def _control_server(tmp_path, monkeypatch, leases):
    s = Supervisor.__new__(Supervisor)
    s.control_token = "tok"
    s.windows = leases
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), sv.make_handler(s))
    except PermissionError:
        pytest.skip("Sandbox disallows binding a loopback listener")
    s.control_port = server.server_port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv(TOKEN_ENV, "tok")
    return server


def _post(port, path, pid):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=json.dumps({"pid": pid}).encode(),
        headers={**control_headers("tok"), "Content-Type": "application/json"}, method="POST")
    with local_urlopen(req, timeout=2) as r:
        return json.load(r)


def test_closing_the_first_window_keeps_the_model_for_a_fake_second_window(tmp_path, monkeypatch):
    import os
    me, other = os.getpid(), 4242424
    live = {me, other}
    server = _control_server(tmp_path, monkeypatch, WindowLeases(me, alive=lambda pid: pid in live))
    port = server.server_port
    try:
        assert _post(port, "/windows/attach", other) == {"ok": True}
        sup = Mock()
        sup.poll.return_value = None
        stopped = []
        monkeypatch.setattr(launch, "_shutdown_supervisor", lambda p: stopped.append(p))
        assert launch._release_supervisor(sup, port) is False   # the second window keeps it
        assert stopped == []
        assert _post(port, "/windows/detach", other) == {"ok": True, "remaining": 0}
        # A window arriving after the last one left is told to relaunch.
        assert launch._window_lease(port, "attach")[0] == 409
    finally:
        server.shutdown()
        server.server_close()


def test_last_window_stops_the_model(tmp_path, monkeypatch):
    import os
    server = _control_server(tmp_path, monkeypatch, WindowLeases(os.getpid(), alive=lambda pid: True))
    try:
        sup = Mock()
        sup.poll.return_value = None
        stopped = []
        monkeypatch.setattr(launch, "_shutdown_supervisor", lambda p: stopped.append(p))
        assert launch._release_supervisor(sup, server.server_port) is True
        assert stopped == [sup]
    finally:
        server.shutdown()
        server.server_close()


def test_unreachable_supervisor_is_stopped_as_before(monkeypatch):
    sup = Mock()
    sup.poll.return_value = None
    stopped = []
    monkeypatch.setattr(launch, "_window_lease", lambda *a, **k: (0, {}))
    monkeypatch.setattr(launch, "_shutdown_supervisor", lambda p: stopped.append(p))
    assert launch._release_supervisor(sup, 1) is True and stopped == [sup]


def test_attached_window_takes_and_releases_a_lease(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(launch, "read_auth_file", lambda _: None)
    monkeypatch.setattr(launch, "run_dir", lambda: tmp_path)
    monkeypatch.setattr(launch, "runtime_env", lambda *a, **k: {})
    monkeypatch.setattr(launch.subprocess, "call", lambda *a, **k: calls.append("ui") or 0)
    monkeypatch.setattr(launch, "_window_lease", lambda ctrl, action, timeout=3.0: (
        calls.append(action) or (200, {"ok": True, "remaining": 0})))
    status = {"port": 8123, "inference_port": 8123, "ctx": 4096, "current": "m"}
    assert launch.attach(8323, status, tmp_path / "ui", tmp_path, None) == 0
    assert calls == ["attach", "ui", "detach"]


def test_attach_refused_while_the_model_is_stopping(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(launch, "read_auth_file", lambda _: None)
    monkeypatch.setattr(launch, "run_dir", lambda: tmp_path)
    monkeypatch.setattr(launch, "runtime_env", lambda *a, **k: {})
    monkeypatch.setattr(launch.subprocess, "call", lambda *a, **k: pytest.fail("UI must not open"))
    monkeypatch.setattr(launch, "_window_lease", lambda *a, **k: (409, {"error": "closing"}))
    status = {"port": 8123, "inference_port": 8123, "ctx": 4096, "current": "m"}
    assert launch.attach(8323, status, tmp_path / "ui", tmp_path, None) == 1
    assert "closing" in capsys.readouterr().err
