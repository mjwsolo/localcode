"""What people and other apps meet when something around the model goes wrong, on a real service
(tests/real_session.py): the real supervisor process, its control API and its process guard."""
from __future__ import annotations

import contextlib
import json
import os
import signal
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from localcode.ui.control_queue import BUSY_WINDOW, CLOSED_WINDOW, NO_WINDOW
from localcode.ui.supervisor import ALREADY_RUNNING, LOAD_CANCELLED
from real_session import ROOT, Session

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="the service runs on macOS")


@pytest.fixture
def session(tmp_path):
    s = Session(tmp_path.resolve() / "home")
    yield s
    s.stop()


def done(process: subprocess.Popen, timeout: float = 60) -> tuple[int, str, str]:
    out, err = process.communicate(timeout=timeout)
    return process.returncode, out.strip(), err.strip()


def test_a_model_that_is_gone_is_not_offered_as_loaded(session):
    session.model("a-Q4_K_M")
    session.start("a-Q4_K_M")
    other_app = ("from localcode.ui import headless, ports\nfrom pathlib import Path\n"
                 "s = ports.find_running()[1]\nprint(headless._loaded(s)); print(headless._ask('hi')['isError'], headless._task_in_window('x', Path('/tmp')))")
    assert "a-Q4_K_M is loaded" in done(session.python("from localcode.ui import headless, ports; print(headless._loaded(ports.find_running()[1]))"))[1]
    os.kill(session.model_pid(), signal.SIGKILL)
    session.until(lambda: session.status()["state"] == "error")
    out = done(session.python(other_app))[1]
    assert "is loaded" not in out and out.count("memory ran out") == 2 and "True" in out, out
    assert session.call("/control/models")["current"] is None


def test_out_of_memory_is_said_plainly_and_not_tried_again_but_a_crash_restarts_once(session):
    session.model("a-Q4_K_M")
    session.start("a-Q4_K_M")
    first, guard = session.model_pid(), session.status()["process_id"]
    os.kill(first, signal.SIGSEGV)
    session.until(lambda: (s := session.status())["server_ready"] and s["process_id"] != guard)
    assert session.model_pid() != first
    os.kill(session.model_pid(), signal.SIGKILL)
    session.until(lambda: session.status()["state"] == "error")
    time.sleep(2.5)   # two rounds of the watchdog
    status = session.status()
    assert status["state"] == "error" and status["server_running"] is False and "memory ran out" in status["detail"]
    assert session.call("/server/start", {})["ok"] and session.until(lambda: session.status()["server_ready"])


def test_a_load_can_be_cancelled(session):
    session.model("big-Q4_K_M", "slow")
    session.start("big-Q4_K_M", wait="loading")
    session.until(lambda: session.status()["server_running"])
    model = session.model_pid()
    assert session.call("/cancel", {"load": True}) == {"ok": True}
    status = session.until(lambda: (s := session.status())["state"] != "loading" and s)
    assert status["detail"] == LOAD_CANCELLED and status["server_running"] is False
    assert "error" in session.call("/cancel", {"load": True})
    with pytest.raises(ProcessLookupError):
        os.kill(model, 0)


def test_a_hung_model_server_says_where_to_restart_it_and_can_be(session):
    session.model("a-Q4_K_M")
    session.start("a-Q4_K_M")
    session.answer("hang")
    status = session.until(lambda: (s := session.status()).get("state") == "error" and s)
    assert "/server" in status["detail"] and status["server_running"] is True
    session.answer("")
    assert session.call("/server/stop", {"force": True})["ok"]
    session.until(lambda: session.status()["state"] == "stopped")
    assert session.call("/server/start", {})["ok"] and session.until(lambda: session.status()["server_ready"])


def test_a_busy_mac_does_not_make_a_running_localcode_look_closed(session):
    session.start()
    session.proc.send_signal(signal.SIGSTOP)
    try:
        looking = session.python("from localcode.ui import ports; print(ports.find_running() is not None)")
        time.sleep(4)
    finally:
        session.proc.send_signal(signal.SIGCONT)
    assert done(looking)[1] == "True"


def test_two_launches_at_once_share_the_one_that_won(session):
    session.start()
    second = session.python(
        "import subprocess, sys; from localcode.ui import launch\n"
        f"sup = subprocess.Popen([sys.executable, '-m', 'localcode.ui.supervisor', '--port', '18410', '--control-port', '18411', '--server', {str(session.server)!r}])\n"
        "sup.wait(30); print(sup.returncode, launch.other_session(sup)[0])")
    assert done(second)[1] == f"{ALREADY_RUNNING} {session.port}"


RUN = """
import localcode.ui as ui
from localcode.ui import headless, launch
from pathlib import Path
agent = Path({home!r}) / "agent"
agent.write_text('#!/bin/sh\\necho "agent: $*"\\n'); agent.chmod(0o755)
ui.ui_binary_path = lambda: agent
{before}
raise SystemExit(headless.run_task("count files", Path({home!r})))
"""


def test_localcode_run_waits_for_the_model_that_is_loading(session):
    name = session.model("a-Q4_K_M", "slow")
    session.start(name, wait="loading")
    run = session.python(RUN.format(home=str(session.home), before=""))
    time.sleep(3)
    assert run.poll() is None
    session.model(name, "ok")
    code, out, err = done(run)
    assert code == 0 and f"-m localcode/{name} count files" in out and "waiting for a-Q4_K_M to load" in err


def test_localcode_run_says_why_there_is_no_model(session):
    name = session.model("a-Q4_K_M", "fail")
    session.start(name, wait="error")
    code, out, err = done(session.python(RUN.format(home=str(session.home), before="")))
    assert code == 1 and "a-Q4_K_M did not load" in err and "agent:" not in out


def test_localcode_run_does_not_join_a_localcode_that_is_closing(session):
    session.start(session.model("a-Q4_K_M"))
    # The last window closes between finding LocalCode and joining it.
    before = (f"real = launch.attached_config\ndef closes(*a):\n    r = real(*a)\n    import urllib.request, json\n"
              f"    urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:{session.port}/windows/detach', json.dumps({{'pid': {os.getpid()}}}).encode(),"
              f" {{'X-Localcode-Token': {session.token()!r}, 'Content-Type': 'application/json'}}))\n    return r\nlaunch.attached_config = closes")
    code, out, err = done(session.python(RUN.format(home=str(session.home), before=before)))
    assert code == 1 and "closing its model" in err and "agent:" not in out


def test_a_second_window_gets_the_model_the_first_is_loading(session):
    name = session.model("a-Q4_K_M", "slow")
    session.start(name, wait="loading")
    code = ("from localcode.ui import launch, ports\nfrom pathlib import Path\n"
            f"agent = Path({str(session.home)!r}) / 'window'\nagent.write_text('#!/bin/sh\\necho \"window: $*\"\\n'); agent.chmod(0o755)\n"
            f"launch.attach(*ports.find_running(), agent, Path({str(session.home)!r}), None)")
    window = session.python(code)
    time.sleep(2)
    session.model(name, "ok")
    assert f"window: -m localcode/{name}" in done(window)[1]


@contextlib.contextmanager
def window_process():
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        yield process
    finally:
        process.kill()
        process.wait()


def ask(session, body: dict) -> tuple[threading.Thread, list]:
    got: list = []
    thread = threading.Thread(target=lambda: got.append(session.call("/control", body, timeout=60)))
    thread.start()
    return thread, got


def test_a_task_ends_when_the_window_that_took_it_is_gone(session):
    session.start()
    with window_process() as window:
        caller, got = ask(session, {"action": "task", "name": "/tmp", "value": "x", "token": "t"})
        assert session.call(f"/control/next?window={window.pid}")["request"]["action"] == "task"
        time.sleep(1.5)
        assert not got   # the window is open: it works on it
        window.kill()
        window.wait()
        caller.join(10)
    assert got == [{"ok": False, "message": CLOSED_WINDOW}]


def test_a_window_that_does_not_respond_is_not_no_window(session):
    session.start()
    assert session.call("/control", {"action": "status"}, timeout=60)["message"] == NO_WINDOW
    with window_process() as window:
        assert session.call(f"/control/next?window={window.pid}") == {}
        assert session.call("/control", {"action": "status"}, timeout=60)["message"] == BUSY_WINDOW


def test_a_long_read_keeps_the_mac_awake_when_the_server_answers_late(session, monkeypatch):
    from localcode.ui.auth import KEY_ENV
    from localcode.ui.supervisor import Supervisor
    session.start(session.model("a-Q4_K_M"))
    monkeypatch.setenv(KEY_ENV, "key")
    sup = Supervisor.__new__(Supervisor)
    sup.proc, sup.port, sup.state, sup.download = session.proc, session.status()["inference_port"], {"state": "ready"}, None
    assert sup.working() is False
    session.answer("slow-slots")
    assert sup.working() is False   # idle before, so still idle
    session.answer("busy")
    assert sup.working() is True
    session.answer("slow-slots")
    assert sup.working() is True


def test_voice_setup_says_what_failed_without_paths(session):
    session.env.update(PIP_INDEX_URL="http://127.0.0.1:9/simple", PIP_RETRIES="0", PIP_DISABLE_PIP_VERSION_CHECK="1")
    session.start()
    error = session.call("/voice/setup", {}, timeout=120)["error"]
    assert error.startswith("Could not install the voice parts: ") and "pywhispercpp" in error
    assert str(session.home) not in error and "returned non-zero" not in error


def test_a_waiting_serve_stops_when_asked(session, tmp_path):
    import fcntl
    session.run.mkdir(parents=True)
    with (session.run / "serve.lock").open("a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        waiting = subprocess.Popen(
            [sys.executable, "-c", "from pathlib import Path\nimport localcode.ui.serve as s\ns.ui_binary_path = lambda: Path('/bin/ls')\n"
             f"raise SystemExit(s.serve(Path({str(tmp_path)!r})))"], env=session.env, stdin=subprocess.DEVNULL)
        time.sleep(3)
        assert waiting.poll() is None
        waiting.terminate()
        assert waiting.wait(10) == 0


def test_downloads_trust_a_certificate_installed_on_this_mac(tmp_path):
    """A company proxy that inspects traffic signs every site with its own certificate. The Keychain cannot be
    changed in a test, so the certificate comes from the system's other place for them (SSL_CERT_FILE)."""
    key, cert, ca_key, ca, request, names = (tmp_path / n for n in ("key.pem", "cert.pem", "ca-key.pem", "ca.pem", "request.pem", "names"))

    def openssl(*args: object) -> None:
        subprocess.run(["openssl", *map(str, args)], check=True, capture_output=True)
    # An authority and a site certificate it signed, each saying what it is: the defaults differ between openssl builds.
    (tmp_path / "ca.cnf").write_text("[req]\ndistinguished_name=dn\nx509_extensions=ca\nprompt=no\n[dn]\nCN=Company proxy\n"
                                     "[ca]\nbasicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign\nsubjectKeyIdentifier=hash\n")
    names.write_text("basicConstraints=CA:FALSE\nsubjectAltName=DNS:localhost\nextendedKeyUsage=serverAuth\n")
    openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", ca_key, "-out", ca, "-days", 30, "-config", tmp_path / "ca.cnf")
    openssl("req", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", request, "-subj", "/CN=localhost")
    openssl("x509", "-req", "-in", request, "-CA", ca, "-CAkey", ca_key, "-set_serial", 2, "-days", 30, "-extfile", names, "-out", cert)
    data = b"weights" * 1000

    class Files(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):  # noqa: N802
            self.do_GET()

        def do_GET(self):  # noqa: N802
            first, last = 0, len(data) - 1
            if self.headers.get("Range"):
                a, b = self.headers["Range"].removeprefix("bytes=").split("-")
                first, last = int(a), min(int(b or last), last)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
            self.send_header("Content-Length", str(last - first + 1))
            self.send_header("ETag", '"abc"')
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(data[first:last + 1])

    server = HTTPServer(("127.0.0.1", 0), Files)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    code = ("import sys; from pathlib import Path; from localcode.system_trust import use_system_certificates; from localcode.transfer import download\n"
            f"print(use_system_certificates()); download('https://localhost:{server.server_port}/m.gguf', Path(sys.argv[1]), workers=1)")
    env = {**os.environ, "HOME": str(tmp_path), "PYTHONPATH": str(ROOT / "src"), "NO_PROXY": "*"}
    env.pop("SSL_CERT_FILE", None)
    try:
        refused = subprocess.run([sys.executable, "-c", code, str(tmp_path / "a")], env=env, capture_output=True, text=True, timeout=90)
        assert refused.returncode != 0 and "certificate" in refused.stderr.lower()
        trusted = subprocess.run([sys.executable, "-c", code, str(tmp_path / "b")], env={**env, "SSL_CERT_FILE": str(ca)},
                                 capture_output=True, text=True, timeout=90)
        assert trusted.returncode == 0, trusted.stderr[-600:]
        assert (tmp_path / "b").read_bytes() == data and trusted.stdout.startswith("True")
    finally:
        server.shutdown()


def test_the_real_reason_of_a_failed_extra_download_is_kept():
    from localcode import bootstrap
    from localcode.ui.supervisor import OFFLINE_DETAIL, _plain_reason
    for category in ("auth", "not_found", "rate_limited", "proxy", "ssl", "permission", "changed"):
        reason = _plain_reason(bootstrap._format_download_error(category, OSError("x")))
        assert reason == bootstrap._SHORT_REASONS[category]
    assert _plain_reason(bootstrap._format_download_error("network", OSError("x"))) == "no connection"
    assert _plain_reason("KeyError: 'x'") == "something went wrong"
    assert "internet" not in OFFLINE_DETAIL and "Hugging Face" in OFFLINE_DETAIL
    assert json.dumps(OFFLINE_DETAIL)
