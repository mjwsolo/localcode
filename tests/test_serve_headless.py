"""`localcode serve` and `localcode remote`: no model, no GPU, the UI binary faked."""
from __future__ import annotations

import json
import os
import plistlib
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from localcode.ui import launch, remote, serve


# ── a fake host control socket ───────────────────────────────────────


class FakeHost:
    """Answers the host's JSON-lines protocol from a script the test controls."""

    def __init__(self, state: dict) -> None:
        # Unix socket paths are limited to 104 bytes on macOS: keep it short.
        self.dir = Path(tempfile.mkdtemp(prefix="lch", dir="/tmp"))
        self.path = self.dir / "host.sock"
        self.state = state
        self.received: list[dict] = []
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(str(self.path))
        self.sock.listen(8)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with conn:
                data = b""
                while b"\n" not in data:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                message = json.loads(data.split(b"\n")[0])
                self.received.append(message)
                conn.sendall(json.dumps(self.answer(message)).encode() + b"\n")

    def answer(self, message: dict) -> dict:
        op = message["op"]
        if op == "state":
            return self.state
        if op == "link":
            return {"link": "http://mac.example.ts.net:7777/", "qr": "[QR]"}
        if op in {"signout", "allow", "revoke"}:
            return {"ok": True}
        return {"error": "unknown op"}

    def ops(self) -> list[str]:
        return [m["op"] for m in self.received]

    def close(self) -> None:
        self.sock.close()
        shutil.rmtree(self.dir, ignore_errors=True)


@pytest.fixture
def host(monkeypatch):
    fake = FakeHost({"port": 7777, "addresses": [{"kind": "tailscale", "host": "mac.example.ts.net"}],
                     "devices": [], "signedOut": []})
    monkeypatch.setattr(remote, "socket_path", lambda: fake.path)
    yield fake
    fake.close()


def _out():
    lines: list[str] = []
    return lines, lambda *parts: lines.append(" ".join(str(p) for p in parts))


# ── remote commands ──────────────────────────────────────────────────


def test_remote_without_a_host_says_how_to_serve(monkeypatch, capsys):
    monkeypatch.setattr(remote, "socket_path", lambda: Path("/tmp/no-such-localcode-host.sock"))
    assert remote.devices() == 1
    assert "LocalCode isn't serving on this Mac. Run: localcode serve --install" in capsys.readouterr().err


def test_link_shows_address_and_qr_without_pairing(host):
    lines, out = _out()
    assert remote.link(out=out) == 0
    text = "\n".join(lines)
    assert "[QR]" in text and "http://mac.example.ts.net:7777/" in text
    assert "same Tailscale account" in text and "No pairing needed" in text
    assert host.ops() == ["state", "link"]


def test_main_defaults_to_link_and_pair_is_an_alias(host, capsys):
    assert remote.main([]) == 0
    assert remote.main(["pair"]) == 0
    assert capsys.readouterr().out.count("No pairing needed") == 2
    assert host.ops().count("link") == 2


@pytest.mark.parametrize("problem,words", [("no-tailscale", "isn't running"),
                                           ("no-tailscale-cli", "command line tool"),
                                           ("network-overlap", "same addresses as Tailscale")])
def test_tailscale_problems_are_one_line(host, capsys, problem, words):
    host.state["problem"] = problem
    assert remote.link(out=lambda *_: None) == 1
    err = capsys.readouterr().err.strip()
    assert words in err and "\n" not in err
    assert "link" not in host.ops()


def _two_devices(host):
    host.state["devices"] = [{"id": "d1", "name": "iPhone", "created": 1, "lastSeen": time.time() * 1000}]
    host.state["signedOut"] = [{"node": "n9", "name": "iPad", "at": time.time() * 1000}]


def test_devices_are_numbered_and_signed_out_ones_marked(host):
    _two_devices(host)
    lines, out = _out()
    assert remote.devices(out=out) == 0
    assert lines[0].startswith("1. iPhone, last seen today at")
    assert lines[1].startswith("2. iPad, signed out") and "remote allow 2" in lines[1]


def test_signout_one_device_and_allow_it_again(host):
    _two_devices(host)
    lines, out = _out()
    assert remote.signout("1", out=out) == 0
    assert {"op": "signout", "id": "d1"} in host.received
    assert remote.allow("2", out=out) == 0
    assert {"op": "allow", "node": "n9"} in host.received
    assert "Signed out iPhone" in lines[0] and "Allowed iPad" in lines[1]


def test_signout_and_allow_reject_wrong_numbers(host, capsys):
    _two_devices(host)
    assert remote.signout("2", out=lambda *_: None) == 1
    assert remote.signout("7", out=lambda *_: None) == 1
    assert remote.allow("1") == 1
    assert remote.allow("") == 1
    assert not {"signout", "allow"} & set(host.ops())
    assert "not a signed-in device" in capsys.readouterr().err


def test_signout_all_asks_first(host):
    _two_devices(host)
    lines, out = _out()
    assert remote.signout(ask=lambda _p: "n", out=out) == 1
    assert "revoke" not in host.ops()
    assert remote.signout("all", ask=lambda _p: "y", out=out) == 0
    assert host.ops()[-1] == "revoke"


def test_remote_help_and_unknown(capsys):
    assert remote.main(["--help"]) == 0
    assert remote.main(["bogus"]) == 2
    assert remote.main(["allow"]) == 2
    assert remote.main(["devices", "extra"]) == 2
    assert "unknown remote command" in capsys.readouterr().err


def test_urls_bracket_ipv6():
    state = {"port": 9, "addresses": [{"kind": "tailscale", "host": "fd7a::1"}, {"kind": "tailscale", "host": "a"}]}
    assert remote.urls(state) == ["http://[fd7a::1]:9/", "http://a:9/"]


# ── the LaunchAgent ──────────────────────────────────────────────────


def test_plist_runs_this_install_and_restarts_after_crashes(tmp_path):
    data = plistlib.loads(plistlib.dumps(serve.plist_dict(tmp_path / "ws", log=tmp_path / "serve.log")))
    assert data["Label"] == "com.localcode.serve"
    assert data["ProgramArguments"] == [sys.executable, "-m", "localcode", "serve", "--dir", str(tmp_path / "ws")]
    assert data["RunAtLoad"] is True
    assert data["KeepAlive"] == {"SuccessfulExit": False}
    assert data["ThrottleInterval"] == 10
    assert data["StandardOutPath"] == data["StandardErrorPath"] == str(tmp_path / "serve.log")
    assert "/usr/bin" in data["EnvironmentVariables"]["PATH"]
    assert serve.plist_dict(None)["ProgramArguments"][-1] == "serve"


def test_install_and_uninstall_use_launchctl(monkeypatch, tmp_path, capsys):
    plist = tmp_path / "LaunchAgents" / "com.localcode.serve.plist"
    monkeypatch.setattr(serve, "plist_path", lambda: plist)
    monkeypatch.setattr(serve, "log_path", lambda: tmp_path / "logs" / "serve.log")
    monkeypatch.setattr(serve, "_importable_without_path", lambda: True)
    calls: list[tuple] = []
    loaded = {"yes": False}

    def launchctl(*args):
        calls.append(args)
        if args[0] == "print":
            return SimpleNamespace(returncode=0 if loaded["yes"] else 113, stdout="\tpid = 42\n", stderr="")
        if args[0] == "bootstrap":
            loaded["yes"] = True
        if args[0] == "bootout":
            loaded["yes"] = False
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(serve, "_launchctl", launchctl)
    assert serve.install(None) == 0
    assert plistlib.loads(plist.read_bytes())["Label"] == serve.LABEL
    assert ("bootstrap", f"gui/{os.getuid()}", str(plist)) in calls
    assert "Installed the LocalCode background service" in capsys.readouterr().out
    calls.clear()
    assert serve.install(tmp_path) == 0          # reinstall replaces the running one
    assert ("bootout", f"gui/{os.getuid()}/{serve.LABEL}") in calls
    assert "Updated" in capsys.readouterr().out
    assert serve.agent_state() == (True, 42)
    assert serve.uninstall() == 0
    assert not plist.exists() and not loaded["yes"]
    assert serve.uninstall() == 0
    assert "not installed" in capsys.readouterr().out


def test_install_without_a_desktop_session_uses_cron(monkeypatch, tmp_path, capsys):
    plist = tmp_path / "LaunchAgents" / "com.localcode.serve.plist"
    monkeypatch.setattr(serve, "plist_path", lambda: plist)
    log = tmp_path / "logs" / "serve.log"
    monkeypatch.setattr(serve, "log_path", lambda: log)
    monkeypatch.setattr(serve, "_importable_without_path", lambda: True)
    monkeypatch.setattr(serve.time, "sleep", lambda _s: None)
    table = {"lines": ["0 3 * * * backup.sh"]}
    monkeypatch.setattr(serve, "_crontab_read", lambda: list(table["lines"]))
    monkeypatch.setattr(serve, "_crontab_write", lambda lines: table.update(lines=list(lines)) or True)
    monkeypatch.setattr(serve, "_serve_pids", lambda: [])
    started = []
    monkeypatch.setattr(serve.subprocess, "Popen", lambda args, **kw: started.append(args))

    def launchctl(*args):
        if args[0] == "bootstrap":
            return SimpleNamespace(returncode=125, stdout="", stderr="Bootstrap failed: 125: Domain does not support specified action")
        return SimpleNamespace(returncode=113 if args[0] == "print" else 0, stdout="", stderr="")

    monkeypatch.setattr(serve, "_launchctl", launchctl)
    assert serve.install(None) == 0
    assert table["lines"][0] == "0 3 * * * backup.sh"
    assert any(line.startswith("@reboot ") and serve.CRON_TAG in line for line in table["lines"])
    assert any(line.startswith("* * * * * ") and serve.CRON_TAG in line for line in table["lines"])
    assert started and started[0][-2:] == ["-m", "localcode"][:0] + ["localcode", "serve"]
    assert "No password" in capsys.readouterr().out
    assert serve.install(None) == 0                       # reinstall does not duplicate entries
    assert sum(serve.CRON_TAG in line for line in table["lines"]) == 2
    assert serve.uninstall() == 0
    assert table["lines"] == ["0 3 * * * backup.sh"]


def test_install_refuses_an_interpreter_launchd_cannot_use(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(serve, "plist_path", lambda: tmp_path / "x.plist")
    monkeypatch.setattr(serve, "_importable_without_path", lambda: False)
    assert serve.install(None) == 1
    assert not (tmp_path / "x.plist").exists()
    assert "pip install -U localcode" in capsys.readouterr().err


def test_status_reports_service_model_address_and_devices(monkeypatch, host, tmp_path, capsys):
    monkeypatch.setattr(serve, "plist_path", lambda: tmp_path / "p.plist")
    (tmp_path / "p.plist").write_text("x")
    monkeypatch.setattr(serve, "agent_state", lambda: (True, 77))
    monkeypatch.setattr("localcode.ui.ports.find_running", lambda: (8330, {"current": "gemma-4-12b-it-Q4"}))
    host.state["devices"] = [{"id": "d", "name": "iPhone", "created": 0, "lastSeen": 0}]
    assert serve.status() == 0
    out = capsys.readouterr().out
    assert "installed, running (pid 77)" in out
    assert "Model: gemma-4-12b-it-Q4" in out
    assert "http://mac.example.ts.net:7777/" in out and "Port: 7777" in out
    assert "iPhone, last used never" in out


# ── which model ──────────────────────────────────────────────────────


def test_last_used_model_when_on_disk(monkeypatch, tmp_path):
    state = tmp_path / "state"
    (state / "localcode-agent").mkdir(parents=True)
    (state / "localcode-agent" / "model.json").write_text(json.dumps(
        {"recent": [{"providerID": "other", "modelID": "x"}, {"providerID": "localcode", "modelID": "my-model-Q4"}]}))
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    models = tmp_path / "models"
    models.mkdir()
    assert serve.last_used_alias() == "my-model-Q4"
    monkeypatch.setattr("localcode.models_catalog.CHOICES", [])
    assert serve.choose_model(models) is None          # not on disk, nothing installed: no download, no model
    (models / "my-model-Q4.gguf").write_bytes(b"GGUF")
    assert serve.choose_model(models) == "my-model-Q4"


def test_best_installed_model_otherwise(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "none"))
    models = tmp_path / "models"
    models.mkdir()
    a = SimpleNamespace(key="a", filename="a.gguf", size_bytes=0)
    b = SimpleNamespace(key="b", filename="b.gguf", size_bytes=0)
    monkeypatch.setattr("localcode.models_catalog.CHOICES", [a, b])
    seen = {}
    monkeypatch.setattr("localcode.models_catalog.best_fitting", lambda choices: seen.setdefault("c", choices)[-1])
    monkeypatch.setattr(launch, "_model_alias", lambda key, d: key)
    (models / "b.gguf").write_bytes(b"GGUF")
    assert serve.choose_model(models) == "b"
    assert seen["c"] == [b]                              # only models already on disk are considered


def test_best_fitting_is_none_when_nothing_fits():
    from localcode import models_catalog
    assert models_catalog.best_fitting([], ram_gb=16) is None


# ── the serve loop ───────────────────────────────────────────────────


def _fake_ui(tmp_path: Path, crash_first: int) -> Path:
    """A stand-in for localcode-ui: logs each start, the first runs exit 3, later ones wait."""
    script = tmp_path / "localcode-ui"
    script.write_text(textwrap.dedent(f"""\
        #!/bin/sh
        echo "$@ $LOCALCODE_CONTROL_URL" >> "{tmp_path}/starts"
        n=$(wc -l < "{tmp_path}/starts")
        if [ "$n" -le {crash_first} ]; then exit 3; fi
        echo $$ >> "{tmp_path}/pids"
        exec sleep 60
        """))
    script.chmod(0o755)
    return script


def _wait_for(predicate, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return False


class FakeProcess:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code


def _server(monkeypatch, tmp_path, crash_first=0):
    monkeypatch.setattr(serve, "BACKOFF_START_S", 0.05)
    monkeypatch.setattr(serve, "POLL_S", 0.02)
    monkeypatch.setattr(serve, "run_dir", lambda: tmp_path / "run")
    monkeypatch.setattr(launch, "_get_json", lambda url, timeout=1.0: {"current": "m", "port": 1})
    monkeypatch.setattr(launch, "runtime_env", lambda config, ctrl, trust_project=False: {
        **os.environ, "LOCALCODE_CONTROL_URL": f"http://127.0.0.1:{ctrl}"})
    log = serve.Log(tmp_path / "serve.log", echo=False)
    return serve.Server(tmp_path, log, ui_bin=_fake_ui(tmp_path, crash_first),
                        llama_server=tmp_path / "llama-server", models_dir=tmp_path / "models")


def test_serve_owns_a_supervisor_holds_it_and_restarts_a_crashed_host(monkeypatch, tmp_path):
    sup = FakeProcess()
    started, released = [], []
    monkeypatch.setattr("localcode.ui.ports.find_running", lambda: None)
    monkeypatch.setattr(serve, "choose_model", lambda d, log=None: "m")

    def start_supervisor(server, models_dir, alias, trust_project=False):
        started.append(alias)
        return sup, 8124, 8330, open(os.devnull, "wb")

    monkeypatch.setattr(launch, "start_supervisor", start_supervisor)
    monkeypatch.setattr(launch, "owned_config", lambda *a: True)
    monkeypatch.setattr(launch, "_release_supervisor", lambda p, ctrl: released.append((p, ctrl)) or True)
    server = _server(monkeypatch, tmp_path, crash_first=2)
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        assert _wait_for(lambda: (tmp_path / "starts").exists()
                         and len((tmp_path / "starts").read_text().splitlines()) >= 3)
        assert _wait_for(lambda: server.host is not None and server.host.poll() is None)
        host_pid = server.host.pid
    finally:
        server.stopping.set()
        thread.join(15)
    assert not thread.is_alive()
    assert started == ["m"]                           # one supervisor, kept across host restarts
    assert released == [(sup, 8330)]                  # the lease released on the way out
    starts = (tmp_path / "starts").read_text().splitlines()
    assert starts[0] == f"host --dir {tmp_path} http://127.0.0.1:8330"
    assert server.host is None
    assert not _alive(host_pid)
    log = (tmp_path / "serve.log").read_text()
    assert log.count("stopped unexpectedly (exit 3)") == 2
    assert "restarting in 0.05 s" in log and "restarting in 0.1 s" in log
    assert "loading m" in log and log.rstrip().endswith("stopped")


def test_serve_joins_a_running_session_and_leaves_its_model(monkeypatch, tmp_path):
    from localcode import __version__
    leases = []
    monkeypatch.setattr("localcode.ui.ports.find_running",
                        lambda: (8331, {"version": __version__, "port": 1, "current": "m"}))
    monkeypatch.setattr(launch, "attached_config", lambda ctrl, status, path: path.write_text("{}") or "m")
    monkeypatch.setattr(launch, "_window_lease", lambda ctrl, action: leases.append((ctrl, action)) or (200, {}))
    monkeypatch.setattr(launch, "_other_windows", lambda ctrl: leases.append((ctrl, "detach")) or 1)
    monkeypatch.setattr(launch, "start_supervisor", lambda *a, **k: pytest.fail("must not start a second model"))
    server = _server(monkeypatch, tmp_path)
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        assert _wait_for(lambda: (tmp_path / "starts").exists())
        config = server.session.config_path
        assert config.exists()
    finally:
        server.stopping.set()
        thread.join(15)
    assert leases == [(8331, "attach"), (8331, "detach")]
    assert not config.exists()
    assert "joined the model service" in (tmp_path / "serve.log").read_text()


def test_serve_restarts_the_model_service_when_it_dies(monkeypatch, tmp_path):
    procs = []
    monkeypatch.setattr("localcode.ui.ports.find_running", lambda: None)
    monkeypatch.setattr(serve, "choose_model", lambda d, log=None: None)

    def start_supervisor(server, models_dir, alias, trust_project=False):
        procs.append(FakeProcess())
        return procs[-1], 8124, 8330 + len(procs), open(os.devnull, "wb")

    monkeypatch.setattr(launch, "start_supervisor", start_supervisor)
    monkeypatch.setattr(launch, "owned_config", lambda *a: True)
    monkeypatch.setattr(launch, "_release_supervisor", lambda p, ctrl: True)
    server = _server(monkeypatch, tmp_path)
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        assert _wait_for(lambda: _started(tmp_path).endswith("8331"))
        procs[0].code = 1
        assert _wait_for(lambda: _started(tmp_path).endswith("8332"))
        assert len(procs) == 2
    finally:
        server.stopping.set()
        thread.join(15)
    starts = (tmp_path / "starts").read_text().splitlines()
    assert starts[-1].endswith("http://127.0.0.1:8332")   # the host follows the new service
    assert "no model loaded" in (tmp_path / "serve.log").read_text()


def test_a_model_that_fails_to_load_falls_back_to_serving_without_one(monkeypatch, tmp_path):
    aliases = []
    monkeypatch.setattr("localcode.ui.ports.find_running", lambda: None)
    monkeypatch.setattr(serve, "choose_model", lambda d, log=None: "big")
    monkeypatch.setattr(launch, "start_supervisor", lambda s, d, alias, trust_project=False: (
        aliases.append(alias), (FakeProcess(), 1, 2, open(os.devnull, "wb")))[1])
    monkeypatch.setattr(launch, "owned_config", lambda sup, alias, *a: alias is None)
    monkeypatch.setattr(launch, "_shutdown_supervisor", lambda p: None)
    monkeypatch.setattr(launch, "_release_supervisor", lambda p, ctrl: True)
    server = _server(monkeypatch, tmp_path)
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        assert _wait_for(lambda: server.host is not None)
    finally:
        server.stopping.set()
        thread.join(15)
    assert aliases == ["big", None]


def test_sigterm_stops_serve_cleanly(tmp_path):
    """A real `serve()` process: SIGTERM stops the host, releases the lease and exits 0."""
    src = Path(__file__).resolve().parent.parent / "src"
    script = tmp_path / "run_serve.py"
    script.write_text(textwrap.dedent(f"""\
        import os, sys
        sys.path.insert(0, {str(src)!r})
        from pathlib import Path
        from localcode.ui import launch, serve
        tmp = Path({str(tmp_path)!r})
        serve.log_path = lambda: tmp / "serve.log"
        serve.run_dir = lambda: tmp / "run"
        serve.ui_binary_path = lambda: tmp / "localcode-ui"
        launch._llama_server = lambda: tmp / "llama-server"
        import localcode.ui.ports as ports
        ports.find_running = lambda: None
        serve.choose_model = lambda d, log=None: None
        class P:
            def poll(self): return None
        launch.start_supervisor = lambda *a, **k: (P(), 1, 8330, open(os.devnull, "wb"))
        launch.owned_config = lambda *a: True
        launch._get_json = lambda url, timeout=1.0: {{"current": None}}
        launch._release_supervisor = lambda p, ctrl: (tmp / "released").write_text("yes") or True
        launch.runtime_env = lambda c, ctrl, trust_project=False: dict(os.environ)
        sys.exit(serve.serve(tmp))
        """))
    _fake_ui(tmp_path, crash_first=0)
    proc = subprocess.Popen([sys.executable, str(script)], stdin=subprocess.DEVNULL)
    try:
        assert _wait_for(lambda: (tmp_path / "pids").exists(), timeout=20)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=20) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    assert (tmp_path / "released").read_text() == "yes"
    assert (tmp_path / "serve.log").read_text().rstrip().endswith("stopped")
    for pid in (tmp_path / "pids").read_text().split():
        assert _wait_for(lambda: not _alive(int(pid)), timeout=5)


def _started(tmp_path: Path) -> str:
    try:
        return (tmp_path / "starts").read_text().strip().splitlines()[-1]
    except (OSError, IndexError):
        return ""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); ps shows it as Z.
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


def test_state_while_not_sharing_is_not_an_error(host, capsys):
    host.state.update(port=0, addresses=[], error="waiting for Tailscale")
    assert remote.request({"op": "state"}, path=host.path)["port"] == 0
    assert remote.link(out=lambda *_: None) == 1
    assert "still starting (waiting for Tailscale)" in capsys.readouterr().err
    assert "link" not in host.ops()


def test_other_errors_raise(host):
    with pytest.raises(remote.HostError, match="unknown op"):
        remote.request({"op": "nope"}, path=host.path)


def test_default_workspace_is_a_localcode_folder_not_home(tmp_path, monkeypatch):
    # The home folder holds macOS-protected Desktop/Documents/Downloads; serving it made the Mac ask for access.
    from pathlib import Path
    from localcode.ui import serve as serve_mod
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    folder = serve_mod.default_workspace()
    assert folder == tmp_path / "LocalCode" and folder.is_dir()
