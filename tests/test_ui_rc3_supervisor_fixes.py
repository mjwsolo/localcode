"""Regression tests for the rc3 supervisor / launcher fixes.

No model weights and no llama-server: fake processes and loopback HTTP servers
stand in for them.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from localcode.ui import supervisor as sv
from localcode.ui.supervisor import LoadWatch, Supervisor, _link_into


@pytest.fixture(autouse=True)
def isolated_run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir()


def _serve(handler_cls):
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    except PermissionError:
        pytest.skip("Sandbox disallows binding a loopback listener")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _recorder(routes: dict[str, tuple[int, dict, bytes]]):
    """A loopback server that records every request's headers and answers from routes."""
    seen: list[tuple[str, dict]] = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            seen.append((self.path, dict(self.headers)))
            code, headers, body = routes.get(self.path, (404, {}, b"{}"))
            self.send_response(code)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return _serve(H), seen


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _bare(tmp_path) -> Supervisor:
    s = Supervisor.__new__(Supervisor)
    s.lock = threading.Lock()
    s._process_lock = threading.RLock()
    s._closing = threading.Event()
    s.cancel = threading.Event()
    s._warm_stop = threading.Event()
    s._warm_replay = None
    s._budget_lock = threading.Lock()
    s.active = {}
    s.proc = None
    s.current = None
    s.state = {"state": "idle", "model": None, "detail": "", "pct": None}
    s.models_dir = tmp_path / "models"
    s.models_dir.mkdir(exist_ok=True)
    s.server_bin = "llama-server"
    s.port = _free_port()
    s.log = open(tmp_path / "server.log", "ab", buffering=0)  # noqa: SIM115
    return s


def _wait(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


# 1. crash watchdog survives a failing restart ------------------------------

def _crashed_supervisor(tmp_path):
    s = _bare(tmp_path)
    s.current = "m"
    s.state = {"state": "ready", "model": "m", "detail": "", "pct": None}
    # Crashed until a restart is attempted; afterwards nothing new to report.
    s.attempts = 0
    s._server_failure = lambda: {} if s.attempts else {"detail": "Model server crashed (SIGSEGV). Open /server to restart."}
    s.stops = 0

    def stop():
        s.stops += 1
    s.stop = stop
    return s


def test_watchdog_survives_an_exception_in_start(tmp_path):
    s = _crashed_supervisor(tmp_path)

    def boom(alias):
        s.attempts += 1
        raise RuntimeError("model folder vanished")
    s.start = boom
    t = threading.Thread(target=s.crash_watchdog, kwargs={"interval": 0.01}, daemon=True)
    t.start()
    try:
        assert _wait(lambda: s.state["state"] == "error")
        assert "Could not restart" in s.state["detail"] and "/server" in s.state["detail"]
        assert s.stops == 1
        assert not s.lock.locked()
        time.sleep(0.05)
        assert t.is_alive(), "the watchdog thread must keep running"
    finally:
        s._closing.set()
        t.join(2)


def test_watchdog_stops_a_half_loaded_server_when_start_fails(tmp_path):
    s = _crashed_supervisor(tmp_path)
    def fail(alias):
        s.attempts += 1
        return False
    s.start = fail
    t = threading.Thread(target=s.crash_watchdog, kwargs={"interval": 0.01}, daemon=True)
    t.start()
    try:
        assert _wait(lambda: s.state["state"] == "error")
        assert s.stops == 1
    finally:
        s._closing.set()
        t.join(2)


# 2. vision install --------------------------------------------------------

@pytest.mark.parametrize("failure", ["start_false", "exception"])
def test_vision_install_failure_stops_and_reports_error(tmp_path, failure):
    s = _bare(tmp_path)
    s.current = "m"
    s.cancel = threading.Event()
    s.stops = 0
    s.stop = lambda: setattr(s, "stops", s.stops + 1)
    if failure == "exception":
        s.ensure_mmproj = lambda alias: (_ for _ in ()).throw(OSError("disk full"))
        s.start = lambda alias: True
    else:
        s.ensure_mmproj = lambda alias: None
        s.start = lambda alias: False
    assert s.vision_install() == {"ok": True}
    assert _wait(lambda: not s.lock.locked() and s.state["state"] == "error")
    assert s.stops == 1
    assert s.active == {}


# 3. say never parses the text as options ----------------------------------

def test_speech_text_starting_with_a_dash_is_not_an_option(tmp_path, monkeypatch):
    s = _bare(tmp_path)
    calls = []
    monkeypatch.setattr(sv.shutil, "which", lambda name: "/usr/bin/say")
    monkeypatch.setattr(sv.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", ""))
    monkeypatch.setattr(sv.subprocess, "Popen", lambda argv, **k: calls.append(argv))
    assert s._voice_speak("-o /tmp/x.aiff hello")["ok"] is True
    assert calls == [["say", "--", "-o /tmp/x.aiff hello"]]


# 4. the control token only goes to a proven supervisor ---------------------

def _write_auth(tmp_path, token="secret-token"):
    from localcode.ui.auth import write_auth_file
    write_auth_file(tmp_path / "run", token, "key")


def test_port_scan_never_sends_the_token_to_another_service(tmp_path):
    from localcode.ui import ports
    _write_auth(tmp_path)
    foreign, seen = _recorder({"/status": (200, {}, json.dumps({"port": 1}).encode())})
    try:
        port = foreign.server_port
        # No identity file: nothing is asked at all.
        assert ports.find_running(range(port, port + 1)) is None
        # An identity file naming this port, but the service there does not know the nonce.
        ports.write_identity(tmp_path / "run", port, "the-nonce")
        assert ports.find_running(range(port, port + 1)) is None
        free = _free_port()
        assert ports.choose_ports(model_ports=range(free, free + 1), control_ports=[port, _free_port()])
        assert all("X-Localcode-Token" not in h and "x-localcode-token" not in {k.lower() for k in h}
                   for _, h in seen), seen
        assert all(path == "/whoami" for path, _ in seen)
    finally:
        foreign.shutdown()
        foreign.server_close()


def test_running_supervisor_is_found_after_whoami(tmp_path):
    from localcode.ui import ports
    _write_auth(tmp_path)
    who = json.dumps({"service": "localcode-supervisor", "nonce": "the-nonce", "pid": os.getpid()}).encode()
    real, seen = _recorder({"/whoami": (200, {}, who), "/status": (200, {}, json.dumps({"port": 8123}).encode())})
    try:
        ports.write_identity(tmp_path / "run", real.server_port, "the-nonce")
        found = ports.find_running(range(real.server_port, real.server_port + 1))
        assert found == (real.server_port, {"port": 8123})
        assert [p for p, _ in seen] == ["/whoami", "/status"]
        assert "X-Localcode-Token" not in seen[0][1]
        assert seen[1][1].get("X-Localcode-Token") == "secret-token"
        with pytest.raises(RuntimeError, match="already running"):
            ports.choose_ports(control_ports=[real.server_port])
    finally:
        real.shutdown()
        real.server_close()


def test_listening_pid_is_found_read_only(tmp_path):
    from localcode.ui import ports
    server, _ = _recorder({})
    try:
        # Our own listener: lsof reports this test process, never anything else.
        assert ports._listening_pids([server.server_port]) == {server.server_port: os.getpid()}
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("case", ["not_a_supervisor", "other_user", "other_port", "legacy_supervisor"])
def test_earlier_supervisor_without_identity_file(tmp_path, monkeypatch, case):
    """An older LocalCode (no supervisor.json) is still found, but only when the
    listening process is this user's supervisor for that port."""
    from localcode.ui import ports
    _write_auth(tmp_path)
    old, seen = _recorder({"/status": (200, {}, json.dumps({"port": 8123, "version": "0.5.49"}).encode())})
    port = old.server_port
    argv = f"/usr/bin/python3 -m localcode.ui.supervisor --model m --port 8123 --control-port {port} --server s"
    info = {"not_a_supervisor": (os.getuid(), "/usr/bin/python3 -m http.server"),
            "other_user": (os.getuid() + 1, argv),
            "other_port": (os.getuid(), argv.replace(f"--control-port {port}", "--control-port 1")),
            "legacy_supervisor": (os.getuid(), argv)}[case]
    asked = []

    def owner(pid):
        asked.append(pid)
        return info
    monkeypatch.setattr(ports, "_process_owner_and_argv", owner)
    try:
        found = ports.find_running(range(port, port + 1))
        assert asked == [os.getpid()]        # the pid lsof reported for the fake listener
        if case == "legacy_supervisor":
            assert found == (port, {"port": 8123, "version": "0.5.49"})
            assert seen[-1][1].get("X-Localcode-Token") == "secret-token"
            with pytest.raises(RuntimeError, match="already running"):
                ports.choose_ports(control_ports=[port])
        else:
            assert found is None
            assert seen == [], "no request, so no token, goes to an unproven listener"
    finally:
        old.shutdown()
        old.server_close()


def test_whoami_answers_without_a_token_and_checks_host(tmp_path):
    s = _bare(tmp_path)
    s.control_token = "tok"
    s.identity_nonce = "n1"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), sv.make_handler(s))
    except PermissionError:
        pytest.skip("Sandbox disallows binding a loopback listener")
    s.control_port = server.server_port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        from localcode.ui.http import local_urlopen
        with local_urlopen(f"http://127.0.0.1:{s.control_port}/whoami", timeout=2) as r:
            assert json.load(r) == {"service": "localcode-supervisor", "pid": os.getpid(), "nonce": "n1"}
        req = urllib.request.Request(f"http://127.0.0.1:{s.control_port}/whoami", headers={"Origin": "http://evil"})
        with pytest.raises(urllib.error.HTTPError):
            local_urlopen(req, timeout=2)
        with pytest.raises(urllib.error.HTTPError):   # everything else still needs the token
            local_urlopen(f"http://127.0.0.1:{s.control_port}/progress", timeout=2)
    finally:
        server.shutdown()
        server.server_close()


def test_local_requests_never_follow_redirects(tmp_path):
    from localcode.ui.http import local_urlopen
    target, seen = _recorder({"/x": (200, {}, b"{}")})
    redirect, _ = _recorder({"/status": (302, {"Location": f"http://127.0.0.1:{target.server_port}/x"}, b"")})
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{redirect.server_port}/status",
                                     headers={"X-Localcode-Token": "secret"})
        with pytest.raises(urllib.error.HTTPError) as info:
            local_urlopen(req, timeout=2)
        assert info.value.code == 302
        assert seen == []
    finally:
        for server in (target, redirect):
            server.shutdown()
            server.server_close()


def test_health_phase_tells_loading_from_down(tmp_path):
    from localcode.ui.http import health_phase
    loading, _ = _recorder({"/health": (503, {}, b'{"error":{"message":"Loading model"}}')})
    ready, _ = _recorder({"/health": (200, {}, b'{"status":"ok"}')})
    try:
        assert health_phase(loading.server_port) == "loading"
        assert health_phase(ready.server_port) == "ok"
        assert health_phase(_free_port()) is None
    finally:
        for server in (loading, ready):
            server.shutdown()
            server.server_close()


# 5. the user-facing port refuses a port another service holds --------------

def test_gateway_refuses_a_port_held_on_the_wildcard_address(tmp_path):
    from localcode.ui.gateway import Listener, ModelGateway, PortChangeError
    assert Listener.allow_reuse_address is False
    holder = socket.socket()
    try:
        holder.bind(("0.0.0.0", 0))
        holder.listen()
    except PermissionError:
        pytest.skip("Sandbox disallows binding a listener")
    gateway = None
    try:
        gateway = ModelGateway(_free_port(), 0, 1)
        before = gateway.port
        with pytest.raises(PortChangeError, match="in use"):
            gateway.change(holder.getsockname()[1])
        assert gateway.port == before
    finally:
        if gateway is not None:
            gateway.close()
        holder.close()


# 6 + 7. start(): remembered model path, progress-aware wait ----------------

def _fake_spawn(monkeypatch, spawned):
    from localcode.ui import process_guard

    def spawn(cmd, stdout=None, lease_fd=None):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        spawned.append(p)
        return p
    monkeypatch.setattr(process_guard, "spawn_owned", spawn)


def test_loaded_model_keeps_its_path_after_the_models_folder_changes(tmp_path, monkeypatch):
    from localcode import config
    s = _bare(tmp_path)
    model = s.models_dir / "m.gguf"
    model.write_bytes(b"GGUF")
    spawned: list = []
    _fake_spawn(monkeypatch, spawned)
    s.healthy = lambda: True
    s._probe_props = lambda alias=None: None
    s._start_warmup = lambda alias: None
    try:
        assert s.start("m", prepared=["llama-server", "--ctx-size", "4096"]) is True
        monkeypatch.setattr(config, "save_config", lambda cfg: None)
        monkeypatch.setenv("LOCALCODE_MODEL_DIR", str(s.models_dir))
        assert s.set_models_dir(str(tmp_path / "elsewhere")).get("ok") is True
        assert s.models_dir == (tmp_path / "elsewhere").resolve()
        assert s._model_path("m") == model.absolute()       # restart, turbo, vision, warm-up
        assert s._model_path("other") == s.models_dir / "other.gguf"
    finally:
        for p in spawned:
            p.kill()
            p.wait()


def test_start_gives_up_on_a_stalled_load_and_stops_the_process(tmp_path, monkeypatch):
    s = _bare(tmp_path)
    (s.models_dir / "m.gguf").write_bytes(b"GGUF")
    spawned: list = []
    _fake_spawn(monkeypatch, spawned)
    monkeypatch.setattr(sv, "LOAD_STALL_S", 0.3)
    s.healthy = lambda: False
    try:
        t0 = time.monotonic()
        assert s.start("m", prepared=["llama-server", "--ctx-size", "4096"]) is False
        assert time.monotonic() - t0 < 5
        assert s.proc is None
        assert spawned[0].poll() is not None, "the half-loaded server must be stopped"
    finally:
        for p in spawned:
            if p.poll() is None:
                p.kill()
            p.wait()


def test_load_watch_waits_while_the_load_progresses(tmp_path, monkeypatch):
    from localcode.ui import http
    now = [0.0]
    log = open(tmp_path / "log", "ab", buffering=0)  # noqa: SIM115
    phase = ["none"]
    monkeypatch.setattr(http, "health_phase", lambda port, timeout=1.0: phase[0])
    watch = LoadWatch(1, log, 10 * 10**9, clock=lambda: now[0], stall_s=120)
    assert watch.cap_s == sv.LOAD_CAP_BASE_S + 10 * sv.LOAD_CAP_S_PER_GB
    # Log keeps growing: still loading long after the old fixed 240 s.
    for _ in range(30):
        now[0] += 10
        log.write(b"load_tensors: ...\n")
        assert watch.progressing()
    assert now[0] == 300
    # Log quiet, but the server says "loading model": still progress.
    phase[0] = "loading"
    for _ in range(20):
        now[0] += 10
        assert watch.progressing()
    # Nothing at all for the stall window: give up.
    phase[0] = None
    now[0] += 119
    assert watch.progressing()
    now[0] += 2
    assert not watch.progressing()
    log.close()


def test_load_watch_hard_cap(tmp_path, monkeypatch):
    from localcode.ui import http
    now = [0.0]
    monkeypatch.setattr(http, "health_phase", lambda port, timeout=1.0: "loading")
    log = open(tmp_path / "log", "ab", buffering=0)  # noqa: SIM115
    watch = LoadWatch(1, log, 0, clock=lambda: now[0])
    now[0] = sv.LOAD_CAP_BASE_S - 1
    assert watch.progressing()
    now[0] = sv.LOAD_CAP_BASE_S + 1
    assert not watch.progressing()
    log.close()


def test_launcher_waits_while_the_supervisor_reports_loading(tmp_path, monkeypatch):
    from localcode.ui import launch
    now = [0.0]
    ready_after = [400]
    monkeypatch.setattr(launch, "_ok", lambda url: now[0] >= ready_after[0])
    monkeypatch.setattr(launch, "_get_json", lambda url, timeout=1.0: {"state": "loading"})
    sup = type("P", (), {"poll": lambda self: None})()

    def sleep(_):
        now[0] += 10
    assert launch._wait_ready(sup, "r", "s", tmp_path, clock=lambda: now[0], sleep=sleep) is True
    # Supervisor reports an error: stop waiting at once.
    monkeypatch.setattr(launch, "_get_json", lambda url, timeout=1.0: {"state": "error", "detail": "no fit"})
    now[0] = 0
    assert launch._wait_ready(sup, "r", "s", tmp_path, clock=lambda: now[0], sleep=sleep) is False
    # Supervisor silent for the stall window: give up.
    monkeypatch.setattr(launch, "_get_json", lambda url, timeout=1.0: None)
    now[0] = 0
    assert launch._wait_ready(sup, "r", "s", tmp_path, clock=lambda: now[0], sleep=sleep) is False
    assert now[0] <= launch.WAIT_S + 20


# 8. dangling symlinks -----------------------------------------------------

def test_link_into_replaces_a_dangling_link_and_keeps_real_files(tmp_path):
    src = tmp_path / "store" / "m.gguf"
    src.parent.mkdir()
    src.write_bytes(b"GGUF")
    dst = tmp_path / "models" / "m.gguf"
    dst.parent.mkdir()
    os.symlink(tmp_path / "gone.gguf", dst)
    assert not dst.exists() and os.path.lexists(dst)
    _link_into(src, dst)
    assert dst.resolve() == src.resolve()
    _link_into(tmp_path / "other.gguf", dst)              # a working link stays
    assert dst.resolve() == src.resolve()
    real = tmp_path / "models" / "r.gguf"
    real.write_bytes(b"mine")
    _link_into(src, real)                                  # a real file is never replaced
    assert not real.is_symlink() and real.read_bytes() == b"mine"


def test_vision_projector_link_over_a_dangling_link(tmp_path, monkeypatch):
    from localcode.ui import server_cmd
    s = _bare(tmp_path)
    s.current = "m"
    (s.models_dir / "m.gguf").write_bytes(b"GGUF")
    proj = tmp_path / "store" / "mmproj-m.gguf"
    proj.parent.mkdir()
    proj.write_bytes(b"GGUF")
    os.symlink(tmp_path / "moved" / "mmproj-m.gguf", s.models_dir / proj.name)
    choice = type("C", (), {"supports_vision": True, "mmproj_path": proj})()
    monkeypatch.setattr(server_cmd, "catalog_choice", lambda path: choice)
    logged = []
    monkeypatch.setattr(sv, "log", logged.append)
    s.ensure_mmproj("m")
    assert (s.models_dir / proj.name).resolve() == proj.resolve()
    assert not any("failed" in m for m in logged), logged


# 9. voice busy check bypasses proxies -------------------------------------

def test_voice_busy_check_ignores_an_inherited_proxy(monkeypatch):
    from localcode.voice_live import CodingModel
    server, seen = _recorder({"/progress": (200, {}, b'{"phase": "generating"}')})
    try:
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{_free_port()}")
        monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{_free_port()}")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.setenv("LOCALCODE_CONTROL_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("LOCALCODE_CONTROL_TOKEN", "tok")
        assert CodingModel().busy() is True
        assert seen and seen[0][1].get("X-Localcode-Token") == "tok"
    finally:
        server.shutdown()
        server.server_close()


# 10. launcher context fallback reads the runtime setting --------------------

def test_context_fallback_uses_runtime_max_context_chars(tmp_path, monkeypatch):
    from localcode import config
    from localcode.config import AppConfig, RuntimeConfig, UIConfig
    from localcode.ui import launch, server_cmd
    monkeypatch.setattr(launch, "_get_json", lambda url, timeout=1.0: None)
    monkeypatch.setattr(server_cmd, "context_size", lambda path: (_ for _ in ()).throw(RuntimeError("no server")))
    monkeypatch.setattr(config, "load_config",
                        lambda: AppConfig(runtime=RuntimeConfig(max_context_chars=40000), ui=UIConfig()))
    assert launch._context_size(tmp_path, 1) == 10000


# 11. one definition of "thinking on" ----------------------------------------

@pytest.mark.parametrize("mode,on", [("on", True), ("true", True), ("1", True), ("YES", True),
                                     ("off", False), ("auto", False), ("", False), (None, False)])
def test_thinking_mode_on(mode, on):
    from localcode.thinking import should_use_thinking, thinking_mode_on
    assert thinking_mode_on(mode) is on
    if on:
        assert should_use_thinking("", mode) is True


@pytest.mark.parametrize("mode,off_flags", [("true", False), ("on", False), ("off", True)])
def test_server_command_honours_every_on_spelling(mode, off_flags, monkeypatch, tmp_path):
    import localcode.recommendations as recommendations
    from localcode.config import AppConfig, RuntimeConfig, UIConfig
    from localcode.runtime import LocalCodeRuntimeGateway
    from localcode.ui import server_cmd
    cfg = AppConfig(runtime=RuntimeConfig(internal_thinking_mode=mode), ui=UIConfig())
    monkeypatch.setattr(server_cmd, "load_config", lambda: cfg)
    monkeypatch.setattr(server_cmd, "validate_model_memory", lambda *_: None)
    monkeypatch.setattr(LocalCodeRuntimeGateway, "_system_ram_gb", lambda _: 24)
    monkeypatch.setattr(recommendations, "load_overrides", lambda _: {})
    monkeypatch.setenv("LOCALCODE_PROMPT_WARMUP", "0")
    monkeypatch.delenv("LOCALCODE_INTERNAL_THINKING_MODE", raising=False)
    monkeypatch.delenv("LOCALCODE_OVERRIDE_NCTX", raising=False)
    cmd = server_cmd.server_command(str(tmp_path / "Qwen3.6-35B-A3B-UD-IQ2_M.gguf"), 8123)
    sent_off = any(cmd[i:i + 2] == ["--reasoning", "off"] for i in range(len(cmd)))
    assert sent_off is off_flags


# Supervisor inherits the session's --trust-project choice ----------------------

@pytest.mark.parametrize("trust,value", [(True, "0"), (False, "1")])
def test_supervisor_inherits_project_trust(tmp_path, monkeypatch, trust, value):
    from types import SimpleNamespace
    from localcode.ui import launch
    monkeypatch.setenv("LOCALCODE_DISABLE_PROJECT_CONFIG", "stale")
    monkeypatch.setattr(launch, "ui_binary_path", lambda: tmp_path / "ui")
    monkeypatch.setattr(launch, "_llama_server", lambda: tmp_path / "server")
    monkeypatch.setattr(launch, "_models_dir", lambda: tmp_path)
    monkeypatch.setattr(launch, "_model_alias", lambda m, d: None)
    monkeypatch.setattr(launch, "find_running", lambda: None)
    monkeypatch.setattr(launch, "choose_ports", lambda: (1, 2))
    monkeypatch.setattr(launch, "run_dir", lambda: tmp_path / "run")
    monkeypatch.setattr(launch, "WAIT_S", -1)
    monkeypatch.setattr(launch, "_ok", lambda url: False)
    monkeypatch.setattr(launch.signal, "signal", lambda *a: None)
    seen = []

    def popen(*a, **k):
        seen.append((k.get("env") or os.environ).get("LOCALCODE_DISABLE_PROJECT_CONFIG"))
        return SimpleNamespace(poll=lambda: None, terminate=lambda: None, wait=lambda timeout=None: 0, kill=lambda: None)
    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    launch.main(None, trust_project=trust)
    assert seen and seen[0] == value
    from localcode.config import project_trusted
    assert project_trusted() is trust
