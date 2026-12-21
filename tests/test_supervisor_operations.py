"""Model operations that fail, wait or repeat, and the processes LocalCode starts. No model, no GPU."""
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import localcode.ui.supervisor as sv
from localcode import bootstrap, hf_community, models_catalog
from localcode.ui import launch, ports, serve, warmup
from localcode.ui.supervisor import MODEL_GROUPS, Supervisor

SRC = Path(__file__).resolve().parent.parent / "src"


class Proc:
    pid = 1

    def poll(self):
        return None


@pytest.fixture
def sup(tmp_path, monkeypatch):
    """The model "old" is loaded and answers; "new" is on disk. ``loads`` decides and records each start."""
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path / "run"))
    for name in ("old", "new"):
        (tmp_path / f"{name}.gguf").write_bytes(b"GGUF")
    s = Supervisor.__new__(Supervisor)
    s.lock, s._process_lock, s._closing = threading.Lock(), threading.RLock(), threading.Event()
    s.cancel, s.download_cancel, s.active, s.download = threading.Event(), threading.Event(), {}, None
    s.models_dir, s.ram_gb, s.current, s.proc = tmp_path, 64, "old", Proc()
    s.state = {"state": "ready", "model": "old", "detail": "", "pct": None}
    s.phase, s.started, s.loads = "idle", [], lambda alias: True
    s.progress = lambda: {"phase": s.phase}
    s.healthy = lambda: True

    def stop():
        s.proc = None

    def start(alias, **_):
        s.started.append(alias)
        s.stop()
        s.proc = Proc()
        if s.loads(alias):
            s.current = alias
            return True
        s.load_failure = f"{alias} needs more memory."
        return False
    s.stop, s.start = stop, start
    return s


GROUP = SimpleNamespace(key="g", drafter=None)


def switch(s, alias="new", group=GROUP, **options):
    s.lock.acquire()
    s._select_worker(group, f"{alias}.gguf", alias, **options)
    assert not s.lock.locked()


def settle(s):
    assert s.lock.acquire(timeout=5)
    s.lock.release()


def serving(s, alias="old"):
    return s.state["state"] == "ready" and s.state["model"] == s.current == alias and s.proc is not None


# 1. a failure that did not stop the loaded model leaves it usable ----------------------

def test_a_switch_refused_before_the_old_model_stops_keeps_it_ready(sup):
    old = sup.proc

    def refuse(alias, **_):
        raise ValueError("This model needs more memory.")
    sup.start = refuse
    switch(sup)
    assert sup.proc is old and serving(sup)
    shown = sup.server_status()   # long enough for a window that polls: it failed, and why
    assert (shown["state"], shown["model"], shown["detail"]) == ("error", "new", "This model needs more memory.")
    sup._notice_until = 0
    assert sup.server_status()["state"] == "ready"
    sup.proc.poll = lambda: -11
    assert sup._server_failure()["exit_signal"] == "SIGSEGV"   # the watchdog still guards it


def test_failed_image_support_keeps_the_model_ready(sup):
    sup.ensure_mmproj = lambda alias: "no connection"
    assert sup.vision_install() == {"ok": True}
    settle(sup)
    assert serving(sup) and sup.started == []
    assert sup.server_status()["detail"] == "Could not add image support: no connection."


def test_a_cancelled_extra_download_keeps_the_model_ready(sup):
    sup._vision_missing = lambda *a, **k: True
    sup._fetch_vision = lambda *a: sup.cancel.set() or ""
    switch(sup, vision=True)
    assert serving(sup) and sup.server_status()["state"] == "ready"


def test_cancelling_the_image_support_download_stops_it_and_keeps_the_model_ready(sup, monkeypatch, tmp_path):
    from localcode.ui import server_cmd, supervisor as module
    choice = SimpleNamespace(supports_vision=True, mmproj_path=tmp_path / "missing-mmproj.gguf")
    monkeypatch.setattr(server_cmd, "catalog_choice", lambda path: choice)
    sup.cancel.set()   # left over from an earlier cancelled switch: must not cancel this one
    seen = []

    def download(choice, on_progress=None, cancel_event=None):
        seen.append(cancel_event.is_set())
        assert sup.cancel_download() == {"ok": True}
        return (False, "cancelled") if cancel_event.is_set() else (True, "")
    monkeypatch.setattr(module.bootstrap, "download_mmproj", download)
    assert sup.vision_install() == {"ok": True}
    settle(sup)
    assert seen == [False] and serving(sup) and sup.started == []
    assert sup.server_status()["state"] == "ready"


# 2. extras agreed to for the loaded model ----------------------------------------------

def _missing_drafter(monkeypatch, result=(True, "")):
    drafter, calls = SimpleNamespace(size_gb=0.5), []
    here = []
    monkeypatch.setattr(models_catalog, "drafter_for", lambda *a, **k: drafter)
    monkeypatch.setattr(sv, "installed_drafter_path", lambda d: here and here[0] or None)
    monkeypatch.setattr(sv, "choice_for_quant", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(Supervisor, "_drafter_fits", lambda self, *a: True)
    monkeypatch.setattr(Supervisor, "_quant_for", lambda self, g, f: None)
    monkeypatch.setattr(Supervisor, "_drop_retired_sidecars", lambda self: None)

    def download(*a, **k):
        calls.append(1)
        if result[0]:
            here.append("d.gguf")
        return result
    monkeypatch.setattr(bootstrap, "download_drafter", download)
    return calls


def test_the_loaded_model_gets_the_drafter_the_user_agreed_to(sup, monkeypatch):
    calls = _missing_drafter(monkeypatch)
    key = MODEL_GROUPS[0].key
    assert sup.select(key, "old.gguf")["already_loaded"] and calls == []
    assert "already_loaded" not in sup.select(key, "old.gguf", with_drafter=True)
    settle(sup)
    assert calls == [1] and sup.started == ["old"] and serving(sup)
    assert sup.select(key, "old.gguf", with_drafter=True)["already_loaded"]   # nothing is missing now


def test_a_drafter_that_fails_to_download_does_not_reload_the_loaded_model(sup, monkeypatch):
    _missing_drafter(monkeypatch, (False, "Network error: timed out"))
    assert sup.select(MODEL_GROUPS[0].key, "old.gguf", with_drafter=True)["ok"]
    settle(sup)
    assert sup.started == [] and serving(sup)
    assert "no connection" in sup.server_status()["detail"]


def test_a_new_model_says_what_its_download_left_out(sup, monkeypatch):
    _missing_drafter(monkeypatch, (False, "Network error: timed out"))
    assert sup.select(MODEL_GROUPS[0].key, "new.gguf", with_drafter=True)["ok"]
    settle(sup)
    assert serving(sup, "new")
    assert sup.server_status()["detail"].startswith("The drafter could not be downloaded:")


def test_extras_never_cut_off_a_reply_or_fetch_the_weights_again(sup, monkeypatch):
    calls = _missing_drafter(monkeypatch)
    sup.phase = "generating"
    assert sup.select(MODEL_GROUPS[0].key, "old.gguf", with_drafter=True)["force_required"]
    (sup.models_dir / "old.gguf").unlink()
    assert sup.select(MODEL_GROUPS[0].key, "old.gguf", with_drafter=True)["already_loaded"]
    assert calls == [] and sup.started == []


# 3. image support and a running reply ---------------------------------------------------

def test_image_support_waits_for_the_reply(sup, monkeypatch):
    from localcode.ui import server_cmd
    monkeypatch.setattr(server_cmd, "catalog_choice", lambda p: SimpleNamespace(supports_vision=True, mmproj_size_gb=1))
    monkeypatch.setattr(server_cmd, "mmproj_for", lambda p: "mmproj.gguf")
    sup.phase = "generating"
    assert "reply is in progress" in sup.vision_install()["error"] and not sup.lock.locked()
    sup.phase = "idle"

    def a_reply_starts_meanwhile(alias):
        sup.phase = "reading"
        return ""
    sup.ensure_mmproj = a_reply_starts_meanwhile
    assert sup.vision_install() == {"ok": True}
    settle(sup)
    assert sup.started == [] and serving(sup)
    # The file is here, but the running server cannot see yet.
    assert sup.vision_info()["vision"] is False and sup.vision_info()["vision_available"] is True


# 4. the agent ends with the command that started it -------------------------------------

def _gone(pid):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    return False


@pytest.mark.parametrize("entry", ["run", "mcp"])
def test_sigterm_stops_the_agent_too(tmp_path, entry):
    agent = tmp_path / "agent"
    agent.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/pid.tmp\nmv {tmp_path}/pid.tmp {tmp_path}/pid\nexec sleep 60\n")
    agent.chmod(0o755)
    stub = textwrap.dedent(f"""\
        import sys; sys.path.insert(0, {str(SRC)!r})
        from pathlib import Path
        import localcode, localcode.ui as ui, localcode.ui.launch as launch, localcode.ui.ports as ports
        from localcode.ui import headless
        ui.ui_binary_path = lambda: Path({str(agent)!r})
        launch._llama_server = lambda: Path("/bin/ls")
        ports.find_running = lambda: (1, {{"version": localcode.__version__, "current": "m", "port": 1, "ctx": 8192}})
        launch._window_lease = lambda c, a, timeout=3: (200, {{}})
        launch._other_windows = lambda c: 1
        """)
    run = tmp_path / "run.py"
    run.write_text(stub + f"headless.run_task('x', Path({str(tmp_path)!r}))\n")
    mcp = tmp_path / "mcp.py"
    mcp.write_text(stub + textwrap.dedent(f"""\
        import io, subprocess
        real = subprocess.Popen
        headless.subprocess.Popen = lambda argv, **k: real([sys.executable, {str(run)!r}], **k)
        headless.mcp_serve(io.StringIO('{{"id":1,"method":"tools/call","params":{{"name":"localcode_task",'
                                       '"arguments":{{"task":"x","folder":"/tmp"}}}}}}\\n'))
        """))
    env = {**os.environ, "LOCALCODE_AGENT_RUN_DIR": str(tmp_path / "state")}
    proc = subprocess.Popen([sys.executable, str(run if entry == "run" else mcp)], env=env)
    try:
        end = time.monotonic() + 30
        while not (tmp_path / "pid").exists() and time.monotonic() < end:
            time.sleep(0.05)
        pid = int((tmp_path / "pid").read_text())
        proc.terminate()
        assert proc.wait(timeout=20) == 128 + signal.SIGTERM
    finally:
        proc.kill()
    assert _gone(pid), "the agent kept working after its command was stopped"
    assert not list((tmp_path / "state").glob("run-*.json"))


def test_cancelling_the_call_stops_the_agent_and_the_server_goes_on(tmp_path):
    """Seen 2026-12-19: a cancelled task kept its model and agent running until someone ended them by hand."""
    agent = tmp_path / "agent.py"
    agent.write_text(f"import os, time, pathlib\npathlib.Path({str(tmp_path / 'pid')!r}).write_text(str(os.getpid()))\ntime.sleep(60)\n")
    server = tmp_path / "server.py"
    server.write_text(textwrap.dedent(f"""\
        import subprocess, sys; sys.path.insert(0, {str(SRC)!r})
        import localcode.ui.ports as ports
        from localcode.ui import headless
        ports.find_running = lambda: None
        real = subprocess.Popen
        headless.subprocess.Popen = lambda argv, **k: real([sys.executable, {str(agent)!r}], **k)
        headless.mcp_serve()
        """))
    proc = subprocess.Popen([sys.executable, str(server)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def send(**message):
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
    try:
        send(id=7, method="tools/call", params={"name": "localcode_task", "arguments": {"task": "x", "folder": "/tmp"}})
        end = time.monotonic() + 30
        while not ((tmp_path / "pid").exists() and (tmp_path / "pid").read_text()) and time.monotonic() < end:
            time.sleep(0.05)
        pid = int((tmp_path / "pid").read_text())
        send(method="notifications/cancelled", params={"requestId": 6})   # another call: not this one
        time.sleep(0.3)
        os.kill(pid, 0)
        send(method="notifications/cancelled", params={"requestId": 7})
        assert _gone(pid), "the agent kept working after the call was cancelled"
        send(id=8, method="ping")
        assert json.loads(proc.stdout.readline())["id"] == 8   # and no answer to the cancelled call
    finally:
        proc.kill()


# 5. sidecars beside a quant in a folder of the repo -------------------------------------

def test_a_quant_in_a_repo_folder_gets_the_sidecars_beside_it(sup, monkeypatch):
    name = "model-UD-Q4_K_M-00001-of-00002.gguf"
    g = SimpleNamespace(key="hf:o/r", hf_repo="o/r", community=True, architecture="gemma4", revision="r", drafter=None,
                        mmproj_filename="x.gguf", sidecars=(("UD-Q4_K_M/mtp-model-Q4_K_M.gguf", 10**9, "ab"),))
    quant = SimpleNamespace(filename=name, size_gb=1.0, sha256="", shards=((f"UD-Q4_K_M/{name}", 4),))
    sup._quant_for = lambda group, filename: quant
    sup._model_ready = lambda *a, **k: True
    sup._drafter_fits = lambda *a: True
    monkeypatch.setattr(sv, "installed_drafter_path", lambda d: None)
    asked = []
    monkeypatch.setattr(sv, "choice_for_quant", lambda g, f, size, shards=(), sha=None: asked.append(shards) or SimpleNamespace())
    fetched = []
    monkeypatch.setattr(bootstrap, "download_drafter", lambda *a, **k: fetched.append(1) or (True, ""))
    switch(sup, "model-UD-Q4_K_M-00001-of-00002", g, with_drafter=True)
    assert fetched == [1] and asked == [quant.shards]
    asked.clear()
    assert sup._fetch_vision(g, name, lambda m: None) == "" and asked == [quant.shards]


# 6, 9. warm-up --------------------------------------------------------------------------

def _warm(sup, monkeypatch, slots, restore=None):
    posted = []
    sup.port, sup._launch_sig, sup._warm_replay = 1, "sig", None
    sup.sleep_state = lambda: "awake"
    monkeypatch.setattr(warmup, "CAPTURE_WINDOW_S", 0)
    monkeypatch.setattr(warmup, "load", lambda *a: [1] * 600)
    monkeypatch.setattr(warmup, "state_matches", lambda *a: True)
    monkeypatch.setattr(warmup, "slots", lambda port: slots)
    monkeypatch.setattr(warmup, "drop_state", lambda alias: None)
    monkeypatch.setattr(warmup, "save_state", lambda *a: 0)
    if restore:
        monkeypatch.setattr(warmup, "restore_state", restore)

    class Replay:
        cancelled = False

        def __init__(self, port):
            pass

        def run(self, tokens):
            posted.append(len(tokens))
            return {"prompt_ms": 1}
    monkeypatch.setattr(warmup, "Replay", Replay)
    sup._warmup_worker("old", threading.Event())
    return posted


@pytest.mark.parametrize("slot", [{"id": 0, "is_processing": True, "n_prompt_tokens": 9000},
                                  {"id": 0, "is_processing": False, "n_prompt_tokens": 9000}])
def test_no_replay_over_a_turn_that_came_first(sup, monkeypatch, slot):
    assert _warm(sup, monkeypatch, [slot]) == []


def test_a_failed_restore_still_replays(sup, monkeypatch):
    slot = {"id": 0, "is_processing": False, "n_prompt_tokens": 0}

    def restore(*a):
        slot["n_prompt_tokens"] = 5
        raise OSError("restored a different prompt")
    assert _warm(sup, monkeypatch, [slot], restore) == [600]


def test_waiting_to_capture_does_not_wake_a_sleeping_model(sup, monkeypatch):
    asked = []
    sup.port, sup._warm_replay = 1, None
    sup.sleep_state = lambda: "asleep"
    monkeypatch.setattr(warmup, "load", lambda *a: None)
    monkeypatch.setattr(warmup, "slots", lambda port: asked.append(1))
    monkeypatch.setattr(warmup, "CAPTURE_WINDOW_S", 0.2)
    sup._warmup_worker("old", threading.Event())
    assert asked == []


# 7. recommendations offline --------------------------------------------------------------

def test_a_failed_recommended_list_is_not_fetched_again_on_every_poll(sup, monkeypatch):
    lookups = []
    monkeypatch.setattr(hf_community, "recommended", lambda ram: lookups.append(1) or {"results": [], "error": "offline"})

    def poll():
        reply = sup.hf_recommended()
        end = time.monotonic() + 5
        while sup._rec_running and time.monotonic() < end:
            time.sleep(0.01)
        return reply
    poll()
    replies = [poll() for _ in range(4)]
    assert lookups == [1] and all(r["pending"] is False and r["error"] == "offline" for r in replies)
    sup.RECOMMEND_RETRY_S = 0
    poll()
    assert lookups == [1, 1]


# 8. the previous model comes back, once ---------------------------------------------------

def test_a_failed_switch_loads_the_previous_model_again(sup):
    sup.loads = lambda alias: alias == "old"
    switch(sup)
    assert sup.started == ["new", "old"] and serving(sup)
    assert sup.server_status()["detail"] == "new needs more memory. The previous model is loaded again."


def test_the_previous_model_is_tried_only_once(sup):
    sup.loads = lambda alias: False
    switch(sup)
    assert sup.started == ["new", "old"] and sup.proc is None
    assert sup.state["state"] == "error" and sup.state["detail"] == "new needs more memory."


def test_cancelling_a_load_brings_the_previous_model_back(sup):
    def loads(alias):
        if alias == "new":
            sup.cancel.set()
        return alias == "old"
    sup.loads = loads
    switch(sup)
    assert sup.started == ["new", "old"] and sup.state["state"] == "ready" and not sup.cancel.is_set()
    assert sup.state["notice"]["detail"].endswith("The previous model is loaded again.")


@pytest.mark.parametrize("asked", ["closing", "stopped before"])
def test_no_previous_model_after_a_stop(sup, asked):
    if asked == "stopped before":
        sup.stop()

    def loads(alias):
        if asked == "closing":
            sup._closing.set()
        return False
    sup.loads = loads
    switch(sup)
    assert sup.started == ["new"] and sup.proc is None and sup.state["state"] == "error"


# 10. --model ------------------------------------------------------------------------------

@pytest.mark.parametrize("raises", [False, True])
def test_a_model_named_at_launch_says_why_it_did_not_load(sup, monkeypatch, capsys, tmp_path, raises):
    def start(alias):
        if raises:
            raise ValueError("new needs more memory.")
        sup.load_failure = "new needs more memory."
        return False
    sup.start = start
    sv.load_named(sup, "new")
    monkeypatch.setattr(launch, "_ok", lambda url: False)
    monkeypatch.setattr(launch, "_get_json", lambda url: sup.server_status())
    assert launch._wait_ready(Proc(), "r", "s", tmp_path) is False
    assert "new needs more memory." in capsys.readouterr().err


# 11. a port LocalCode itself just left ------------------------------------------------------

def test_a_port_held_only_by_closed_connections_can_be_used_again():
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # Linux reuses a port only if both binders set it; macOS needs only the second
    server.bind(("127.0.0.1", 0))
    server.listen()
    port = server.getsockname()[1]
    server.settimeout(5)
    assert not ports.available(port)
    server.accept()[0].close()   # available() asked whether someone answers
    client = socket.create_connection(("127.0.0.1", port))
    conn, _ = server.accept()
    conn.close()          # closed here first: TIME_WAIT stays on this port
    assert client.recv(1) == b""
    client.close()
    server.close()
    with socket.socket() as plain, pytest.raises(OSError):
        plain.bind(("127.0.0.1", port))
    assert ports.available(port)
    from localcode.ui.gateway import Listener
    Listener(port, 1, threading.BoundedSemaphore(1)).server_close()


def test_a_port_another_service_holds_on_every_address_is_not_available():
    with socket.socket() as other:
        other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        other.bind(("0.0.0.0", 0))
        other.listen()
        assert not ports.lingering(other.getsockname()[1])


# 12, 13, 15. serve ---------------------------------------------------------------------------

def _server(tmp_path):
    return serve.Server(tmp_path, serve.Log(tmp_path / "serve.log", echo=False), ui_bin=tmp_path, llama_server=tmp_path,
                        models_dir=tmp_path)


def test_serve_loads_a_model_again_once_one_worked(tmp_path, monkeypatch):
    server = _server(tmp_path)
    server.skip_model, server.session = True, serve.Session(1, tmp_path / "c", owned=True)
    status = {"current": "m", "state": "loading"}
    monkeypatch.setattr(launch, "_get_json", lambda url, timeout=1: status)
    server.session_alive()
    assert server.skip_model is True
    status["state"] = "ready"
    server.session_alive()
    assert server.skip_model is False


def test_stopping_serve_while_a_model_loads_does_not_wait_for_it(tmp_path, monkeypatch):
    server, ended = _server(tmp_path), []
    monkeypatch.setattr(ports, "find_running", lambda: None)
    monkeypatch.setattr(serve, "choose_model", lambda d, log=None: "big")
    monkeypatch.setattr(launch, "start_supervisor", lambda *a, **k: (Proc(), 1, 2, open(os.devnull, "wb")))
    monkeypatch.setattr(launch, "_shutdown_supervisor", ended.append)
    monkeypatch.setattr(launch, "_ok", lambda url: False)
    polls = []

    def loading(url, timeout=1):
        polls.append(1)
        if len(polls) > 3:
            pytest.fail("still waiting for the load")
        server.stopping.set()
        return {"state": "loading"}
    monkeypatch.setattr(launch, "_get_json", loading)
    assert server.connect() is False
    assert len(ended) == 1 and server.skip_model is False


def test_serve_names_the_folder_it_really_uses(tmp_path, monkeypatch):
    monkeypatch.setattr(serve.Path, "home", lambda: tmp_path)
    assert serve.default_workspace() == serve.workspace_path() == tmp_path / "LocalCode"
    assert "~/LocalCode" in serve.HELP and "your home folder" not in serve.HELP


# 14. an updated file of the loaded model ------------------------------------------------------

def test_an_updated_model_can_be_loaded_again(sup, monkeypatch):
    g = SimpleNamespace(key="hf:o/r", hf_repo="o/r", community=True, drafter=None, mmproj_filename=None, sidecars=())
    sup._group = lambda key: g
    sup._quant_for = lambda group, filename: None
    sup._updates = {(g.key, "old.gguf"): ({"bytes": 4}, ["old.gguf"])}
    monkeypatch.setattr(hf_community, "download_update", lambda *a: None)
    assert sup.update_model(g.key, "old.gguf")["ok"]
    end = time.monotonic() + 5
    while sup.downloading() and time.monotonic() < end:
        time.sleep(0.01)
    assert "already_loaded" not in sup.select(g.key, "old.gguf")
    settle(sup)
    assert sup.started == ["old"] and serving(sup)
    assert sup.download["state"] == "done"


# the process guard -----------------------------------------------------------------------------

def test_the_guards_signal_handler_takes_no_lock():
    """Event.set() in the handler deadlocks when the signal lands inside Event.wait() on the same thread."""
    from localcode.ui import process_guard
    assert "threading.Event" not in Path(process_guard.__file__).read_text().replace("Event.set()", "").replace("Event.wait()", "")


@pytest.mark.parametrize("service_up", [True, False])
def test_the_app_opens_without_the_named_model_when_it_does_not_load(tmp_path, monkeypatch, service_up):
    class Service(Proc):
        def poll(self):
            return None if service_up else 1

    opened, asked = [], []
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(launch, "ui_binary_path", lambda: tmp_path / "ui")
    monkeypatch.setattr(launch, "_llama_server", lambda: tmp_path / "server")
    monkeypatch.setattr(launch, "_models_dir", lambda: tmp_path)
    monkeypatch.setattr(launch, "_model_alias", lambda model, models_dir: model)
    monkeypatch.setattr(launch, "find_running", lambda: None)
    monkeypatch.setattr(launch, "start_supervisor", lambda *a, **k: (Service(), 1, 2, open(os.devnull, "wb")))
    monkeypatch.setattr(launch, "owned_config", lambda sup, alias, *a: asked.append(alias) or alias is None)
    monkeypatch.setattr(launch, "runtime_env", lambda *a, **k: {})
    monkeypatch.setattr(launch, "_release_supervisor", lambda *a: True)
    monkeypatch.setattr(launch.signal, "signal", lambda *a: None)
    monkeypatch.setattr(launch.subprocess, "Popen",
                        lambda argv, **k: opened.append(argv) or SimpleNamespace(poll=lambda: 0))
    assert launch.main("big", str(tmp_path)) == (0 if service_up else 1)
    assert opened == ([[str(tmp_path / "ui")]] if service_up else [])
    assert asked == (["big", None] if service_up else ["big"])
