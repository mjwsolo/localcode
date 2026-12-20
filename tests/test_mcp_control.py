"""`localcode mcp serve` as another app starts it: a separate process with none of LocalCode's own environment."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from localcode.ui import auth, headless, ports


@pytest.fixture
def open_localcode(monkeypatch, tmp_path):
    """A listener that checks requests the way the supervisor does."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            why = auth.request_allowed(self.headers, state["token"], self.server.server_port, want_json=True)
            seen.append((why, body))
            data = json.dumps({"error": why} if why else {"ok": True, "message": "Model: none"}).encode()
            self.send_response(403 if why else 200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state = {"token": "first"}

    def start(token):
        state["token"] = token
        auth.write_auth_file(tmp_path, token, "key")

    monkeypatch.delenv(auth.TOKEN_ENV, raising=False)
    monkeypatch.setattr("localcode.ui.run_dir", lambda: tmp_path)
    monkeypatch.setattr(ports, "find_running", lambda *a: (server.server_port, {}))
    start("first")
    yield start, seen
    server.shutdown()


def test_another_app_can_control_the_open_localcode(open_localcode):
    start, seen = open_localcode
    reply = headless._control({"action": "status"})
    assert reply["isError"] is False and reply["content"][0]["text"] == "No model is loaded.\nModel: none"
    start("second")   # LocalCode was closed and opened again while the MCP server kept running
    assert headless._control({"action": "status"})["isError"] is False
    assert [why for why, _ in seen] == [None, None]


def test_a_stale_secret_in_the_environment_is_not_used(open_localcode, monkeypatch):
    monkeypatch.setenv(auth.TOKEN_ENV, "from-an-older-session")
    assert headless._control({"action": "status"})["isError"] is False


def test_with_no_model_loaded_the_other_app_is_told_how_to_load_one(open_localcode, monkeypatch, tmp_path):
    assert "localcode_control" in headless._ask("hi")["content"][0]["text"]
    fake = tmp_path / "localcode"
    fake.mkdir()
    (fake / "__init__.py").write_text("")
    (fake / "__main__.py").write_text("import sys\n"
                                      "sys.exit(print('localcode run: LocalCode is open with no model loaded.', file=sys.stderr) or 1)\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    reply = headless._task("x", str(tmp_path))
    assert reply["isError"] is True and "localcode_control" in reply["content"][0]["text"]


def _statuses(monkeypatch, *statuses):
    queue = list(statuses)
    monkeypatch.setattr(ports, "find_running", lambda *a: (1, queue.pop(0) if len(queue) > 1 else queue[0]))


def _wait(before=None):
    reply = headless._wait_loaded("m-Q4", before, sleep=lambda s: None)
    return reply["isError"], reply["content"][0]["text"]


def test_loading_a_model_reports_how_it_went(monkeypatch):
    loading = {"state": "loading", "model": "m-Q4", "pct": 40}
    failed = {"state": "error", "model": "m-Q4", "detail": "Not enough memory."}
    ready = {"state": "ready", "model": "m-Q4", "current": "m-Q4"}
    _statuses(monkeypatch, loading, ready)
    assert _wait() == (False, "m-Q4 is loaded.")
    _statuses(monkeypatch, loading, failed)
    assert _wait() == (True, "m-Q4 did not load: Not enough memory.")
    _statuses(monkeypatch, failed, loading, ready)   # an old failure of the same model is not this load's
    assert _wait(before=failed) == (False, "m-Q4 is loaded.")
    ticks = iter(range(0, 1000, 10))
    _statuses(monkeypatch, loading)
    slow = headless._wait_loaded("m-Q4", None, sleep=lambda s: None, clock=lambda: next(ticks))
    assert slow["isError"] is False and slow["content"][0]["text"].startswith("Loading m-Q4 (40%).")


def test_status_and_questions_say_why_no_model_is_loaded(open_localcode, monkeypatch):
    port = ports.find_running()[0]
    monkeypatch.setattr(ports, "find_running", lambda *a: (port, {"state": "error", "model": "m-Q4", "detail": "Bad format."}))
    for reply in (headless._control({"action": "status"}), headless._ask("hi")):
        assert reply["content"][0]["text"].startswith("m-Q4 did not load: Bad format.")


def test_a_task_runs_in_the_open_window_and_only_by_itself_without_one(open_localcode, monkeypatch, tmp_path):
    from localcode.ui.control_queue import NO_WINDOW
    _, seen = open_localcode
    port = ports.find_running()[0]
    monkeypatch.setattr(ports, "find_running", lambda *a: (port, {"current": "m-Q4", "state": "ready"}))
    monkeypatch.setattr(headless.subprocess, "Popen", lambda *a, **k: pytest.fail("ran twice"))
    assert headless._task("count files", str(tmp_path))["content"][0]["text"] == "Model: none"   # the window's answer
    assert headless._task("count files", str(tmp_path))["content"][1]["text"] == "Model: m-Q4"
    assert seen[-1][1].pop("token")   # names the task, so it can be cancelled
    assert seen[-1][1] == {"action": "task", "name": str(tmp_path.resolve()), "value": "count files"}
    for message in (NO_WINDOW, "Unknown action. Use one of: status."):
        monkeypatch.setattr(json, "loads", lambda text, _m=message: {"ok": False, "message": _m})
        assert headless._task_in_window("x", tmp_path) is None
        monkeypatch.undo()
        monkeypatch.setattr(ports, "find_running", lambda *a: (port, {"current": "m-Q4", "state": "ready"}))
        monkeypatch.setattr("localcode.ui.run_dir", lambda: tmp_path)


def test_every_app_is_told_what_localcode_is_and_which_model_is_loaded(monkeypatch):
    def told(status):
        monkeypatch.setattr(ports, "find_running", lambda *a: None if status is None else (1, status))
        return headless.handle({"id": 1, "method": "initialize", "params": {}})["result"]["instructions"]
    text = told({"current": "Qwen3.6-35B-Q4", "state": "ready", "ctx": 131072, "vision": True})
    assert "When you connected: Qwen3.6-35B-Q4 is loaded, 128K context, reads images." in text and "not this conversation" in text
    assert "text only" in told({"current": "m", "state": "ready", "ctx": 8192})
    assert "No model is loaded." in told({"current": None, "state": "idle"})
    assert "m did not load: Too big." in told({"current": None, "state": "error", "model": "m", "detail": "Too big."})
    assert "LocalCode is closed" in told(None)
    assert len(text) < 900   # it is in the app's context in every session


def test_a_task_that_loads_its_own_model_names_it(monkeypatch, tmp_path):
    fake = tmp_path / "localcode"
    fake.mkdir()
    (fake / "__init__.py").write_text("")
    (fake / "__main__.py").write_text("import sys\nprint('localcode run: loading gemma-4-12b-Q4...', file=sys.stderr)\nprint('{\"type\":\"text\",\"part\":{\"text\":\"Done.\"}}')\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(ports, "find_running", lambda *a: None)
    reply = headless._task("x", str(tmp_path))
    answer, facts = (c["text"] for c in reply["content"])
    assert answer == "Done." and facts.startswith("Model: gemma-4-12b-Q4\nTask: ses_") and reply["isError"] is False
