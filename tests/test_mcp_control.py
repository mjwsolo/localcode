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
    assert reply["isError"] is False and reply["content"][0]["text"] == "Model: none"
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
