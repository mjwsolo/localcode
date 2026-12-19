"""localcode_control while no LocalCode window is open."""
import io
import json
import os
import shutil
import sys
import threading

import pytest

from localcode.ui import headless, plugin_path, ui_binary_path

pytestmark = pytest.mark.skipif(sys.platform != "darwin" or ui_binary_path() is None, reason="needs the bundled macOS runtime")


@pytest.fixture
def closed(tmp_path, monkeypatch):
    config = tmp_path / "config"
    config.mkdir()
    (config / "localcode.json").write_text(json.dumps({"mcp": {"mail": {"type": "local", "command": ["mail"], "enabled": False}}}))
    plugin = tmp_path / "plugin"
    shutil.copytree(plugin_path(), plugin)
    source = (plugin / "control-closed.ts").read_text()
    assert "/usr/bin/osascript" in source
    opened = []
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(config))
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr("localcode.ui.plugin_path", lambda: plugin)
    monkeypatch.setattr("localcode.ui.ports.find_running", lambda: None)
    monkeypatch.setattr("localcode.installed_models.installed",
                        lambda files: [{"alias": "gemma-Q4", "title": "Gemma", "group": "g", "filename": "gemma-Q4.gguf"}])
    monkeypatch.setattr(headless, "LOAD_WAIT_S", 0)
    monkeypatch.setattr(headless, "_open_window", lambda alias, work: opened.append(alias))

    def call(yes, **arguments):
        # A program that says yes or no stands in for the dialog.
        (plugin / "control-closed.ts").write_text(source.replace("/usr/bin/osascript", "/usr/bin/true" if yes else "/usr/bin/false"))
        result = headless.handle({"id": 1, "method": "tools/call", "params": {"name": "localcode_control", "arguments": arguments}})["result"]
        return result["isError"], result["content"][0]["text"]
    return call, lambda: json.loads((config / "localcode.json").read_text())["mcp"]["mail"]["enabled"], opened


def test_a_change_is_saved_only_with_a_yes(closed):
    call, enabled, _ = closed
    assert "mail (off)" in call(True, action="status")[1]
    assert call(False, action="mcp_on", name="mail")[0] and enabled() is False
    assert call(True, action="mcp_on", name="mail") == (False, "mail is on.") and enabled() is True


def test_a_model_opens_localcode_without_a_question(closed):
    call, _, opened = closed
    assert call(False, action="model", name="gemma")[0] is False and opened == ["gemma-Q4"]   # a no would have stopped it
    assert call(True, action="open", name="settings")[0]


def _session(answer, *, capabilities, call):
    """One MCP session over pipes, as a client runs it: a tool call, then the person's answer to the question."""
    read_end, write_end = os.pipe()
    sent, asked = [], threading.Event()

    class Out(io.StringIO):
        def write(self, text):
            message = json.loads(text)
            sent.append(message)
            if message.get("method") == "elicitation/create":
                client.write(json.dumps({"id": 3, "method": "ping"}) + "\n" + json.dumps({"id": message["id"], **answer}) + "\n")
                client.flush()
            if message.get("id") == 3:
                asked.set()
                client.close()

    with os.fdopen(read_end) as stdin, os.fdopen(write_end, "w") as client:
        for message in ({"id": 1, "method": "initialize", "params": {"capabilities": capabilities}},
                        {"id": 2, "method": "tools/call", "params": {"name": "localcode_control", "arguments": call}}):
            client.write(json.dumps(message) + "\n")
        client.flush()
        headless.mcp_serve(stdin, Out())
    assert asked.is_set()   # what arrived while the person was asked is answered too
    result = next(m for m in sent if m.get("id") == 2)["result"]
    return [m["params"]["message"] for m in sent if m.get("method")], result["isError"], result["content"][0]["text"]


def test_the_question_is_asked_in_the_app_that_can_show_it(closed):
    _, enabled, _ = closed
    call = {"action": "mcp_on", "name": "mail"}
    for no in ({"result": {"action": "decline"}}, {"result": {"action": "cancel"}}, {"error": {"code": -1}}):
        asked, failed, text = _session(no, capabilities={"elicitation": {}}, call=call)
        assert asked == ["Let LocalCode do this? Turn on MCP mail"] and failed and "said no" in text and enabled() is False
    yes = {"result": {"action": "accept", "content": {}}}
    assert _session(yes, capabilities={"elicitation": {"form": {}}}, call=call)[1:] == (False, "mail is on.") and enabled() is True


def test_the_caller_cannot_answer_the_question_itself(closed):
    _, enabled, _ = closed
    call = {"action": "mcp_on", "name": "mail", "confirmed": "Turn on MCP mail", "confirm": "client"}
    no = {"result": {"action": "decline"}}
    assert _session(no, capabilities={"elicitation": {}}, call=call)[1] and enabled() is False
