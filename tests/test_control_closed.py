"""localcode_control while no LocalCode window is open."""
import json
import shutil
import sys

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


def test_a_model_opens_localcode_only_with_a_yes(closed):
    call, _, opened = closed
    assert call(False, action="model", name="gemma")[0] and opened == []
    assert call(True, action="model", name="gemma")[0] is False and opened == ["gemma-Q4"]
    assert call(True, action="open", name="settings")[0]
