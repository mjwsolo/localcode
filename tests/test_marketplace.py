import json
from pathlib import Path

from localcode import marketplace


def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    return tmp_path


def test_catalog_entries_are_complete_and_small():
    rows = marketplace.entries()
    assert len(rows) >= 5 and len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["kind"] == "mcp" and r["command"] and r["runtime"] in ("node", "python")
        assert len(r["description"]) <= 80 and r["source"].startswith("https://")


def test_install_writes_the_server_switched_on_and_backs_up(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    monkeypatch.setattr(marketplace.shutil, "which", lambda b: "/usr/bin/" + b)
    cfg = tmp_path / ".config/localcode-agent/localcode.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(json.dumps({"mcp": {"mine": {"type": "local", "command": ["x"], "enabled": False}}}))
    res = marketplace.install("git", home=home)
    assert res["ok"] and res["backup"] and Path(res["backup"]).is_file()
    data = json.loads(cfg.read_text())
    assert data["mcp"]["git"] == {"type": "local", "command": ["uvx", "mcp-server-git"], "enabled": True}
    assert data["mcp"]["mine"]["enabled"] is False                  # untouched
    assert "already installed" in marketplace.install("git", home=home)["error"]
    assert [r for r in marketplace.listing(home) if r["id"] == "git"][0]["installed"]


def test_install_fills_required_values_and_reports_missing_runtime(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    monkeypatch.setattr(marketplace.shutil, "which", lambda b: "/usr/bin/" + b)
    assert "needs: folder" in marketplace.install("filesystem", home=home)["error"]
    assert marketplace.install("filesystem", {"folder": "/data"}, home=home)["ok"]
    cfg = json.loads((tmp_path / ".config/localcode-agent/localcode.json").read_text())
    assert cfg["mcp"]["filesystem"]["command"][-1] == "/data"
    monkeypatch.setattr(marketplace.shutil, "which", lambda b: None)
    assert "needs uvx" in marketplace.install("time", home=home)["error"]
