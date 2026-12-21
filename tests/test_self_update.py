import subprocess
from types import SimpleNamespace

from localcode import self_update


def test_refuses_an_install_that_is_not_a_uv_tool(monkeypatch):
    monkeypatch.setattr(self_update, "_uv_tool", lambda: False)
    assert "not installed with uv" in self_update.upgrade()["error"]


def test_upgrades_with_uv_and_says_to_restart(monkeypatch):
    ran = []
    monkeypatch.setattr(self_update, "_uv_tool", lambda: True)
    monkeypatch.setattr(self_update, "_uv", lambda: "/bin/uv")
    monkeypatch.setattr(self_update, "_version", lambda: "99.0.0")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: ran.append(cmd) or SimpleNamespace(returncode=0, stdout="", stderr=""))
    res = self_update.upgrade()
    assert ran == [["/bin/uv", "tool", "upgrade", "localcode"]]
    assert res["ok"] and "99.0.0" in res["message"] and "Restart LocalCode" in res["message"]


def test_a_failed_upgrade_reports_the_last_line(monkeypatch):
    monkeypatch.setattr(self_update, "_uv_tool", lambda: True)
    monkeypatch.setattr(self_update, "_uv", lambda: "/bin/uv")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: SimpleNamespace(returncode=2, stdout="", stderr="a\nno network"))
    assert self_update.upgrade()["error"] == "The update failed: no network"
