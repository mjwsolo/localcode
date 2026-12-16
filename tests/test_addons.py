"""Optional plugins (Settings > Plugins): computer use installs only on request, exactly the
pinned, signed release, never replaces a Cua Driver the user installed, and joins the agent
with its tools narrowed and every action asking first."""
import hashlib
import io
import json
import tarfile
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from localcode import addons


def _tarball(version="0.73.7") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in (("x/CuaDriver.app/Contents/MacOS/cua-driver", b"#!/bin/sh\n"),
                           ("x/CuaDriver.app/Contents/Info.plist", version.encode())):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def env(tmp_path, monkeypatch):
    blob = _tarball()
    addon = replace(addons.COMPUTER_USE, size_bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    app = tmp_path / "Applications" / "CuaDriver.app"
    app.parent.mkdir()
    monkeypatch.setattr(addons, "APP_DIR", app)
    monkeypatch.setattr(addons, "ADDONS", {addon.key: addon})
    monkeypatch.setattr(addons, "addons_dir", lambda: tmp_path / "plugins")
    monkeypatch.setattr(addons.os, "access", lambda p, m: True)
    monkeypatch.setattr(addons, "app_version", lambda a: (a / "Contents/Info.plist").read_text()
                        if (a / "Contents/Info.plist").is_file() else "")
    monkeypatch.setattr(addons, "signed_by_cua", lambda a: True)
    monkeypatch.setattr(addons, "permissions", lambda: {"accessibility": False, "screen_recording": True})
    monkeypatch.setattr(addons, "screen_session", lambda: "self")
    calls = []
    monkeypatch.setattr(addons, "_driver", lambda args, timeout=30: calls.append(args))
    monkeypatch.setattr(addons.subprocess, "run", lambda cmd, **k: __import__("shutil").copytree(cmd[1], cmd[2]))
    downloads = []

    def download(url, dest, progress=None, cancel=None):
        downloads.append(url)
        Path(dest).write_bytes(blob)
    from localcode import transfer
    monkeypatch.setattr(transfer, "download", download)
    return addon, app, calls, downloads, blob


def test_install_needs_confirmation_and_downloads_nothing_without_it(env):
    addon, app, _, downloads, _ = env
    with pytest.raises(ValueError, match="Confirm"):
        addons.install(addon, confirmed=False)
    assert downloads == [] and not app.exists()
    assert "error" in addons.Manager().start({"key": addon.key}, "install")


def test_install_places_the_app_and_turns_phone_home_off(env):
    addon, app, calls, downloads, _ = env
    st = addons.install(addon, confirmed=True)
    assert downloads == [addon.url] and addon.url.startswith("https://github.com/trycua/cua/releases/download/")
    assert app.is_dir() and st["installed"] and st["ours"]
    assert ["telemetry", "disable"] in calls and ["config", "set", "update_check_enabled", "false"] in calls
    assert st["detail"] == "Needs Accessibility permission"


def test_checksum_mismatch_installs_nothing(env, monkeypatch):
    addon, app, *_ = env
    bad = replace(addon, sha256="0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        addons.install(bad, confirmed=True)
    assert not app.exists()


def test_unsigned_download_installs_nothing(env, monkeypatch):
    addon, app, *_ = env
    monkeypatch.setattr(addons, "signed_by_cua", lambda a: False)
    with pytest.raises(ValueError, match="signed"):
        addons.install(addon, confirmed=True)
    assert not app.exists()


def test_users_own_cua_driver_is_used_and_never_removed(env):
    addon, app, _, downloads, _ = env
    (app / "Contents/MacOS").mkdir(parents=True)
    (app / "Contents/MacOS/cua-driver").write_text("theirs")
    (app / "Contents/Info.plist").write_text("0.70.0")
    st = addons.install(addon, confirmed=True)
    assert downloads == [] and st["installed"] and not st["ours"]
    assert addons.mcp_server() is not None
    addons.remove(addon)
    assert (app / "Contents/MacOS/cua-driver").read_text() == "theirs"
    assert not addons.installed(addon) and addons.mcp_server() is None   # LocalCode stopped using it


def test_remove_deletes_only_what_localcode_installed(env):
    addon, app, *_ = env
    addons.install(addon, confirmed=True)
    addons.remove(addon)
    assert not app.exists() and not addons.installed(addon)


def test_manager_runs_one_change_at_a_time(env):
    addon, app, *_ = env
    m = addons.Manager()
    assert m.start({"key": addon.key, "confirm": True}, "install") == {"ok": True}
    for _ in range(200):
        if not m.operation:
            break
        threading.Event().wait(0.01)
    row = m.listing()["plugins"][0]
    assert row["installed"] and not row["busy"] and row["error"] == ""
    assert m.start({"key": "nope"}, "install") == {"error": "Unknown plugin."}


def test_agent_config_gets_narrowed_tools_and_asks_before_actions(env, tmp_path, monkeypatch):
    addon, app, *_ = env
    from localcode.ui import launch
    cfg_path = tmp_path / "cfg.json"
    launch.write_config(cfg_path, port=1, ctx=32768, alias=None)
    assert json.loads(cfg_path.read_text())["mcp"]["servers"]["computer"]["disabled"] is True
    from localcode import hf_community
    monkeypatch.setattr(hf_community, "config_dir", lambda: tmp_path)
    (tmp_path / "cli.json").write_text('{"experimental":{"enabled":true}}')
    addons.install(addon, confirmed=True)
    launch.write_config(cfg_path, port=1, ctx=32768, alias=None)
    cfg = json.loads(cfg_path.read_text())
    server = cfg["mcp"]["servers"]["computer"]
    assert server["command"][-2:] == ["-m", "localcode.computer_mcp"] and server["environment"]["DO_NOT_TRACK"] == "1"
    assert server["disabled"] is False      # v2 key: without it a server only connects from /mcps
    rules = cfg["permissions"]
    assert rules[-1]["action"] == "edit.protected"                 # still last, still wins
    by = {r["action"]: r["effect"] for r in rules if r["action"].startswith("computer_")}
    assert by["computer_*"] == "deny" and by["computer_get_window_state"] == "allow"
    assert by["computer_click"] == "ask" and by["computer_type_text"] == "ask"
    assert "computer_run_script" not in by and "computer_kill_app" not in by


@pytest.mark.parametrize("member", ["../escape.txt", "/abs/escape.txt"])
def test_extraction_refuses_paths_outside_its_folder_even_without_the_data_filter(tmp_path, monkeypatch, member):
    """Python before 3.10.12 has no extractall(filter=...); the fallback applies the same rules."""
    archive = tmp_path / "a.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo(member)
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    real = tarfile.TarFile.extractall

    def old_python(self, path=".", members=None, *, numeric_owner=False, **kw):
        if "filter" in kw:
            raise TypeError("extractall() got an unexpected keyword argument 'filter'")
        return real(self, path, members, numeric_owner=numeric_owner)
    monkeypatch.setattr(tarfile.TarFile, "extractall", old_python)
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(ValueError, match="outside"):
        addons._safe_extract(archive, dest)
    assert not (tmp_path / "escape.txt").exists()


def test_extraction_fallback_installs_a_normal_archive(env, monkeypatch):
    addon, app, *_ = env
    real = tarfile.TarFile.extractall

    def old_python(self, path=".", members=None, *, numeric_owner=False, **kw):
        if "filter" in kw:
            raise TypeError("no filter")
        return real(self, path, members, numeric_owner=numeric_owner)
    monkeypatch.setattr(tarfile.TarFile, "extractall", old_python)
    assert addons.install(addon, confirmed=True)["installed"] and app.is_dir()


def test_computer_use_is_off_unless_switched_on(env):
    addon, *_ = env
    assert addons.status(addon, check_permissions=False)["enabled"] is False   # not installed: off
    addons.install(addon, confirmed=True)
    assert addons.enabled(addon) and addons.mcp_server() is not None           # installing asks for it
    st = addons.set_enabled(addon, False)
    assert st["enabled"] is False and st["detail"] == "Off." and addons.mcp_server() is None
    assert addons.set_enabled(addon, True)["enabled"] and addons.mcp_server() is not None
    # An install from before the switch existed (no "enabled" in its marker) stays off.
    marker = addons._marker(addon)
    data = json.loads(marker.read_text())
    data.pop("enabled")
    marker.write_text(json.dumps(data))
    assert not addons.enabled(addon) and addons.mcp_server() is None


def test_switch_needs_an_install(env):
    addon, *_ = env
    with pytest.raises(ValueError, match="Install"):
        addons.set_enabled(addon, True)


def test_users_own_older_cua_driver_is_never_removed_on_reinstall(env):
    # The marker says it is theirs, and their version differs from the pinned one.
    addon, app, _, downloads, _ = env
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "MacOS" / "cua-driver").write_text("theirs")
    (app / "Contents" / "Info.plist").write_text("0.70.0")
    m = addons._marker(addon)
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"version": "0.70.0", "ours": False, "enabled": False}))
    st = addons.install(addon, confirmed=True)
    assert downloads == []
    assert (app / "Contents" / "MacOS" / "cua-driver").read_text() == "theirs"
    assert st["installed"] and not st["ours"]


def test_driver_env_drops_localcode_secrets(monkeypatch):
    monkeypatch.setenv("LOCALCODE_CONTROL_TOKEN", "ctl-secret")
    monkeypatch.setenv("LOCALCODE_SERVER_KEY", "srv-secret")
    monkeypatch.setenv("LOCALCODE_REMOTE_SECRET", "remote-secret")
    monkeypatch.setenv("LOCALCODE_CONTROL_URL", "http://127.0.0.1:1")
    env = addons.driver_env()
    assert "LOCALCODE_CONTROL_TOKEN" not in env and "LOCALCODE_SERVER_KEY" not in env
    assert "LOCALCODE_REMOTE_SECRET" not in env
    assert env["PATH"] and env["DO_NOT_TRACK"] == "1"


def test_experimental_switch_gates_driver_without_losing_install(env, tmp_path, monkeypatch):
    from localcode import hf_community
    monkeypatch.setattr(hf_community, "config_dir", lambda: tmp_path)
    addon, *_ = env
    addons.install(addon, confirmed=True)
    assert addons.enabled() and not addons.computer_active()
    for on in (True, False, True):
        (tmp_path / "cli.json").write_text(json.dumps({"experimental": {"enabled": on}}))
        assert addons.computer_active() is on
        assert addons.mcp_server(register=True)["disabled"] is not on
    addons.set_enabled(addon, False)
    assert not addons.computer_active()


def test_screen_session_kinds():
    assert addons.session_kind(0, 501) == "none"
    assert addons.session_kind(501, 501) == "self"
    assert addons.session_kind(502, 501) == "other"


def test_status_says_when_nobody_is_signed_in(env, monkeypatch):
    addon, app, *_ = env
    addons.install(addon, confirmed=True)
    addons.set_enabled(addon, True)
    monkeypatch.setattr(addons, "screen_session", lambda: "none")
    row = addons.status(addon)
    assert row["session"] == "none" and row["permissions"] is None
    assert row["detail"].startswith("Nobody is signed in at this Mac's screen.")
    monkeypatch.setattr(addons, "screen_session", lambda: "self")
    assert addons.status(addon)["detail"] == "Needs Accessibility permission"
