import threading
from types import SimpleNamespace

import pytest

from localcode import bootstrap, models_catalog
from localcode.config import RuntimeConfig
from localcode.placement import Layout
from localcode.ui import draft_upgrade as upgrade
from localcode.ui.supervisor import Supervisor


@pytest.fixture
def managed(tmp_path, monkeypatch):
    choice = models_catalog.by_key("inkling-2-mini")
    monkeypatch.setattr(models_catalog, "model_dir", lambda: tmp_path)
    monkeypatch.setattr(bootstrap, "_verified_cache_path", lambda: tmp_path / "cache.json")
    monkeypatch.setattr(upgrade, "layout_for_file", lambda _: Layout(choice.size_bytes, 0, exact=True))
    monkeypatch.setattr(upgrade.shutil, "disk_usage", lambda _: SimpleNamespace(free=5 << 30))
    monkeypatch.setattr(upgrade, "load_config", lambda: SimpleNamespace(runtime=RuntimeConfig()))
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(key, raising=False)
    choice.local_path.write_bytes(b"fixture")
    bootstrap._remember_verified(choice.local_path, choice.sha256, True)
    return choice


def test_only_managed_fitting_installs(managed, tmp_path, monkeypatch):
    path = managed.local_path
    assert upgrade.eligible(path, tmp_path, 128) is managed
    assert upgrade.eligible(path, tmp_path, 16) is None
    assert upgrade.eligible(path, tmp_path.parent, 128) is None
    assert upgrade.eligible(tmp_path / "custom.gguf", tmp_path, 128) is None
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert upgrade.eligible(path, tmp_path, 128) is None
    monkeypatch.delenv("HF_HUB_OFFLINE")
    managed.drafter.local_path.write_bytes(b"never replace")
    assert upgrade.eligible(path, tmp_path, 128) is None
    managed.drafter.local_path.unlink()
    path.write_bytes(b"replacement")
    assert upgrade.eligible(path, tmp_path, 128) is None


def test_upgrade_respects_disk_and_config(managed, tmp_path, monkeypatch):
    monkeypatch.setattr(upgrade, "load_config", lambda: SimpleNamespace(runtime=RuntimeConfig(llama_cpp_spec_type="none")))
    assert upgrade.eligible(managed.local_path, tmp_path, 128) is None
    monkeypatch.setattr(upgrade, "load_config", lambda: SimpleNamespace(runtime=RuntimeConfig()))
    monkeypatch.setattr(upgrade.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 << 30))
    assert upgrade.eligible(managed.local_path, tmp_path, 128) is None


def test_backfill_once_without_blocking_or_restarting(managed, tmp_path, monkeypatch):
    s = Supervisor.__new__(Supervisor)
    s.models_dir, s.ram_gb, s._current_path = tmp_path, 128, managed.local_path
    s._closing, s._draft_attempts = threading.Event(), set()
    started, release = threading.Event(), threading.Event()
    calls = []

    def fetch(drafter, dest, cancel_event):
        calls.append((drafter, dest, cancel_event))
        started.set()
        release.wait(3)
        return True, ""

    monkeypatch.setattr(upgrade, "install", fetch)
    s._upgrade_drafter(managed.local_path, ["--spec-type", "draft-mtp"])
    assert not calls
    s._upgrade_drafter(managed.local_path, [])
    assert started.wait(2) and s._draft_upgrade.is_alive()
    release.set()
    s._draft_upgrade.join(2)
    s._upgrade_drafter(managed.local_path, [])
    s._draft_upgrade.join(2)
    assert calls == [(managed.drafter, managed.drafter.local_path, s._closing)]


@pytest.mark.parametrize("case", ["ok", "corrupt", "cancel", "race"])
def test_stage_before_activation(managed, monkeypatch, case):
    from dataclasses import replace
    import hashlib
    from localcode import transfer

    d = replace(managed.drafter, size_bytes=4, sha256=hashlib.sha256(b"good").hexdigest())
    dest = d.local_path
    cancel = threading.Event()

    def fetch(url, path, **kwargs):
        assert d.revision in url and kwargs["expected_size"] == 4
        path.write_bytes(b"oops" if case == "corrupt" else b"good")
        assert not dest.exists()
        if case == "cancel":
            cancel.set()
        if case == "race":
            dest.write_bytes(b"user")

    monkeypatch.setattr(transfer, "download", fetch)
    if case in ("corrupt", "race"):
        with pytest.raises(ValueError if case == "corrupt" else FileExistsError):
            upgrade.install(d, dest, cancel)
    else:
        upgrade.install(d, dest, cancel)
    if case in ("ok", "race"):
        assert dest.read_bytes() == (b"good" if case == "ok" else b"user")
    else:
        assert not dest.exists()
    assert not list(dest.parent.glob("*.upgrade"))
