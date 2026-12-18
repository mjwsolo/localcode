import shutil
import sys
from types import SimpleNamespace

import pytest

from localcode import disk_space


def test_uses_the_larger_of_macos_and_plain_free_space(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=10 << 30, total=100 << 30))
    monkeypatch.setattr(disk_space, "_important_usage", lambda p: 30 << 30)
    assert disk_space.free_bytes(tmp_path) == 30 << 30
    assert disk_space.usage(tmp_path / "missing" / "dir") == (30 << 30, 100 << 30)


def test_falls_back_to_disk_usage_when_the_runtime_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=7 << 30, total=100 << 30))

    def boom(path):
        raise OSError("no objc")
    monkeypatch.setattr(disk_space, "_important_usage", boom)
    assert disk_space.free_bytes(tmp_path) == 7 << 30


@pytest.mark.real_disk_space
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
def test_reads_the_real_macos_figure(tmp_path):
    important = disk_space._important_usage(tmp_path)
    assert important is not None and important > 0
    assert disk_space.free_bytes(tmp_path) >= shutil.disk_usage(tmp_path).free
