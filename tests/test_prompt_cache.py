"""Prompt cache tiers: sized from this Mac's free memory and disk, never from literals."""
from __future__ import annotations

import os
import stat

import pytest

from localcode import prompt_cache as pc


@pytest.fixture(autouse=True)
def _real_root(monkeypatch):
    # conftest points the cache at a throwaway folder; these tests check the real location rules
    monkeypatch.setattr(pc, "cache_root", getattr(pc, "real_cache_root", pc.cache_root))
    monkeypatch.setattr(pc, "server_has_disk_tier", lambda server_bin: True)


def test_a_server_without_the_disk_tier_gets_none(tmp_path, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(pc, "free_ram_bytes", lambda: 8 * GiB)
    monkeypatch.setattr(pc, "disk_space", lambda p: (500 * GiB, 1000 * GiB))
    old = tmp_path / "llama-server"
    old.write_text("#!/bin/sh\necho '--cache-ram N'\n")
    old.chmod(0o755)
    cmd = pc.apply([str(old)], footprint_bytes=GiB, ram_total_bytes=16 * GiB, reserve_bytes=3 * GiB,
                   min_state_bytes=MiB, signature="sig")
    assert "--cache-disk" not in cmd and "--cache-ram" in cmd
    new = tmp_path / "llama-server-new"
    new.write_text("#!/bin/sh\necho '--cache-disk-max-size N --cache-disk-keep-free-mib N'\n")
    new.chmod(0o755)
    assert pc.server_has_disk_tier(str(new)) and not pc.server_has_disk_tier(str(old))
    # the pre-upstream disk tier (--cache-disk-mib) would reject --cache-disk-max-size
    pre = tmp_path / "llama-server-pre"
    pre.write_text("#!/bin/sh\necho '--cache-disk-mib N --cache-disk-keep-free-mib N'\n")
    pre.chmod(0o755)
    assert not pc.server_has_disk_tier(str(pre))

GiB = 1024 ** 3
MiB = 1024 ** 2


def test_ram_tier_is_half_of_what_the_launch_leaves_spare():
    # 128 GB Mac, 60 GB free after a 20 GB launch and a 19 GB reserve: half of 21 GB
    assert pc.ram_tier_mib(60 * GiB, 20 * GiB, 19 * GiB, 200 * MiB) == (21 * GiB // 2) // MiB


def test_ram_tier_is_zero_when_the_mac_has_no_room():
    # 16 GB Mac with a 27B model: the launch alone takes what is free
    assert pc.ram_tier_mib(9 * GiB, 9 * GiB, 3 * GiB, 200 * MiB) == 0
    # room for less than one short prompt's state is no RAM tier either
    assert pc.ram_tier_mib(4 * GiB, 1 * GiB, 3 * GiB - 100 * MiB, 200 * MiB) == 0


def test_ram_tier_follows_the_measured_state_size():
    spare = 1 * GiB
    assert pc.ram_tier_mib(spare + 2 * GiB, 1 * GiB, 1 * GiB, 400 * MiB) == 512
    assert pc.ram_tier_mib(spare + 2 * GiB, 1 * GiB, 1 * GiB, 600 * MiB) == 0


def test_disk_tier_keeps_a_floor_and_takes_a_share_above_it():
    # 256 GB disk, 40 GB free: 20 GB always free, half of the other 20 GB
    limit, keep = pc.disk_tier_mib(40 * GiB, 256 * GiB)
    assert (limit, keep) == (10 * 1024, 20 * 1024)
    # a small disk keeps a tenth free, less than the fixed amount
    assert pc.disk_tier_mib(40 * GiB, 120 * GiB)[1] == 12 * 1024
    # 1 TB disk, 200 GB free: capped at a twentieth of it
    assert pc.disk_tier_mib(200 * GiB, 1000 * GiB)[0] == 50 * 1024
    # a roomy disk: a quarter of what is free above a tenth of it
    assert pc.disk_tier_mib(900 * GiB, 1000 * GiB)[0] == 200 * 1024


def test_a_large_disk_that_is_nearly_full_still_holds_a_long_chat():
    # 1.8 TB disk with 31 GB free: a tenth of it as the floor turned the tier off
    limit, keep = pc.disk_tier_mib(31 * GiB, 1858 * GiB)
    assert keep == 20 * 1024
    assert limit * MiB > 240_000 * 9.9 * 1024 + 16 * 82 * MiB   # a 240K-token chat and every checkpoint


def test_disk_tier_shrinks_as_the_disk_fills_and_counts_its_own_files():
    assert pc.disk_tier_mib(19 * GiB, 1000 * GiB)[0] == 0      # below the floor: nothing is written
    # its own files are reusable room: the tier does not starve itself as it fills
    assert pc.disk_tier_mib(22 * GiB, 1000 * GiB, own_bytes=8 * GiB)[0] == 5 * 1024


@pytest.mark.parametrize("free, capacity", [(300, 460), (150, 228), (60, 119), (900, 1000), (31, 1858)])
def test_no_disk_gets_a_smaller_tier_than_before(free, capacity):
    before = max(0, free * GiB - capacity * GiB // 10) // 4 // MiB
    assert pc.disk_tier_mib(free * GiB, capacity * GiB)[0] >= before


def test_old_launches_files_do_not_keep_the_tier_off(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(pc, "free_ram_bytes", lambda: 8 * GiB)
    monkeypatch.setattr(pc, "server_has_disk_tier", lambda _: True)
    old = [pc.launch_dir(s) for s in ("x", "y", "z")]
    for i, d in enumerate(old):
        d.mkdir(parents=True)
        os.utime(d, (1000 + i, 1000 + i))
    # each old folder holds 10 GB of a disk with 20.2 GB free
    monkeypatch.setattr(pc, "disk_space",
                        lambda p: (int(20.2 * GiB) + 10 * GiB * sum(not d.exists() for d in old), 1000 * GiB))
    cmd = pc.apply(["server"], footprint_bytes=GiB, ram_total_bytes=16 * GiB, reserve_bytes=3 * GiB,
                   min_state_bytes=MiB, signature="new")
    assert "--cache-disk" in cmd
    assert [d.exists() for d in old] == [False, False, True]


def test_free_space_is_what_the_server_sees_before_a_write(tmp_path):
    import shutil
    free, capacity = pc.disk_space(tmp_path / "not" / "there")
    seen = shutil.disk_usage(tmp_path)
    assert capacity == seen.total and abs(free - seen.free) < GiB


def test_resume_status_says_why_it_is_off(monkeypatch):
    launched = ["server", "--cache-disk", "/c", "--cache-disk-max-size", "4096", "--cache-disk-keep-free-mib", "20480"]
    monkeypatch.setattr(pc, "disk_space", lambda p: (30 * GiB, 1000 * GiB))
    assert pc.resume_status(launched) == {"on": True, "limit_mib": 4096}
    monkeypatch.setattr(pc, "disk_space", lambda p: (15 * GiB, 1000 * GiB))   # the disk filled after the launch
    assert pc.resume_status(launched) == {"on": False, "reason": "low_disk", "free_mib": 15 * 1024,
                                          "needs_free_mib": 20 * 1024 + pc.DISK_MIN_MIB}
    monkeypatch.setattr(pc, "disk_space", lambda p: (15 * GiB, 1000 * GiB))
    off = pc.resume_status(["server"])
    assert off == {"on": False, "reason": "low_disk", "free_mib": 15 * 1024, "needs_free_mib": 21 * 1024}
    assert pc.disk_tier_mib(off["needs_free_mib"] * MiB, 1000 * GiB)[0] >= pc.DISK_MIN_MIB
    monkeypatch.setattr(pc, "disk_space", lambda p: (500 * GiB, 1000 * GiB))
    assert pc.resume_status(["server"]) == {"on": False, "reason": "unavailable"}


def test_apply_sets_both_tiers_in_a_private_folder_per_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(pc, "free_ram_bytes", lambda: 8 * GiB)
    monkeypatch.setattr(pc, "disk_space", lambda p: (500 * GiB, 1000 * GiB))
    cmd = ["llama-server", "--cache-ram", "8192", "--ctx-size", "4096"]
    pc.apply(cmd, footprint_bytes=4 * GiB, ram_total_bytes=16 * GiB, reserve_bytes=3 * GiB,
             min_state_bytes=100 * MiB, signature="sig-a")
    assert cmd.count("--cache-ram") == 1 and cmd[cmd.index("--cache-ram") + 1] == "512"
    d = cmd[cmd.index("--cache-disk") + 1]
    assert d.startswith(str(tmp_path / "data" / "localcode-agent" / "prompt-cache"))
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(pc.cache_root()).st_mode) == 0o700
    assert int(cmd[cmd.index("--cache-disk-max-size") + 1]) == 100 * 1024
    assert "--cache-disk-mib" not in cmd
    assert int(cmd[cmd.index("--cache-disk-keep-free-mib") + 1]) == 20 * 1024
    # applying again replaces the values instead of adding flags
    pc.apply(cmd, footprint_bytes=4 * GiB, ram_total_bytes=16 * GiB, reserve_bytes=3 * GiB,
             min_state_bytes=100 * MiB, signature="sig-a")
    assert all(cmd.count(f) == 1 for f in pc.FLAGS if f != "--cache-disk-mib")
    # another launch gets another folder
    other = ["llama-server"]
    pc.apply(other, footprint_bytes=4 * GiB, ram_total_bytes=16 * GiB, reserve_bytes=3 * GiB,
             min_state_bytes=100 * MiB, signature="sig-b")
    assert other[other.index("--cache-disk") + 1] != d


def test_no_disk_tier_below_the_floor(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(pc, "free_ram_bytes", lambda: 8 * GiB)
    monkeypatch.setattr(pc, "disk_space", lambda p: (17 * GiB, 1800 * GiB))
    cmd = pc.apply(["llama-server"], footprint_bytes=4 * GiB, ram_total_bytes=16 * GiB, reserve_bytes=3 * GiB,
                   min_state_bytes=100 * MiB, signature="sig")
    assert "--cache-disk" not in cmd


def test_old_launch_folders_are_deleted(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(pc, "free_ram_bytes", lambda: 8 * GiB)
    monkeypatch.setattr(pc, "disk_space", lambda p: (500 * GiB, 1000 * GiB))
    dirs = []
    for i, sig in enumerate(["a", "b", "c"]):
        cmd = pc.apply(["llama-server"], footprint_bytes=GiB, ram_total_bytes=16 * GiB, reserve_bytes=3 * GiB,
                       min_state_bytes=MiB, signature=sig)
        d = cmd[cmd.index("--cache-disk") + 1]
        os.utime(d, (1000 + i, 1000 + i))
        dirs.append(d)
    assert not os.path.exists(dirs[0]) and os.path.exists(dirs[1]) and os.path.exists(dirs[2])


def test_launch_signature_ignores_cache_sizes_and_follows_the_model_file(tmp_path):
    from localcode.ui import warmup
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    a = ["bin", "--model", str(model), "--cache-ram", "0", "--cache-disk", "/a", "--cache-disk-mib", "1"]
    b = ["bin", "--model", str(model), "--cache-ram", "512", "--cache-disk-max-size", "9", "--cache-disk-keep-free-mib", "3"]
    assert warmup.launch_signature(a) == warmup.launch_signature(b)
    model.write_bytes(b"xy")   # a different file under the same name
    assert warmup.launch_signature(a) != warmup.launch_signature(b + ["--ctx-size", "1"])
    before = warmup.launch_signature(b)
    model.write_bytes(b"xyz")
    assert warmup.launch_signature(b) != before


def test_no_server_probe_when_disk_cache_cannot_fit(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(pc, "free_ram_bytes", lambda: None)
    monkeypatch.setattr(pc, "disk_space", lambda p: (10 * GiB, 1000 * GiB))
    monkeypatch.setattr(pc, "server_has_disk_tier", lambda _: pytest.fail("unnecessary process launch"))
    cmd = pc.apply(["server"], footprint_bytes=8 * GiB, ram_total_bytes=16 * GiB,
                   reserve_bytes=3 * GiB, min_state_bytes=MiB, signature="sig")
    assert cmd == ["server", "--cache-ram", "1024"]


def test_private_cache_never_follows_redirected_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", "project")
    assert pc.cache_root().is_relative_to(tmp_path)
    monkeypatch.setattr(pc, "free_ram_bytes", lambda: 8 * GiB)
    monkeypatch.setattr(pc, "disk_space", lambda p: (500 * GiB, 1000 * GiB))
    root = pc.cache_root()
    root.mkdir(parents=True)
    other = tmp_path / "other"
    other.mkdir()
    pc.launch_dir("sig").symlink_to(other)
    cmd = pc.apply(["server"], footprint_bytes=GiB, ram_total_bytes=16 * GiB,
                   reserve_bytes=3 * GiB, min_state_bytes=MiB, signature="sig")
    assert "--cache-disk" not in cmd
    (root / "unrelated").mkdir()
    pc.launch_dir("second").mkdir()
    pc.launch_dir("third").mkdir()
    pc.prune(pc.launch_dir("third"))
    assert (root / "unrelated").exists() and pc.launch_dir("sig").is_symlink()


def test_native_disk_reservations(tmp_path):
    """Link the scheduler from the macOS release build, without loading a model."""
    import shlex
    import subprocess
    from pathlib import Path

    tests = Path(__file__).resolve().parent
    build = tests.parent / "llama-cpp-turboquant/build-ci/tools/server"
    link_file = build / "CMakeFiles/llama-server.dir/link.txt"
    if not link_file.is_file():
        pytest.skip("requires a static Makefiles llama-server build")
    flags = build / "CMakeFiles/server-context.dir/flags.make"
    includes = [arg for line in flags.read_text().splitlines()
                if line.startswith(("CXX_INCLUDES =", "CXX_DEFINES ="))
                for arg in shlex.split(line.split(" = ")[1])]
    link = shlex.split(link_file.read_text())
    exe = tmp_path / "reserve-test"
    subprocess.run([link[0], "-std=c++17", *includes, tests / "cache_reserve.cpp", "-o", exe,
                    *link[link.index("-o") + 2:]], cwd=build, check=True, timeout=60)
    subprocess.run([exe], check=True, timeout=10)
