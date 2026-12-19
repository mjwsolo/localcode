"""Regressions: North's window on large Macs, projector files, offline listings, stale split
listings, download errors, a broken settings file and the measurement index."""
from __future__ import annotations

import json
import os
import struct
import threading
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from localcode import bootstrap, config, hf_community, hf_quants, mem_profile, models_catalog

REPO = "org/Tiny-Coder-GGUF"
SHA = "a" * 64
META = {"sha": "c" * 40, "gguf": {"architecture": "qwen35moe", "tools": True, "context_length": 32768}}


# ---- North (cohere2moe) window

def _north_header(path: Path) -> None:
    def string(value: str) -> bytes:
        return struct.pack("<Q", len(value)) + value.encode()

    arch = "cohere2moe"
    values = (("block_count", 48), ("attention.head_count", 8), ("attention.key_length", 64), ("context_length", 262144))
    header = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1 + len(values))
    header += string("general.architecture") + struct.pack("<I", 8) + string(arch)
    for key, value in values:
        header += string(f"{arch}.{key}") + struct.pack("<II", 4, value)
    path.write_bytes(header)


@pytest.mark.parametrize("ram,ctx", [(16, 16384), (24, 24576), (32, 32768), (36, 40960),
                                     (48, 98304), (64, 131072), (96, 131072), (128, 131072)])
def test_north_launch_follows_the_ram_ladder_from_48_gb(tmp_path, monkeypatch, ram, ctx):
    from localcode.ui.server_cmd import server_command
    path = tmp_path / "North-Mini-Code-1.0-UD-Q4_K_M.gguf"
    _north_header(path)
    monkeypatch.setenv("LOCALCODE_RAM_GB", str(ram))
    cmd = server_command(str(path), 8081)
    assert int(cmd[cmd.index("--ctx-size") + 1]) == ctx


def test_north_fit_charges_the_larger_window_only_where_it_is_used():
    from localcode.fit import _launch_overhead_gb
    name = "North-Mini-Code-1.0-UD-Q4_K_M.gguf"
    assert _launch_overhead_gb(name, 19.2, 36) == pytest.approx(2.8)
    assert _launch_overhead_gb(name, 19.2, 64) == pytest.approx(2.8 + 65536 * 14144 / 1e9)


# ---- projector and drafter files

@pytest.fixture
def models(tmp_path, monkeypatch):
    folder = tmp_path / "models"
    folder.mkdir()
    monkeypatch.setenv("LOCALCODE_MODEL_DIR", str(folder))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(bootstrap, "get_model_path", _by_name(folder))
    return folder


def _by_name(folder: Path):
    return lambda name=None: folder / name if name and (folder / name).is_file() else None


def _vision_choice():
    return next(c for c in models_catalog.CHOICES if c.mmproj_filename and c.mmproj_hf_filename
                and c.mmproj_hf_filename != c.mmproj_filename and not c.shards)


@pytest.mark.projector_download
def test_a_projector_never_takes_a_file_with_the_generic_name(models, monkeypatch):
    choice = replace(_vision_choice(), mmproj_sha256=None)
    users = models / choice.mmproj_hf_filename
    users.write_bytes(b"another model's projector")
    calls = []

    def download(url, dest, **kw):
        calls.append((url, dest.name))
        dest.write_bytes(b"p")

    monkeypatch.setattr(bootstrap, "_download_parallel", download)
    ok, res = bootstrap.download_mmproj(choice)
    assert ok, res
    assert users.read_bytes() == b"another model's projector"
    assert Path(res) == choice.mmproj_path and choice.mmproj_path.read_bytes() == b"p"
    assert len(calls) == 1 and calls[0][0].endswith("/" + choice.mmproj_hf_filename)


def test_a_drafter_never_takes_a_file_with_the_repo_name(models, monkeypatch):
    base = next(c for c in models_catalog.CHOICES if c.drafter and not c.shards)
    choice = replace(base, drafter=replace(base.drafter, sha256=None, size_bytes=None, hf_filename="MTP/head.gguf",
                                           filename="mtp-unique-head.gguf"))
    users = models / "MTP" / "head.gguf"
    users.parent.mkdir()
    users.write_bytes(b"other")
    monkeypatch.setattr(models_catalog, "installed_drafter_path", lambda d: None)
    monkeypatch.setattr(bootstrap, "_download_parallel", lambda url, dest, **kw: dest.write_bytes(b"head"))
    ok, res = bootstrap.download_drafter(choice)
    assert ok, res
    assert users.read_bytes() == b"other" and Path(res).read_bytes() == b"head"
    assert Path(res) == choice.drafter.local_path


@pytest.mark.projector_download
def test_a_projector_download_can_be_cancelled(models, monkeypatch):
    cancel = threading.Event()
    cancel.set()
    monkeypatch.setattr(bootstrap, "_download_parallel", lambda *a, **k: pytest.fail("downloaded after cancel"))
    assert bootstrap.download_mmproj(_vision_choice(), cancel_event=cancel) == (False, "cancelled")


# ---- community repo listings

TREE = [{"path": "mmproj-F16.gguf", "lfs": {"oid": SHA, "size": 9}},
        {"path": "dflash-Tiny-Coder-Q4_K_M.gguf", "lfs": {"oid": SHA, "size": 8}}]


@pytest.fixture
def community(tmp_path, monkeypatch):
    """A repo whose file listing fails while ``state['down']``."""
    state = {"down": True, "trees": 0}

    def get(url, params=None):
        if "/tree/" not in url:
            return META
        state["trees"] += 1
        if state["down"]:
            raise httpx.ConnectError("offline")
        return TREE

    monkeypatch.setattr(hf_community, "_get", get)
    monkeypatch.setattr(hf_community, "_groups", {})
    monkeypatch.setattr(hf_community, "_unlisted", {}, raising=False)
    monkeypatch.setattr(hf_community, "_meta", {})
    monkeypatch.setattr(hf_quants, "_home_dir", lambda: tmp_path)
    monkeypatch.setattr(hf_community, "_RELIST_SEC", 0.0, raising=False)
    return state


def test_a_failed_listing_is_tried_again(community):
    assert not hf_community.group("hf:" + REPO).sidecars
    community["down"] = False
    g = hf_community.group("hf:" + REPO)
    assert g.mmproj_hf_filename == "mmproj-F16.gguf" and len(g.sidecars) == 2
    hf_community.group("hf:" + REPO)
    assert community["trees"] == 2   # a good listing is kept


def test_a_failed_listing_does_not_hit_the_network_on_every_call(community, monkeypatch):
    monkeypatch.setattr(hf_community, "_RELIST_SEC", 30.0)
    for _ in range(3):
        hf_community.group("hf:" + REPO)
    assert community["trees"] == 1


def test_a_failed_listing_keeps_the_saved_projector_and_heads(community):
    name = "Tiny-Coder-Q4_K_M.gguf"
    community["down"] = False
    hf_community.remember(hf_community.group("hf:" + REPO), name)
    hf_community._groups.clear()
    community["down"] = True
    g = hf_community.group("hf:" + REPO)
    assert len(g.sidecars) == 2
    hf_community.remember(g, "Tiny-Coder-Q8_0.gguf")
    hf_community._groups.clear()
    assert len(hf_community.group_for_filename(name).sidecars) == 2


def test_a_download_recorded_without_a_listing_is_listed_later(community):
    name = "Tiny-Coder-Q4_K_M.gguf"
    hf_community.remember(hf_community.group("hf:" + REPO), name)
    # A restart: the registry is all there is, then the network is back.
    hf_community._groups.clear()
    hf_community._unlisted.clear()
    trees = community["trees"]
    assert not hf_community.group_for_filename(name).sidecars and community["trees"] == trees
    community["down"] = False
    assert len(hf_community.group("hf:" + REPO).sidecars) == 2
    assert len(hf_community.group_for_filename(name).sidecars) == 2


def test_a_split_quant_keeps_its_folder_after_the_listing_is_gone(community, monkeypatch):
    first = "Tiny-Coder-Q4_K_M-00001-of-00002.gguf"
    tree = [{"path": "mmproj-F16.gguf", "lfs": {"oid": SHA, "size": 9}},
            {"path": "Q4/mmproj-F16.gguf", "lfs": {"oid": SHA, "size": 7}},
            {"path": "Q4/dflash-Tiny-Coder.gguf", "lfs": {"oid": SHA, "size": 8}}]
    monkeypatch.setattr(hf_community, "_tree", lambda repo, rev: tree)
    g = hf_community.group("hf:" + REPO)
    shards = ((f"Q4/{first}", 5), ("Q4/Tiny-Coder-Q4_K_M-00002-of-00002.gguf", 5))
    listed = models_catalog.choice_for_quant(g, first, 0.0, shards)
    assert listed.drafter and listed.mmproj_hf_filename == "Q4/mmproj-F16.gguf"
    quant = hf_quants.Quant(filename=first, label="Q4_K_M", size_gb=0.1, is_mmproj=False, shards=shards)
    hf_quants._write_cache(REPO, [quant], g.revision)
    hf_community.remember(g, first)   # takes the path from the saved listing
    hf_quants.forget_listing(REPO)
    offline = models_catalog.choice_for_quant(g, first, 0.0)
    assert offline.drafter == listed.drafter
    assert offline.mmproj_hf_filename == listed.mmproj_hf_filename
    assert models_catalog.drafter_for(g, first) == listed.drafter


def test_a_registry_without_paths_or_with_a_bad_one_still_works(community):
    name = "Tiny-Coder-Q4_K_M.gguf"
    community["down"] = False
    g = hf_community.group("hf:" + REPO)
    hf_community.remember(g, name)
    path = hf_community._registry_path()
    data = json.loads(path.read_text())
    for n, paths in enumerate((None, [], {name: "../../" + name}, {name: 5}, {name: "Q4/other.gguf"})):
        data["paths"] = paths
        path.write_text(json.dumps(data))
        os.utime(path, ns=(1, 10**9 * (n + 1)))
        assert hf_community.repo_path_for_file(REPO, name) is None
        assert hf_community.group_for_filename(name) is not None


# ---- split downloads and errors

def _split_choice(models: Path):
    g = models_catalog.by_group("deepseek-v4-flash")
    stem = "Tiny-Split-Q4_K_M"
    shards = tuple((f"Q4/{stem}-0000{i}-of-00002.gguf", 4) for i in (1, 2))
    return models_catalog.choice_for_quant(g, shards[0][0].split("/")[1], 1e-8, shards)


def test_a_reuploaded_shard_stops_before_it_downloads_and_drops_the_listing(models, monkeypatch):
    choice = _split_choice(models)
    sizes, forgotten = [], []

    def download(url, dest, *, expected_size=None, **kw):
        sizes.append(expected_size)
        raise OSError("Remote file size differs from the catalog")

    monkeypatch.setattr(bootstrap, "_download_parallel", download)
    monkeypatch.setattr(bootstrap, "DOWNLOAD_BACKOFFS", (0, 0))
    monkeypatch.setattr(hf_quants, "forget_listing", forgotten.append)
    ok, res = bootstrap.download_model(choice)
    assert not ok and "updated" in res
    assert sizes == [4]   # told the size, and not retried
    assert forgotten == [choice.hf_repo]


@pytest.mark.parametrize("message,category", [
    ("IncompleteRead(4038656 bytes read, 12 more expected)", "unknown"),
    ("IncompleteRead(1404928 bytes read, 12 more expected)", "unknown"),
    ("IncompleteRead(5407112 bytes read, 12 more expected)", "unknown"),
    ("HTTP Error 401: Unauthorized", "auth"), ("HTTP Error 403: Forbidden", "auth"),
    ("HTTP Error 404: Not Found", "not_found"), ("Tunnel connection failed: 407", "proxy"),
])
def test_http_codes_are_whole_numbers(message, category):
    assert bootstrap._classify_download_error(Exception(message)) == category


def test_a_lone_first_shard_is_not_the_default_model(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    choice = _split_choice(tmp_path)
    monkeypatch.setattr(models_catalog, "CHOICES", [choice])
    for folder in (tmp_path, tmp_path / "home" / "models"):
        folder.mkdir(parents=True, exist_ok=True)
        first, second = (folder / path.split("/")[1] for path, _ in choice.shards)
        first.write_bytes(b"1234")
        assert bootstrap.get_model_path() is None
        second.write_bytes(b"1234")
        assert bootstrap.get_model_path() == first
        first.unlink()
        second.unlink()


# ---- settings file

def test_a_typo_in_the_settings_file_is_named_and_the_file_is_kept(tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.toml"
    monkeypatch.setattr(config, "get_config_path", lambda: path)
    monkeypatch.setattr(config, "_WARNED_SECTIONS", set())
    broken = '[runtime]\nmodel_dir = "/models"\ntemperature = = 0.3\n'
    path.write_text(broken)
    cfg = config.load_global_config()
    config.load_global_config()
    assert capsys.readouterr().err.count("not valid TOML") == 1
    config.save_config(cfg)
    kept = tmp_path / "config.toml.bad"
    assert kept.read_text() == broken and kept.stat().st_mode & 0o777 == 0o600
    kept.unlink()
    config.save_config(config.load_global_config())
    assert not kept.exists()   # a good file needs no copy


def test_two_savers_do_not_lose_each_others_change(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    monkeypatch.setattr(config, "get_config_path", lambda: path)
    config.save_config(config.load_global_config())
    first, second = config.load_config(), config.load_config()
    first.runtime.model_dir = "/one"
    second.ui.thinking_mode = "on"
    real, other = config._toml_str, []

    def slow(value):
        if not other:
            other.append(threading.Thread(target=config.save_config, args=(second,)))
            other[0].start()
            other[0].join(0.3)   # time to slip in between the read and the write
        return real(value)

    monkeypatch.setattr(config, "_toml_str", slow)
    config.save_config(first)
    other[0].join(5)
    saved = config.load_global_config()
    assert (saved.runtime.model_dir, saved.ui.thinking_mode) == ("/one", "on")


# ---- measurement index

def test_latest_reads_a_measurement_once_and_sees_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(mem_profile, "_cache_dir", lambda: tmp_path)
    reads = []
    real = mem_profile._read
    monkeypatch.setattr(mem_profile, "_read", lambda p: reads.append(p.name) or real(p))
    mem_profile._write(tmp_path / "a.json", mem_profile.Profile(1, 2.0, 3), Path("m.gguf"))
    (tmp_path / "broken.json").write_text("[")
    for _ in range(3):
        assert mem_profile.latest("m.gguf").resident == 1
    assert reads == ["a.json"]
    mem_profile._write(tmp_path / "a.json", mem_profile.Profile(9, 2.0, 3), Path("m.gguf"))
    assert mem_profile.latest("m.gguf").resident == 9
    assert mem_profile.latest("other.gguf") is None
    (tmp_path / "a.json").unlink()
    assert mem_profile.latest("m.gguf") is None
