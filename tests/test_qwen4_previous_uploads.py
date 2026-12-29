"""Unsloth's Dynamic v3.5 Qwen 4 files keep the names of the older ones. An installed older copy keeps
working offline, is never fetched again on its own, and is offered as an update of its first part.
Files here are sparse: the real sizes, no weights."""
import os
import threading
from types import SimpleNamespace

import pytest

from localcode import bootstrap, hf_community, model_files, models_catalog
from localcode.models_catalog import PREVIOUS_FIRST_PARTS, QWEN4_REVISION, by_key, choice_for_quant, group_by_key

GROUP = "qwen-4-35b-a3b"
PART2 = models_catalog.QWEN4_SECOND_PART_BYTES
Q4, Q2 = by_key("qwen4"), by_key("qwen4-q2")
IQ2_M = "Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf"


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path / "lc"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    d = tmp_path / "models"
    d.mkdir()
    monkeypatch.setattr(models_catalog, "model_dir", lambda: d)
    monkeypatch.setattr(model_files, "search_roots", lambda _d: [d, tmp_path / "hub"])
    monkeypatch.setattr(bootstrap, "_download_parallel", lambda *a, **k: pytest.fail("downloaded without being asked"))
    return d


def _sparse(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    os.truncate(path, size)
    return path


def _split(folder, filename, first_bytes):
    _sparse(folder / filename.replace("-00001-", "-00002-"), PART2)
    return _sparse(folder / filename, first_bytes)


def _hashes(monkeypatch, sha):
    """Every file reads as ``sha``; returns the paths that were read."""
    read = []
    monkeypatch.setattr(bootstrap, "_sha256_file", lambda p: read.append(p) or sha)
    return read


def _supervisor(models):
    from localcode.ui.supervisor import Supervisor
    sup = Supervisor.__new__(Supervisor)
    sup.download, sup.download_cancel, sup.models_dir, sup.current = None, threading.Event(), models, None
    return sup


def _row(choice):
    return SimpleNamespace(filename=choice.filename, shards=choice.shards, size_gb=choice.size_gb, sha256=choice.sha256)


def test_the_pins_are_the_new_uploads():
    for key in ("qwen4", "qwen4-q2", "qwen4-iq2xs"):
        c = by_key(key)
        size, shas = PREVIOUS_FIRST_PARTS[c.filename]
        assert c.revision == QWEN4_REVISION and c.sha256 not in shas
        assert c.shards[1][1] == PART2 and sum(n for _, n in c.shards) == c.size_bytes
    assert PREVIOUS_FIRST_PARTS[Q4.filename][0] != Q4.shards[0][1]
    assert PREVIOUS_FIRST_PARTS[Q2.filename][0] == Q2.shards[0][1]   # only the hash tells these apart
    assert all(len(sha) == 64 for _, shas in PREVIOUS_FIRST_PARTS.values() for sha in shas)


@pytest.mark.parametrize("choice", [Q4, Q2], ids=["other-size", "same-size"])
@pytest.mark.parametrize("upload", [0, 1])
def test_an_installed_older_copy_still_loads_and_is_not_fetched_again(models, monkeypatch, choice, upload):
    size, shas = PREVIOUS_FIRST_PARTS[choice.filename]
    first = _split(models, choice.filename, size)
    read = _hashes(monkeypatch, shas[upload])
    assert model_files.find_model(choice.filename, models) == first
    assert _supervisor(models)._model_ready(choice.filename, _row(choice))
    assert bootstrap.download_model(choice) == (True, str(first))
    assert bootstrap.download_model(choice) == (True, str(first))
    assert first.is_file() and len(read) == 1   # hashed once, then remembered


def test_a_receipt_from_an_earlier_release_is_enough(models, monkeypatch):
    size, shas = PREVIOUS_FIRST_PARTS[Q4.filename]
    first = _split(models, Q4.filename, size)
    bootstrap._remember_verified(first, shas[0], True)
    monkeypatch.setattr(bootstrap, "_sha256_file", lambda p: pytest.fail("read 25 GB again"))
    assert bootstrap.get_model_path(Q4.filename) == first


def test_damaged_or_partial_copies_are_still_refused(models, monkeypatch):
    size, _ = PREVIOUS_FIRST_PARTS[Q4.filename]
    first = _split(models, Q4.filename, size)
    _hashes(monkeypatch, "0" * 64)
    assert bootstrap.get_model_path(Q4.filename) is None
    os.truncate(first, size - 1)
    assert model_files.find_model(Q4.filename, models) is None
    os.truncate(first, size)
    os.truncate(models / Q4.filename.replace("-00001-", "-00002-"), PART2 - 1)
    assert model_files.find_model(Q4.filename, models) is None
    assert not _supervisor(models)._model_ready(Q4.filename, _row(Q4))


def test_finishing_an_older_same_size_download_keeps_its_first_part(models, monkeypatch):
    size, shas = PREVIOUS_FIRST_PARTS[Q2.filename]
    first = _sparse(models / Q2.filename, size)
    _hashes(monkeypatch, shas[1])
    fetched = []
    monkeypatch.setattr(bootstrap, "_download_parallel",
                        lambda url, dest, **k: fetched.append(dest.name) or _sparse(dest, k["expected_size"]))
    assert bootstrap.download_model(Q2) == (True, str(first))
    assert fetched == [Q2.filename.replace("-00001-", "-00002-")] and first.is_file()


def test_the_update_is_offered_without_network_or_hashing(models, monkeypatch):
    monkeypatch.setattr(hf_community, "_get", lambda *a, **k: pytest.fail("network used for a catalog model"))
    monkeypatch.setattr(bootstrap, "_sha256_file", lambda p: pytest.fail("hashed to draw the picker"))
    sup, g = _supervisor(models), group_by_key(GROUP)
    first = _split(models, Q4.filename, PREVIOUS_FIRST_PARTS[Q4.filename][0])
    update = sup._catalog_update(g, _row(Q4), first)
    assert update == {"revision": QWEN4_REVISION, "bytes": 25096552544,
                      "files": [(Q4.filename, Q4.shards[0][0], Q4.sha256, 25096552544)]}
    os.truncate(first, Q4.shards[0][1])
    assert sup._catalog_update(g, _row(Q4), first) is None   # the new one

    size, shas = PREVIOUS_FIRST_PARTS[Q2.filename]
    first = _split(models, Q2.filename, size)
    assert sup._catalog_update(g, _row(Q2), first) is None   # same size, hash not known: no offer
    bootstrap._remember_verified(first, shas[1], True)
    assert sup._catalog_update(g, _row(Q2), first)["bytes"] == size
    bootstrap._remember_verified(first, Q2.sha256, True)
    assert sup._catalog_update(g, _row(Q2), first) is None


def test_a_size_outside_the_curated_picks_works_the_same(models, monkeypatch):
    name = "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
    size, shas = PREVIOUS_FIRST_PARTS[name]
    first = _split(models, name, size)
    sup, g = _supervisor(models), group_by_key(GROUP)
    row = SimpleNamespace(filename=name, size_gb=31.0, sha256="e" * 64,
                          shards=((f"UD-Q3_K_XL/{name}", size + 4096), (f"UD-Q3_K_XL/{name}".replace("-00001-", "-00002-"), PART2)))
    assert sup._model_ready(name, row)
    monkeypatch.setattr(models_catalog, "_listed_revision", lambda g: "f" * 40)
    assert sup._catalog_update(g, row, first)["files"] == [(name, f"UD-Q3_K_XL/{name}", "e" * 64, size + 4096)]
    _hashes(monkeypatch, shas[0])
    assert bootstrap._is_complete_download(first, choice_for_quant(g, name, 31.0, row.shards, row.sha256))
    # A listing cached before the new upload still describes the old file: nothing to offer.
    row.sha256, row.shards = shas[1], ((row.shards[0][0], size), row.shards[1])
    assert sup._catalog_update(g, row, first) is None


def test_the_update_replaces_only_the_first_part_and_leaves_other_apps_files(models, monkeypatch, tmp_path):
    from localcode import transfer
    size, _ = PREVIOUS_FIRST_PARTS[Q4.filename]
    theirs = _split(tmp_path / "hub", Q4.filename, size)   # another app's copy, not in our folder yet
    sup, g = _supervisor(models), group_by_key(GROUP)
    monkeypatch.setattr(sup, "_group", lambda key: g)
    monkeypatch.setattr(sup, "_installed_models", lambda: {Q4.filename: theirs})
    assert sup._catalog_update(g, _row(Q4), theirs)
    urls = []
    monkeypatch.setattr(transfer, "download", lambda url, dest, **k: urls.append(url) or _sparse(dest, k["expected_size"]))
    _hashes(monkeypatch, Q4.sha256)
    assert sup.update_model(GROUP, Q4.filename)["background"]
    for _ in range(200):
        if sup.download["state"] != "downloading":
            break
        threading.Event().wait(0.02)
    assert sup.download["state"] == "done"
    assert urls == [f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{QWEN4_REVISION}/{Q4.shards[0][0]}"]
    mine = models / Q4.filename
    assert not mine.is_symlink() and mine.stat().st_size == Q4.shards[0][1]
    assert theirs.stat().st_size == size
    assert bootstrap.recorded_sha(mine) == Q4.sha256
    assert bootstrap.get_model_path(Q4.filename) == mine
    assert sup._catalog_update(g, _row(Q4), mine) is None


def test_a_failed_update_keeps_the_old_copy(models, monkeypatch):
    from localcode import transfer
    size, _ = PREVIOUS_FIRST_PARTS[Q4.filename]
    first = _split(models, Q4.filename, size)
    update = _supervisor(models)._catalog_update(group_by_key(GROUP), _row(Q4), first)
    monkeypatch.setattr(transfer, "download", lambda url, dest, **k: _sparse(dest, k["expected_size"]))
    _hashes(monkeypatch, "0" * 64)
    with pytest.raises(ValueError):
        hf_community.download_update(Q4.hf_repo, update, models, [Q4.filename], catalog=True)
    assert first.stat().st_size == size and len(list(models.iterdir())) == 2


def test_the_q2_key_still_opens_an_installed_iq2_m(models):
    from localcode.ui.launch import _model_alias
    _split(models, IQ2_M, 15092736096)
    assert _model_alias("qwen4-q2", models) == "Qwen4-35B-A3B-UD-IQ2_M"
    _split(models, Q2.filename, Q2.shards[0][1])
    assert _model_alias("qwen4-q2", models) == "Qwen4-35B-A3B-UD-Q2_K_XL"
