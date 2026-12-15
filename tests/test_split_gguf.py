"""Split (sharded) GGUF quants: listing, download, installed detection, load path."""
import threading
from pathlib import Path

import pytest

from localcode import bootstrap, hf_quants, models_catalog, split_gguf
from localcode.model_files import model_files
from localcode.ui import supervisor

GB = 10 ** 9


def entry(path, size):
    return {"path": path, "size": size, "lfs": {"size": size}}


def flint_tree():
    return [
        entry("README.md", 1000),
        entry("flint-Q4_K_M.gguf", 4 * GB),
        entry("mmproj-F16.gguf", GB),
        # split in a subfolder
        entry("BF16/flint-BF16-00001-of-00003.gguf", 1_000_000),
        entry("BF16/flint-BF16-00002-of-00003.gguf", 49_900_000_000),
        entry("BF16/flint-BF16-00003-of-00003.gguf", 29_600_000_000),
        # split at the top level
        entry("flint-UD-Q8_K_XL-00001-of-00002.gguf", 30 * GB),
        entry("flint-UD-Q8_K_XL-00002-of-00002.gguf", 5 * GB),
        # sidecar splits and unrelated subfolders stay out
        entry("MTP/flint-MTP-Q4_0-00001-of-00002.gguf", GB),
        entry("MTP/flint-MTP-Q4_0-00002-of-00002.gguf", GB),
        entry("mmproj-BF16-00001-of-00002.gguf", GB),
        entry("mmproj-BF16-00002-of-00002.gguf", GB),
        entry("old/flint-Q2_K.gguf", GB),
        # a split with a missing shard is not listed
        entry("Q6/flint-Q6_K-00001-of-00003.gguf", GB),
        entry("Q6/flint-Q6_K-00003-of-00003.gguf", GB),
    ]


def test_listing_groups_shards_into_one_quant():
    entries = flint_tree()
    quants = [q for e in entries if (q := hf_quants._quant_from_entry(e))] + hf_quants._split_quants(entries)
    by_label = {q.label: q for q in quants}
    assert sorted(by_label) == ["BF16", "Q4_K_M", "UD-Q8_K_XL"]
    bf16 = by_label["BF16"]
    assert bf16.filename == "flint-BF16-00001-of-00003.gguf"
    assert bf16.size_gb == pytest.approx(79.501, abs=0.001)
    assert [p for p, _ in bf16.shards] == [
        "BF16/flint-BF16-00001-of-00003.gguf",
        "BF16/flint-BF16-00002-of-00003.gguf",
        "BF16/flint-BF16-00003-of-00003.gguf",
    ]
    top = by_label["UD-Q8_K_XL"]
    assert top.size_gb == 35.0 and len(top.shards) == 2
    assert by_label["Q4_K_M"].shards == ()


def test_fetch_quants_lists_split_and_caches_shards(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path))

    class Resp:
        def raise_for_status(self): pass
        def json(self): return flint_tree()

    monkeypatch.setattr(hf_quants.httpx, "get", lambda *a, **k: Resp())
    quants = hf_quants.fetch_quants("unsloth/flint-GGUF")
    assert [q.label for q in quants] == ["Q4_K_M", "UD-Q8_K_XL", "BF16"]
    cached, _ = hf_quants._read_cache("unsloth/flint-GGUF")
    assert cached == quants
    assert isinstance(cached[2].shards[0], tuple)


def test_label_and_alias_of_a_shard():
    assert hf_quants._parse_label("BF16/flint-BF16-00001-of-00003.gguf") == "BF16"
    assert split_gguf.display_alias("flint-BF16-00001-of-00003.gguf") == "flint-BF16"
    assert split_gguf.display_alias("flint-Q4_K_M.gguf") == "flint-Q4_K_M"
    assert models_catalog._quant_label("flint-UD-Q8_K_XL-00001-of-00002.gguf") == "UD-Q8_K_XL"


def make_split(directory: Path, stem="flint-BF16", sizes=(10, 20, 30)):
    n = len(sizes)
    names = [f"{stem}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]
    for name, size in zip(names, sizes):
        (directory / name).write_bytes(b"x" * size)
    return names


def test_split_complete_needs_every_shard_at_its_size(tmp_path):
    names = make_split(tmp_path)
    first = tmp_path / names[0]
    sizes = {n: s for n, s in zip(names, (10, 20, 30))}
    assert split_gguf.split_complete(first, sizes)
    assert split_gguf.total_bytes(first) == 60
    (tmp_path / names[2]).write_bytes(b"x" * 29)  # short shard
    assert not split_gguf.split_complete(first, sizes)
    (tmp_path / names[2]).write_bytes(b"x" * 30)
    (tmp_path / names[1]).unlink()  # missing shard
    assert not split_gguf.split_complete(first, sizes)


def test_model_files_lists_only_complete_splits_by_first_shard(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    d = tmp_path / "models"
    d.mkdir()
    names = make_split(d)
    (d / "plain-Q4_K_M.gguf").write_bytes(b"x" * 5)
    found = model_files(d)
    assert names[0] in found and names[1] not in found and names[2] not in found
    (d / names[1]).unlink()
    assert names[0] not in model_files(d)


def test_load_path_is_the_first_shard(tmp_path):
    names = make_split(tmp_path)
    assert split_gguf.resolve_model_path(tmp_path, "flint-BF16") == tmp_path / names[0]
    (tmp_path / "flint-Q4_K_M.gguf").write_bytes(b"x")
    assert split_gguf.resolve_model_path(tmp_path, "flint-Q4_K_M") == tmp_path / "flint-Q4_K_M.gguf"
    sup = supervisor.Supervisor.__new__(supervisor.Supervisor)
    sup.models_dir = tmp_path
    assert sup._model_path("flint-BF16").name == "flint-BF16-00001-of-00003.gguf"


def test_link_and_remove_cover_all_shards(tmp_path):
    src, dst = tmp_path / "hub", tmp_path / "models"
    src.mkdir()
    names = make_split(src)
    split_gguf.link_split(src / names[0], dst)
    assert sorted(p.name for p in dst.iterdir()) == names
    assert split_gguf.remove_split(dst / names[0]) == names
    assert not list(dst.iterdir())
    assert all((src / n).exists() for n in names)


def test_link_split_follows_snapshot_symlinks_to_hash_named_blobs(tmp_path):
    snap, blobs, dst = tmp_path / "snap", tmp_path / "blobs", tmp_path / "models"
    snap.mkdir()
    blobs.mkdir()
    names = make_split(tmp_path / "scratch") if (tmp_path / "scratch").mkdir() is None else []
    for i, n in enumerate(names):
        blob = blobs / f"hash{i}"
        blob.write_bytes((tmp_path / "scratch" / n).read_bytes())
        (snap / n).symlink_to(blob)
    split_gguf.link_split(snap / names[0], dst)
    assert sorted(p.name for p in dst.iterdir()) == names
    assert all((dst / n).resolve().parent == blobs.resolve() for n in names)


def group_and_stem():
    g = supervisor.MODEL_GROUPS[0]
    stem = g.hf_repo.rsplit("/", 1)[-1].removesuffix("-GGUF")
    return g, stem


def split_quant(stem, sizes=(10, 20, 30), sub="BF16"):
    n = len(sizes)
    shards = tuple((f"{sub}/{stem}-BF16-{i:05d}-of-{n:05d}.gguf", s) for i, s in enumerate(sizes, 1))
    return hf_quants.Quant(shards[0][0].rsplit("/", 1)[-1], sum(sizes) / 1e9, "BF16", False, shards)


def test_picker_row_downloaded_only_when_all_shards_present(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    g, stem = group_and_stem()
    q = split_quant(stem)
    sup = supervisor.Supervisor.__new__(supervisor.Supervisor)
    sup.models_dir = tmp_path; sup.current = None
    sup.ram_gb = 64; sup.bandwidth = 150
    sup.state = {"state": "idle", "pct": None}; sup.active = {}
    sup._quant_rows = lambda group, refresh=False: [q]

    def row():
        out = sup.quants(g.key)["quants"]
        return next(r for r in out if r["label"] == "BF16")

    assert row()["downloaded"] is False
    assert row()["alias"] == f"{stem}-BF16"
    names = [p.rsplit("/", 1)[-1] for p, _ in q.shards]
    for n, (_, size) in zip(names[:2], q.shards[:2]):
        (tmp_path / n).write_bytes(b"x" * size)
    assert row()["downloaded"] is False  # last shard missing
    (tmp_path / names[2]).write_bytes(b"x" * 29)
    sup._model_file_cache = None
    assert row()["downloaded"] is False  # short shard
    (tmp_path / names[2]).write_bytes(b"x" * 30)
    sup._model_file_cache = None
    assert row()["downloaded"] is True
    assert sup._model_ready(q.filename, q)


def fake_download(content_by_url, calls):
    def download(url, dest, num_threads=16, on_progress=None, cancel_event=None):
        calls.append(url)
        data = content_by_url[url.split("/resolve/main/", 1)[1]]
        half = len(data) // 2
        dest.write_bytes(data[:half])
        if on_progress:
            on_progress(f"Downloading: {half // 1048576}/{len(data) // 1048576} MB (50%)")
        dest.write_bytes(data)
    return download


def choice_for(g, q):
    return models_catalog.choice_for_quant(g, q.filename, q.size_gb, q.shards)


def test_download_fetches_every_shard_flat_with_combined_progress(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(bootstrap, "get_model_path", lambda *_: None)
    g, stem = group_and_stem()
    q = split_quant(stem, sizes=(2 * 1048576, 6 * 1048576, 4 * 1048576))
    data = {p: b"y" * s for p, s in q.shards}
    calls, msgs = [], []
    monkeypatch.setattr(bootstrap, "_download_parallel", fake_download(data, calls))
    monkeypatch.setattr(bootstrap, "_verify_download_integrity", lambda *_: (True, ""))
    ok, res = bootstrap.download_model(choice_for(g, q), on_progress=msgs.append)
    assert ok
    models = tmp_path / "models"
    assert Path(res) == models / q.filename
    assert sorted(p.name for p in models.iterdir()) == sorted(p.rsplit("/", 1)[-1] for p, _ in q.shards)
    assert [c.split("/resolve/main/", 1)[1] for c in calls] == [p for p, _ in q.shards]
    progress = [m for m in msgs if m.startswith("Downloading:")]
    assert any("/12 MB" in m for m in progress)  # total is the sum of shards
    # an already-complete shard is skipped on a second run
    calls.clear()
    (models / q.filename).unlink()
    ok, _ = bootstrap.download_model(choice_for(g, q), on_progress=msgs.append)
    assert ok and len(calls) == 1


def test_download_cancel_stops_and_keeps_finished_shards(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(bootstrap, "get_model_path", lambda *_: None)
    g, stem = group_and_stem()
    q = split_quant(stem, sizes=(1048576, 1048576))
    cancel = threading.Event()
    calls = []

    def download(url, dest, **kw):
        calls.append(url)
        dest.write_bytes(b"z" * 1048576)
        cancel.set()

    monkeypatch.setattr(bootstrap, "_download_parallel", download)
    ok, res = bootstrap.download_model(choice_for(g, q), cancel_event=cancel)
    assert (ok, res) == (False, "cancelled")
    assert len(calls) == 1


def test_short_shard_after_download_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(bootstrap, "get_model_path", lambda *_: None)
    g, stem = group_and_stem()
    q = split_quant(stem, sizes=(1048576, 1048576))
    monkeypatch.setattr(bootstrap, "_download_parallel", lambda url, dest, **kw: dest.write_bytes(b"s"))
    ok, res = bootstrap.download_model(choice_for(g, q))
    assert not ok and "incomplete" in res


def test_dspark_drafters_are_sidecars_not_quants():
    # DeepSeek V4 repos ship a DSpark drafter at the top level and a second copy
    # in a dspark/ folder; neither is a pickable quant.
    entries = [
        entry("dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf", 10 * GB),
        entry("dspark/dspark-DeepSeek-V4-Flash-0731-BF16.gguf", 11 * GB),
        entry("UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00002.gguf", GB),
        entry("UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00002-of-00002.gguf", GB),
    ]
    quants = [q for e in entries if (q := hf_quants._quant_from_entry(e))] + hf_quants._split_quants(entries)
    assert [q.label for q in quants] == ["UD-Q2_K_XL"]


@pytest.mark.projector_download
def test_projector_of_a_split_model_downloads_one_file(tmp_path, monkeypatch):
    # The projector proxy must not inherit the model's shard list, or the
    # "projector" download fetches the model's shards instead.
    monkeypatch.setenv("LOCALCODE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    g = models_catalog.by_group("deepseek-v4-flash")
    q = split_quant("DeepSeek-V4-Flash-Vision-Exp", sizes=(1048576, 1048576))
    choice = choice_for(g, q)
    calls = []

    def download(url, dest, num_threads=16, on_progress=None, cancel_event=None):
        if threading.current_thread() is not caller:
            return  # a stray background download from another test
        calls.append(url.rsplit("/resolve/", 1)[1])
        dest.write_bytes(b"p" * (1024 ** 3 + 1))

    caller = threading.current_thread()
    monkeypatch.setattr(bootstrap, "_download_parallel", download)
    ok, res = bootstrap.download_mmproj(choice)
    assert ok, res
    assert calls == ["main/mmproj-F16.gguf"]
    assert Path(res).name == g.mmproj_filename


INKLING = "unsloth/Inkling-2-Mini-GGUF"


def inkling_tree():
    return [
        # Unsloth's own looped layout at the root: mainline llama.cpp cannot load these.
        entry("Inkling-2-Mini-UD-Q4_K_XL.gguf", 17 * GB),
        entry("Inkling-2-Mini-UD-IQ2_XXS.gguf", 8 * GB),
        entry("dspark-Inkling-2-Mini-Q8_0.gguf", GB // 2),
        entry("mmproj-F16.gguf", GB // 2),
        # The same tensors in the mainline layout, renamed so tools do not mix them.
        entry("Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file", 17 * GB + 1),
        entry("Mainline_Support/Inkling-2-Mini-UD-IQ2_XXS.gguf_file", 8 * GB + 1),
        entry("Mainline_Support/README.md", 4000),
    ]


def test_mainline_folder_repo_lists_only_the_mainline_copies(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path))

    class Resp:
        def raise_for_status(self): pass
        def json(self): return inkling_tree()

    monkeypatch.setattr(hf_quants.httpx, "get", lambda *a, **k: Resp())
    quants = hf_quants.fetch_quants(INKLING)
    assert [(q.filename, q.label) for q in quants] == [
        ("Inkling-2-Mini-UD-IQ2_XXS.gguf", "UD-IQ2_XXS"),
        ("Inkling-2-Mini-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"),
    ]
    assert quants[1].shards == (("Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file", 17 * GB + 1),)


def test_mainline_file_downloads_under_its_gguf_name(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(bootstrap, "get_model_path", lambda *_: None)
    g = next(x for x in models_catalog.MODEL_GROUPS if x.hf_repo == INKLING)
    repo_path = "Mainline_Support/Inkling-2-Mini-UD-IQ2_XXS.gguf_file"
    q = hf_quants.Quant("Inkling-2-Mini-UD-IQ2_XXS.gguf", 3 * 1048576 / 1e9, "UD-IQ2_XXS", False,
                        ((repo_path, 3 * 1048576),))
    calls, msgs = [], []
    monkeypatch.setattr(bootstrap, "_download_parallel", fake_download({repo_path: b"z" * 3 * 1048576}, calls))
    monkeypatch.setattr(bootstrap, "_verify_download_integrity", lambda *_: (True, ""))
    choice = choice_for(g, q)
    assert choice.mmproj_filename  # every Inkling quant keeps image input
    ok, res = bootstrap.download_model(choice, on_progress=msgs.append)
    assert ok, res
    models = tmp_path / "models"
    assert calls == [f"https://huggingface.co/{INKLING}/resolve/main/{repo_path}"]
    assert res == str(models / "Inkling-2-Mini-UD-IQ2_XXS.gguf")
    assert (models / "Inkling-2-Mini-UD-IQ2_XXS.gguf").stat().st_size == 3 * 1048576
    assert not list(models.glob("*.gguf_file"))
    assert "more parts" not in msgs[0]
    assert bootstrap._is_complete_download(models / "Inkling-2-Mini-UD-IQ2_XXS.gguf", choice)


def test_local_name_only_rewrites_the_mainline_suffix():
    assert hf_quants.local_name("Mainline_Support/a-Q4_K_M.gguf_file") == "a-Q4_K_M.gguf"
    assert hf_quants.local_name("BF16/a-BF16-00001-of-00002.gguf") == "a-BF16-00001-of-00002.gguf"


# ---- a repo that ships its last part once for every quant (ISTA's Qwen 4 n-gram table)

ISTA = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"


def test_listing_fills_the_last_part_from_the_shared_file():
    shared = hf_quants.SHARED_LAST_SHARD[ISTA]
    tree = [entry("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13 * GB),
            entry("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16 * GB),
            entry(shared.hf_filename, shared.size_bytes),
            entry("ngram/Qwen4-35B-A3B-ngram-BF16.gguf", 41 * GB),
            entry("mmproj-Qwen4-35B-A3B-BF16.gguf", GB)]
    quants = {q.label: q for q in hf_quants._split_quants(tree, shared)}
    assert sorted(quants) == ["IQ2_S", "IQ3_S"]
    assert quants["IQ2_S"].shards == (("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13 * GB),
                                      (shared.hf_filename, shared.size_bytes))
    # Without the shared file a half split is still not a model.
    assert hf_quants._split_quants(tree) == []
    # The table itself is never a quant row, and the stored copy is never a model.
    assert all(hf_quants._quant_from_entry(e) is None for e in tree if "ngram" in e["path"])


def test_shared_part_downloads_once_and_links_beside_each_quant(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(bootstrap, "get_model_path", lambda *_: None)
    ngram = b"n" * 3 * 1048576
    import hashlib
    shared = hf_quants.SharedShard("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", "ngram-Qwen4-35B-A3B-Q8_0.gguf",
                                   len(ngram), hashlib.sha256(ngram).hexdigest())
    monkeypatch.setitem(hf_quants.SHARED_LAST_SHARD, ISTA, shared)
    g = models_catalog.group_by_key("qwen-4-35b-a3b-ista")
    data = {shared.hf_filename: ngram}
    for size_label in ("IQ3_S", "IQ4_XS"):
        data[f"Qwen4-35B-A3B-GSQ-RCO-{size_label}-00001-of-00002.gguf"] = b"w" * 2 * 1048576
    calls = []

    def download(url, dest, **kw):
        path = url.split("/resolve/", 1)[1].split("/", 1)[1]
        calls.append(path)
        dest.write_bytes(data[path])
    monkeypatch.setattr(bootstrap, "_download_parallel", download)
    monkeypatch.setattr(bootstrap, "_verify_download_integrity", lambda *_: (True, ""))
    models = tmp_path / "models"
    for size_label in ("IQ3_S", "IQ4_XS"):
        first = f"Qwen4-35B-A3B-GSQ-RCO-{size_label}-00001-of-00002.gguf"
        q = hf_quants.Quant(first, 0, size_label, False, ((first, 2 * 1048576), (shared.hf_filename, len(ngram))))
        ok, res = bootstrap.download_model(choice_for(g, q))
        assert ok, res
        second = models / f"Qwen4-35B-A3B-GSQ-RCO-{size_label}-00002-of-00002.gguf"
        assert second.read_bytes() == ngram
        assert second.stat().st_ino == (models / shared.filename).stat().st_ino   # one copy on disk
        assert split_gguf.split_complete(models / first)
    assert calls.count(shared.hf_filename) == 1
    assert sorted(model_files(models)) == ["Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
                                           "Qwen4-35B-A3B-GSQ-RCO-IQ4_XS-00001-of-00002.gguf"]


def test_a_shared_part_that_fails_its_checksum_is_deleted(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(bootstrap, "get_model_path", lambda *_: None)
    shared = hf_quants.SharedShard("ngram/t.gguf", "ngram-t.gguf", 4, "0" * 64)
    monkeypatch.setitem(hf_quants.SHARED_LAST_SHARD, ISTA, shared)
    monkeypatch.setattr(bootstrap, "_download_parallel", lambda url, dest, **kw: dest.write_bytes(b"abcd"))
    g = models_catalog.group_by_key("qwen-4-35b-a3b-ista")
    first = "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"   # not curated: the listing's shards apply
    q = hf_quants.Quant(first, 0, "IQ3_S", False, ((first, 4), (shared.hf_filename, 4)))
    ok, res = bootstrap.download_model(choice_for(g, q))
    assert not ok and "checksum" in res
    assert not (tmp_path / "models" / "ngram-t.gguf").exists()
