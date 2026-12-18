"""Model files on this Mac that LocalCode did not download (copied in, older downloads, other apps)
are listed in /models from their own headers and load like any downloaded model."""
import struct
import threading
from pathlib import Path

import pytest

from localcode import hf_community, local_models, model_files
from localcode.ui import supervisor
from test_community_models import _kv_str, _kv_u32, _s, _tensor

TOOLS = "{% if tools %}{{ tool_call }}{% endif %}"


def write_gguf(path: Path, arch="qwen35", name="Loyal 6GB", template=TOOLS, type_id=12, extra=(), n_tensors=None,
               general_type=None, pad=8192):
    kvs = [_kv_str("general.architecture", arch), _kv_u32(f"{arch}.block_count", 2),
           _kv_u32(f"{arch}.context_length", 32768), _kv_u32(f"{arch}.embedding_length", 64)]
    if name is not None:
        kvs.append(_kv_str("general.name", name))
    if template is not None:
        kvs.append(_kv_str("tokenizer.chat_template", template))
    if general_type:
        kvs.append(_kv_str("general.type", general_type))
    kvs += list(extra)
    tensors = [("blk.0.attn_q.weight", (64, 64), type_id, 0), ("output_norm.weight", (64,), 0, 4096)]
    if n_tensors == 0:
        tensors = []
    body = b"".join(kvs) + b"".join(_tensor(*t) for t in tensors)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + body + bytes(pad))
    return path


def write_projector(path: Path, width=64):
    kvs = [_kv_str("general.architecture", "clip"), _kv_str("general.type", "mmproj"),
           _kv_u32("clip.vision.projection_dim", width)]
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs) + bytes(4096))
    return path


@pytest.fixture
def sup(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path / "lc"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(model_files, "search_roots", lambda d: [models, tmp_path / "lmstudio"])
    monkeypatch.setattr(supervisor, "fetch_quants", lambda *a, **k: pytest.fail("network used for a local file"))
    monkeypatch.setattr(hf_community, "repo_meta", lambda *a, **k: pytest.fail("network used for a local file"))
    hf_community._groups.clear()
    s = supervisor.Supervisor.__new__(supervisor.Supervisor)
    s.models_dir = models
    s.current = None
    s.ram_gb = 64
    s.bandwidth = 150
    s.state = {"state": "idle", "pct": None}
    s.active = {}
    s.download = {}
    s.lock = threading.Lock()
    s.cancel = threading.Event()
    s.proc = None
    s._rec_repo = lambda: None
    yield s
    hf_community._groups.clear()


def _local(sup):
    return [g for g in sup.catalog()["groups"] if g.get("local")]


def test_unknown_local_file_is_listed_as_an_installed_community_model(sup):
    write_gguf(sup.models_dir / "loyal-6gb.gguf")
    row, = _local(sup)
    assert row["key"] == "file:loyal-6gb.gguf"
    assert row["display_name"] == "Loyal 6GB" and row["maker"] == "On this Mac"
    assert row["section"] == "community" and row["community"] and row["installed_count"] == 1
    assert row["architecture"] == "qwen35" and row["context_length"] == 32768 and row["tools"] is True
    assert "unsupported" not in row and row["vision"] == "none"


def test_quants_gives_one_downloaded_row_and_select_loads_it(sup, monkeypatch):
    write_gguf(sup.models_dir / "loyal-6gb.gguf")
    sup.catalog()
    out = sup.quants("file:loyal-6gb.gguf")
    q, = out["quants"]
    assert q["filename"] == "loyal-6gb.gguf" and q["downloaded"] and q["label"] == "Q4_K"
    assert out["listing"] is False and out["local"] and "unsupported" not in q
    started = []

    def worker(g, filename, alias):
        started.append((g.key, filename, alias))
        sup.lock.release()
    monkeypatch.setattr(sup, "_select_worker", worker)
    monkeypatch.setattr(supervisor.threading, "Thread", lambda target, args, daemon, kwargs=None: type(
        "T", (), {"start": lambda self: target(*args, **(kwargs or {}))})())
    res = sup.select("file:loyal-6gb.gguf", "loyal-6gb.gguf")
    assert res == {"ok": True, "model": "loyal-6gb", "state": "loading"}
    assert started == [("file:loyal-6gb.gguf", "loyal-6gb.gguf", "loyal-6gb")]
    assert "error" in sup.select("file:loyal-6gb.gguf", "other.gguf")


def test_a_file_in_another_apps_folder_is_linked_in_without_a_download(sup, monkeypatch):
    other = sup.models_dir.parent / "lmstudio" / "LoyalAI" / "loyal-6gb"
    other.mkdir(parents=True)
    write_gguf(other / "loyal-6gb.gguf")
    write_projector(other / "mmproj-model-f16.gguf")
    row, = _local(sup)
    assert row["vision"] == "ready"
    monkeypatch.setattr(sup, "_select_worker", lambda g, f, a: sup.lock.release())
    assert sup.select(row["key"], "loyal-6gb.gguf")["ok"]
    linked = sup.models_dir / "loyal-6gb.gguf"
    assert linked.is_symlink()
    from localcode.ui.server_cmd import mmproj_for
    assert mmproj_for(str(linked)) == other / "mmproj-model-f16.gguf"


def test_shards_are_one_entry(sup):
    for i in (1, 2, 3):
        write_gguf(sup.models_dir / f"Big-Model-Q4_K_M-0000{i}-of-00003.gguf", name=None)
    row, = _local(sup)
    assert row["key"] == "file:Big-Model-Q4_K_M-00001-of-00003.gguf"
    assert row["display_name"] == "Big-Model"
    q, = sup.quants(row["key"])["quants"]
    assert q["label"] == "Q4_K_M" and q["downloaded"]


def test_sidecars_and_partials_are_not_models(sup):
    for name in ("mmproj-x-F16.gguf", "mtp-x-Q8_0.gguf", "dflash-x-Q8_0.gguf", "dspark-x-Q8_0.gguf",
                 "ngram-x.gguf", "x-Q4_K_M.gguf.part", "x-Q4_K_M.gguf.download"):
        write_gguf(sup.models_dir / name)
    write_gguf(sup.models_dir / "lone-Q4_K_M-00002-of-00002.gguf")
    write_projector(sup.models_dir / "projector.gguf")      # a header that says it is not a model
    (sup.models_dir / "garbage.gguf").write_bytes(b"not a gguf" * 100)
    assert _local(sup) == []


def test_unsupported_architecture_is_listed_with_the_reason(sup):
    write_gguf(sup.models_dir / "odd-arch.gguf", arch="notarealarch", name="Odd")
    row, = _local(sup)
    assert "notarealarch" in row["unsupported"] and "not supported" in row["unsupported"]
    q, = sup.quants(row["key"])["quants"]
    assert q["unsupported"] == row["unsupported"]
    assert sup.select(row["key"], "odd-arch.gguf") == {"error": row["unsupported"]}


def test_weights_without_a_metal_kernel_are_marked(sup):
    write_gguf(sup.models_dir / "cpu-only.gguf", type_id=15)   # Q8_K: no Metal matmul
    row, = _local(sup)
    assert "CPU" in row["unsupported"] and "Q8_K" in row["unsupported"]


def test_odd_general_name_falls_back_to_the_file_stem(sup):
    write_gguf(sup.models_dir / "my_finetune-v2-Q5_K_M.gguf", name="Models")
    row, = _local(sup)
    assert row["display_name"] == "my finetune-v2"


def test_registered_community_and_catalog_files_are_unchanged(sup, monkeypatch):
    meta = {"sha": "a" * 40, "gguf": {"architecture": "llama", "chat_template": TOOLS}, "cardData": {"license": "mit"}}
    monkeypatch.setattr(hf_community, "repo_meta", lambda repo, refresh=False: meta)
    monkeypatch.setattr(hf_community, "_tree", lambda repo, rev: [])
    g = hf_community.group("hf:someone/Tiny-Coder-GGUF")
    hf_community.remember(g, "Tiny-Coder-Q4_K_M.gguf")
    write_gguf(sup.models_dir / "Tiny-Coder-Q4_K_M.gguf", arch="llama")
    catalog = supervisor.MODEL_GROUPS[0]
    stem = catalog.hf_repo.rsplit("/", 1)[-1].removesuffix("-GGUF")
    write_gguf(sup.models_dir / f"{stem}-Q4_K_M.gguf")
    groups = sup.catalog()["groups"]
    assert not [g for g in groups if g.get("local")]
    tiny = next(g for g in groups if g["key"] == "hf:someone/Tiny-Coder-GGUF")
    assert tiny["installed_count"] == 1 and tiny["hf_repo"] == "someone/Tiny-Coder-GGUF"
    assert next(g for g in groups if g["key"] == catalog.key)["installed_count"] == 1


def test_projector_needs_to_obviously_belong(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    a = write_gguf(shared / "alpha-Q4_K_M.gguf")
    write_gguf(shared / "beta-Q4_K_M.gguf")
    write_projector(shared / "mmproj-F16.gguf")
    assert local_models.projector_for(a) is None          # two models, one anonymous projector
    named = write_projector(shared / "mmproj-alpha-f16.gguf")
    assert local_models.projector_for(a) == named
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    c = write_gguf(wrong / "gamma.gguf")
    write_projector(wrong / "mmproj-gamma-f16.gguf", width=128)   # projects to another width
    assert local_models.projector_for(c) is None


def test_named_projector_cannot_match_a_variant_by_substring(tmp_path):
    variant = write_gguf(tmp_path / "Alpha-Variant-Q4_K_M.gguf")
    write_projector(tmp_path / "mmproj-Alpha-f16.gguf")
    assert local_models.projector_for(variant) is None


def test_catalog_prefixes_do_not_claim_unregistered_variants():
    from localcode.models_catalog import CHOICES, MODEL_GROUPS, by_filename, group_for_filename
    for choice in CHOICES:
        assert group_for_filename(choice.filename).hf_repo == choice.hf_repo
    for group in MODEL_GROUPS:
        stem = group.hf_repo.rsplit("/", 1)[-1].removesuffix("-GGUF")
        filename = f"{stem}-Variant-UD-Q4_K_XL-00001-of-00002.gguf"
        assert group_for_filename(filename) is None
        assert by_filename(filename) is None
