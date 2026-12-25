"""Regression tests for the catalog / fit / download fixes of 0.5.50 (one or more per fix)."""
from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from localcode import bootstrap, hf_community, hf_quants, model_files, models_catalog, placement
from localcode.models_catalog import CHOICES, by_key, choice_for_quant, group_by_key

GB = 1_000_000_000


# ---------------------------------------------------------------- 1 + 4: pins follow the exact file

@pytest.mark.parametrize("key", [c.key for c in CHOICES
                                 if sum(o.hf_repo == c.hf_repo for o in CHOICES) > 1])
def test_every_curated_quant_keeps_its_own_pins(key):
    """Not only the first entry of a repo: gemma-12b-bf16, qwen-q8, qwen38-q8, qwen4-q2, ... keep
    their sha256, exact size and revision when minted from the picker."""
    c = by_key(key)
    g = next(g for g in models_catalog.MODEL_GROUPS if g.hf_repo == c.hf_repo)
    minted = choice_for_quant(g, c.filename, 0.0)
    assert (minted.sha256, minted.size_bytes, minted.revision) == (c.sha256, c.size_bytes, c.revision)
    assert minted.size_gb == pytest.approx(c.size_bytes / 1e9, abs=1e-3)


def test_pinned_shards_win_over_a_main_listing_that_moved():
    c = by_key("qwen4-q2")
    g = group_by_key("qwen-4-35b-a3b")
    moved = tuple((path, n + 1234) for path, n in c.shards)      # main re-uploaded since the pin
    minted = choice_for_quant(g, c.filename, 99.0, moved)
    assert minted.shards == c.shards and minted.revision == c.revision


def test_an_uncurated_quant_keeps_the_listing(monkeypatch):
    g = group_by_key("gemma-4-12b")
    minted = choice_for_quant(g, "gemma-4-12b-it-Q6_K.gguf", 9.9)
    assert minted.sha256 is None and minted.size_bytes is None and minted.size_gb == 9.9


def test_community_listing_is_read_at_the_pinned_commit(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path))
    sha = "b" * 40
    repo = "someone/Pinned-GGUF"
    g = models_catalog.ModelGroup(key=hf_community.KEY_PREFIX + repo, display_name="Pinned", maker="someone",
                                  hf_repo=repo, family="community", architecture="llama", license="mit",
                                  notes="", revision=sha, community=True)
    monkeypatch.setitem(hf_community._groups, g.key, g)
    seen = []

    def get(url, **kw):
        seen.append(url)
        return httpx.Response(200, json=[{"path": "Pinned-Q4_K_M.gguf", "size": 5 * GB}],
                              request=httpx.Request("GET", url))
    monkeypatch.setattr(hf_quants.httpx, "get", get)
    quants = hf_quants.fetch_quants(repo)
    assert [q.filename for q in quants] == ["Pinned-Q4_K_M.gguf"]
    assert seen and f"/tree/{sha}?" in seen[0]
    # The pinned listing never changes, so the cache answers without the network from now on.
    monkeypatch.setattr(hf_quants.httpx, "get", lambda *a, **k: pytest.fail("pinned listing refetched"))
    assert hf_quants.fetch_quants(repo) == quants
    assert hf_quants._read_cache(repo)[0] == quants
    # Catalog repos still list main.
    assert hf_quants.pinned_revision("unsloth/gemma-4-12b-it-GGUF") == "main"


# ---------------------------------------------------------------- 3: completeness and catalog sizes

def test_catalog_size_gb_is_decimal_gb_of_size_bytes():
    # Rounding to 0.1 GB is fine; GiB (7% low: qwen 10.7 for 11.52e9 bytes) is not.
    for c in CHOICES:
        if c.size_bytes:
            assert c.size_gb == pytest.approx(c.size_bytes / 1e9, abs=0.06), c.key


def _entry(data: bytes, pin_sha: bool = True):
    return SimpleNamespace(size_gb=len(data) / 1e9, size_bytes=len(data), shards=(),
                           sha256=hashlib.sha256(data).hexdigest() if pin_sha else None)


def test_exact_size_is_required_when_known(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path / "home"))
    data = b"x" * 2_000_000
    entry = _entry(data, pin_sha=False)
    f = tmp_path / "m.gguf"
    f.write_bytes(data[:-1984])           # within the old 3% tolerance: a stale re-upload
    assert not bootstrap._is_complete_download(f, entry)
    f.write_bytes(data)
    assert bootstrap._is_complete_download(f, entry)


def test_pinned_sha_is_checked_once_per_file(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path / "home"))
    data = b"y" * 2_000_000
    entry = _entry(data)
    f = tmp_path / "m.gguf"
    f.write_bytes(b"z" * len(data))       # same size, other bytes
    assert not bootstrap._is_complete_download(f, entry)
    f.write_bytes(data)
    calls = []
    real = bootstrap._sha256_file
    monkeypatch.setattr(bootstrap, "_sha256_file", lambda p: calls.append(p) or real(p))
    assert bootstrap._is_complete_download(f, entry)
    assert bootstrap._is_complete_download(f, entry)
    assert len(calls) == 1, "the answer is remembered for this path, size and mtime"
    os.utime(f, ns=(1, 1))
    assert bootstrap._is_complete_download(f, entry) and len(calls) == 2


def test_find_model_skips_a_same_named_file_of_the_wrong_size(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(model_files, "search_roots", lambda d: [d, tmp_path / "lmstudio", tmp_path / "hf"])
    models = tmp_path / "models"
    for folder, size in (("models", 10), ("lmstudio", 11), ("hf", 12)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.gguf").write_bytes(b"a" * size)
    assert model_files.find_model("a.gguf", models) == models / "a.gguf"
    assert model_files.find_model("a.gguf", models, size_bytes=12) == tmp_path / "hf" / "a.gguf"
    assert model_files.find_model("a.gguf", models, size_bytes=13) is None


def test_find_model_uses_the_catalog_pin(tmp_path, monkeypatch):
    c = by_key("gemma-12b")
    monkeypatch.setattr(model_files, "search_roots", lambda d: [d])
    (tmp_path / c.filename).write_bytes(b"stale")
    assert model_files.find_model(c.filename, tmp_path) is None


# ---------------------------------------------------------------- 6: every shard's header, range reads

TOOLS = "{% for t in tools %}{{ t }}{% endfor %}<tool_call>"


def _gguf(tensors, arch: str | None = "llama", template: str | None = None) -> bytes:
    def s(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw
    kvs, n_kv = b"", 0
    if arch:
        kvs += s("general.architecture") + struct.pack("<I", 8) + s(arch)
        n_kv += 1
    if template is not None:
        kvs += s("tokenizer.chat_template") + struct.pack("<I", 8) + s(template)
        n_kv += 1
    infos = b""
    for i, (name, type_id) in enumerate(tensors):
        infos += s(name) + struct.pack("<I", 2) + struct.pack("<QQ", 32, 32) + struct.pack("<I", type_id) + struct.pack("<Q", i * 4096)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), n_kv) + kvs + infos
    head += b"\0" * (-len(head) % 32)
    return head + b"\0" * (4096 * len(tensors))


def test_check_file_reads_every_shard_of_a_split(monkeypatch):
    monkeypatch.setattr(hf_community, "support", lambda: {"archs": frozenset({"llama"}),
                                                          "types": {0: "F32", 1: "F16", 99: "TQ9"},
                                                          "metal": frozenset({"F32", "F16"})})
    files = {"M-Q4-00001-of-00002.gguf": _gguf([("a.weight", 1)], template=TOOLS),
             "M-Q4-00002-of-00002.gguf": _gguf([("b.weight", 99)], arch=None)}
    asked = []

    def fake(url):
        name = url.rsplit("/", 1)[-1]
        asked.append(name)
        return SimpleNamespace(close=lambda: None), lambda a, b: files[name][a:b]
    monkeypatch.setattr(hf_community, "_range_fetch", fake)
    v = hf_community.check_file("o/r", "main", "M-Q4-00001-of-00002.gguf", len(files["M-Q4-00001-of-00002.gguf"]))
    assert asked == list(files)
    assert v["arch"] == "llama" and v["cpu_types"] == ["TQ9"], "shard 2's CPU-only weights are seen"


@pytest.mark.parametrize("template, ok", [(TOOLS, True), ("{{ messages }}", False), (None, False)])
def test_check_file_reads_the_files_own_template(monkeypatch, template, ok):
    """Hugging Face's metadata can omit the template; the file's own decides tool calling."""
    monkeypatch.setattr(hf_community, "support", lambda: {"archs": frozenset({"llama"}), "types": {1: "F16"},
                                                          "metal": frozenset({"F16"})})
    data = _gguf([("a.weight", 1)], template=template)
    monkeypatch.setattr(hf_community, "_range_fetch",
                        lambda url: (SimpleNamespace(close=lambda: None), lambda a, b: data[a:b]))
    v = hf_community.check_file("o/r", "main", "M-Q4.gguf", len(data))
    assert v["ok"] is ok and (ok or "tool calling" in v["reason"])


def test_range_fetch_stops_reading_when_a_server_ignores_range(monkeypatch):
    sent = []

    def body():
        for i in range(1000):          # 1000 x 64 KiB = 64 MiB if read to the end
            sent.append(i)
            yield bytes([i % 256]) * 65536

    def handler(request):
        return httpx.Response(200, content=body())
    real = httpx.Client
    monkeypatch.setattr(hf_community.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    client, fetch = hf_community._range_fetch("https://example.invalid/f.gguf")
    try:
        got = fetch(65536, 65536 + 10)
    finally:
        client.close()
    assert got == bytes([1]) * 10
    assert len(sent) < 10


# ---------------------------------------------------------------- 7, 8, 9, 10

def test_import_text_says_servers_are_switched_on():
    from localcode import importer
    assert "disabled" not in importer.IMPORT_HELP and "switched on" in importer.IMPORT_HELP


@pytest.mark.parametrize("name,label", [("gpt-oss-20b-MXFP4.gguf", "MXFP4"),
                                        ("Qwen3-30B-A3B-MXFP4_MOE.gguf", "MXFP4_MOE"),
                                        ("Model-UD-NVFP4.gguf", "UD-NVFP4")])
def test_microscaling_quants_are_listed(name, label):
    assert hf_quants._parse_label(name) == label
    assert hf_quants._quant_from_entry({"path": name, "size": 5 * GB}).label == label
    assert models_catalog._quant_label(name) == label


def test_q5_kv_bytes_match_ggml_blocks():
    from localcode.model_config import KV_DTYPE_BYTES
    assert KV_DTYPE_BYTES["q5_0"] == 22 / 32 and KV_DTYPE_BYTES["q5_1"] == 24 / 32


def test_home_is_never_a_project_root_through_the_global_state_dir(tmp_path, monkeypatch):
    from localcode import paths
    home = tmp_path / "home"
    (home / ".localcode").mkdir(parents=True)
    work = home / "notes" / "draft"
    work.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(paths, "GLOBAL_STATE_DIR", home / ".localcode")
    monkeypatch.delenv("LOCALCODE_HOME", raising=False)
    assert paths.find_project_root(work) == work.resolve()
    (home / "notes" / ".localcode").mkdir()     # a real per-project dir still counts
    assert paths.find_project_root(work) == (home / "notes").resolve()
    (home / ".git").mkdir()                     # other markers at $HOME are unchanged
    assert paths.find_project_root(home / "notes") == (home / "notes").resolve()


# ---------------------------------------------------------------- 11, 12: placement

def _split_on_disk(tmp_path, sizes):
    from tests.test_placement import write_gguf
    names = [f"Qwen4-35B-A3B-X-0000{i}-of-0000{len(sizes)}.gguf" for i in range(1, len(sizes) + 1)]
    for name, n in zip(names, sizes):
        write_gguf(tmp_path / name, [(f"blk.0.ffn_up_exps.{name}", n)])
    return tmp_path / names[0]


def test_layout_cache_sees_a_later_shard_change(tmp_path):
    first = _split_on_disk(tmp_path, [1 << 20, 1 << 20])
    before = placement.layout_for_file(first)
    st = first.stat()
    from tests.test_placement import write_gguf
    write_gguf(first.with_name(first.name.replace("00001", "00002")), [("blk.0.ffn_up_exps.y", 3 << 20)])
    os.utime(first, ns=(st.st_atime_ns, st.st_mtime_ns))       # first shard untouched
    after = placement.layout_for_file(first)
    assert after.total > before.total


def test_only_the_drafter_tipping_it_over_drops_the_drafter_not_the_gpu(monkeypatch):
    monkeypatch.setenv("LOCALCODE_RAM_GB", "32")
    name = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    per = int(17.0 * GB * 0.8 / 40)
    lay = placement.Layout(total=int(17.0 * GB), lazy=0, experts=(per,) * 40, exact=True)
    # 17.0 + 0.9 + 4.5 = 22.4 GB fits 32 GB's 22.9 GB room; with a 2 GB drafter it would not.
    p = placement.plan(lay, 32, name, extras_gb=0.9, drafter_gb=2.0)
    assert p.where == "gpu" and p.drafter is False and p.n_cpu_moe == 0
    assert placement.plan(lay, 32, name, extras_gb=0.9).drafter is True


# ---------------------------------------------------------------- extra: dangling shard links

def test_link_split_replaces_a_dangling_link_and_keeps_good_ones(tmp_path):
    from localcode import split_gguf
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    names = split_gguf.shard_names("M-00001-of-00003.gguf")
    for n in names:
        (src / n).write_bytes(b"w")
    (src / names[0]).write_bytes(b"real file")
    (dst / names[0]).hardlink_to(src / names[0])  # same shard, already imported
    (dst / names[1]).symlink_to(tmp_path / "moved-away")       # dangling: replaced
    other = tmp_path / "other"
    other.hardlink_to(src / names[2])
    (dst / names[2]).symlink_to(other)                         # working link: kept
    split_gguf.link_split(src / names[0], dst)
    assert (dst / names[0]).read_bytes() == b"real file" and not (dst / names[0]).is_symlink()
    assert (dst / names[1]).resolve() == (src / names[1]).resolve()
    assert (dst / names[2]).resolve() == other.resolve()


def test_server_command_leaves_the_drafter_out_when_the_plan_drops_it():
    from localcode.ui.server_cmd import _without_drafter
    cmd = ["llama-server", "-m", "x.gguf", "--model-draft", "d.gguf", "--spec-type", "dflash",
           "--spec-draft-n-max", "7", "--spec-ngram-mod-n-max", "7", "--ctx-size", "8192"]
    assert _without_drafter(cmd) == ["llama-server", "-m", "x.gguf", "--ctx-size", "8192"]


def test_qwen38_q4_revision_and_previous_install(tmp_path, monkeypatch):
    choice = by_key("qwen38")
    assert choice.revision == "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"
    assert choice.size_bytes == 17659407264
    assert choice.sha256 == "2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211"
    old = "3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e"
    assert models_catalog.PREVIOUS_INSTALLS[(choice.sha256, 17559178144)] == old
    path = tmp_path / choice.filename
    path.write_bytes(b"previous")
    monkeypatch.setitem(models_catalog.PREVIOUS_INSTALLS, (choice.sha256, 8), hashlib.sha256(b"previous").hexdigest())
    assert bootstrap._is_complete_download(path, choice)
    assert not bootstrap._is_complete_download(path, by_key("qwen38-q8"))
    path.write_bytes(b"tampered")
    assert not bootstrap._is_complete_download(path, choice)


def test_a_longer_weight_type_is_not_read_as_a_known_one():
    """PTQ1_S (Pack of Pups) read as Q1_S, another weight format."""
    assert hf_quants._parse_label("pack-of-pups-PTQ1_S.gguf") == "PTQ1_S"
    assert hf_quants._parse_label("model-XYZQ4_0.gguf") is None
    assert hf_quants._parse_label("model-UD-IQ2_M.gguf") == "UD-IQ2_M"
    assert hf_quants._parse_label("model.Q8_0.gguf") == "Q8_0"


def test_opening_the_picker_relists_a_repo_whose_commit_moved(tmp_path, monkeypatch):
    """A listing of `main` is reused only while the repo's commit is unchanged: sizes uploaded since
    (a new model's smaller quants) show the next time the picker opens, not a day later."""
    from localcode import hf_quants
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path))
    repo = "unsloth/new-model-GGUF"
    listings = [[{"type": "file", "path": "m-UD-Q4_K_XL.gguf", "size": 20_000_000_000}],
                [{"type": "file", "path": "m-UD-IQ2_XXS.gguf", "size": 9_000_000_000},
                 {"type": "file", "path": "m-UD-Q4_K_XL.gguf", "size": 20_000_000_000}]]
    sha = {"now": "a" * 40}
    calls = []

    class R:
        def __init__(self, body): self.body = body
        def raise_for_status(self): pass
        def json(self): return self.body

    def get(url, **kw):
        calls.append(url)
        return R({"sha": sha["now"]}) if "/tree/" not in url else R(listings[min(len([c for c in calls if "/tree/" in c]) - 1, 1)])
    monkeypatch.setattr(hf_quants.httpx, "get", get)
    assert [q.label for q in hf_quants.fetch_quants(repo, revalidate=True)] == ["UD-Q4_K_XL"]
    trees = len([c for c in calls if "/tree/" in c])
    assert [q.label for q in hf_quants.fetch_quants(repo, revalidate=True)] == ["UD-Q4_K_XL"]
    assert len([c for c in calls if "/tree/" in c]) == trees, "an unchanged commit reuses the listing"
    sha["now"] = "b" * 40
    assert [q.label for q in hf_quants.fetch_quants(repo, revalidate=True)] == ["UD-IQ2_XXS", "UD-Q4_K_XL"]


def test_a_size_uploaded_after_the_pin_downloads_from_the_listed_commit(tmp_path, monkeypatch):
    """The picker lists `main`; a size the curated pin predates must not be fetched at that pin (404)."""
    import json
    from localcode import hf_quants
    from localcode.models_catalog import CHOICES, MODEL_GROUPS, choice_for_quant
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path))
    g = next(g for g in MODEL_GROUPS if g.revision != "main" and not getattr(g, "community", False))
    curated = next(c for c in CHOICES if c.hf_repo == g.hf_repo)
    path = hf_quants._cache_path(g.hf_repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"header_labels": 4, "hashes": 1, "fetched_at": 1.0, "quants": [], "sha": "c" * 40}))
    browsed = choice_for_quant(g, "brand-new-UD-IQ2_XXS.gguf", 9.0, sha256="d" * 64)
    assert browsed.revision == "c" * 40 and browsed.sha256 == "d" * 64
    assert choice_for_quant(g, curated.filename, 0.0).revision == curated.revision
