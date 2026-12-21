"""Community repos: each quant gets its own projector and draft head, the way llama.cpp's -hf picks them
(find_best_sibling), and draft heads only from the model's own repo for architectures we draft with."""
import pytest

from localcode import hf_community, hf_quants, models_catalog
from localcode.hf_quants import best_sibling, is_mmproj, is_sidecar_name, quant_bits

TOOLS = "{% if tools %}{{ tool_call }}{% endif %}"
SHA = "b" * 64


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path / "lc"))
    hf_community._groups.clear()
    hf_community._meta.clear()
    yield tmp_path
    hf_community._groups.clear()
    hf_community._meta.clear()


def _meta(arch="llama"):
    return {"sha": "a" * 40, "gguf": {"architecture": arch, "chat_template": TOOLS}, "cardData": {"license": "mit"}}


def _entry(path, size=100_000_000, sha=SHA):
    return {"path": path, "size": 1234, "lfs": {"oid": sha, "size": size}}


def _group(monkeypatch, entries, arch="llama", repo="someone/Tiny-Coder-GGUF"):
    monkeypatch.setattr(hf_community, "repo_meta", lambda r, refresh=False: _meta(arch))
    monkeypatch.setattr(hf_community, "_tree", lambda r, rev: entries)
    return hf_community.group("hf:" + repo)


# ---------------------------------------------------------------- the sibling rule

def test_quant_bits_reads_the_trailing_tag():
    assert quant_bits("x-Q4_K_M.gguf") == 4
    assert quant_bits("sub/x-UD-Q4_K_XL-00001-of-00003.gguf") == 4
    assert quant_bits("mmproj-BF16.gguf") == 16
    assert quant_bits("Foo-GGUF-mmproj.gguf") == 0


def test_nearest_bits_gives_a_4_bit_model_the_8_bit_projector():
    names = ["mmproj-F16.gguf", "mmproj-BF16.gguf", "mmproj-Q8_0.gguf", "m-Q4_K_M.gguf"]
    assert best_sibling(names, "m-Q4_K_M.gguf", is_mmproj) == "mmproj-Q8_0.gguf"
    assert best_sibling(names, "m-Q8_0.gguf", is_mmproj) == "mmproj-Q8_0.gguf"
    # 16-bit weights get a 16-bit projector, F16 before BF16 at a tie.
    assert best_sibling(names, "m-BF16.gguf", is_mmproj) == "mmproj-F16.gguf"


def test_own_folder_beats_the_root_and_other_quants_folders_never_qualify():
    names = ["mmproj-Q8_0.gguf", "Q4_K_M/mmproj-F16.gguf", "Q8_0/mmproj-Q8_0.gguf"]
    assert best_sibling(names, "Q4_K_M/m-Q4_K_M-00001-of-00002.gguf", is_mmproj) == "Q4_K_M/mmproj-F16.gguf"
    assert best_sibling(names, "Q5_K_M/m-Q5_K_M.gguf", is_mmproj) == "mmproj-Q8_0.gguf"
    assert best_sibling(["Q8_0/mmproj-Q8_0.gguf"], "m-Q4_K_M.gguf", is_mmproj) is None


def test_exact_tag_beats_nearer_bits():
    heads = ["mtp-m-Q4_K_M.gguf", "mtp-m-Q4_0.gguf"]
    assert best_sibling(heads, "m-Q4_0.gguf", lambda p: True, "Q4_0") == "mtp-m-Q4_0.gguf"
    assert best_sibling(heads, "m-Q4_K_M.gguf", lambda p: True, "Q4_K_M") == "mtp-m-Q4_K_M.gguf"


def test_mmproj_anywhere_in_the_name_and_eagle3_heads_are_sidecars():
    assert is_mmproj("PaddleOCR-VL-1.6-GGUF-mmproj.gguf")
    for name in ("Foo-mmproj-F16.gguf", "eagle3-Foo-Q4_K_M.gguf", "dflash-Foo-Q8_0.gguf", "mtp-Foo-Q8_0.gguf"):
        assert is_sidecar_name(name)
        assert hf_quants._quant_from_entry({"path": name, "size": 10}) is None
    assert not is_sidecar_name("Foo-Q4_K_M.gguf")
    shards = [{"path": f"eagle3-Foo-Q4_K_M-0000{i}-of-00002.gguf", "size": 5} for i in (1, 2)]
    assert hf_quants._split_quants(shards) == []


# ---------------------------------------------------------------- per-quant projector

ENTRIES = [_entry("Tiny-Coder-Q4_K_M.gguf", 4_000_000_000), _entry("Tiny-Coder-BF16.gguf", 16_000_000_000),
           _entry("mmproj-F16.gguf", 800_000_000), _entry("mmproj-Q8_0.gguf", 450_000_000)]


def test_each_quant_downloads_and_loads_its_own_projector(home, monkeypatch):
    g = _group(monkeypatch, ENTRIES)
    q4 = models_catalog.choice_for_quant(g, "Tiny-Coder-Q4_K_M.gguf", 4.0)
    bf16 = models_catalog.choice_for_quant(g, "Tiny-Coder-BF16.gguf", 16.0)
    assert q4.mmproj_hf_filename == "mmproj-Q8_0.gguf" and q4.mmproj_size_gb == 0.45
    assert bf16.mmproj_hf_filename == "mmproj-F16.gguf" and bf16.mmproj_size_gb == 0.8
    assert q4.mmproj_filename.startswith("mmproj-community-") and q4.mmproj_filename != bf16.mmproj_filename
    # A projector an earlier release fetched (F16 for every quant) keeps image support working.
    assert bf16.mmproj_filename in q4.mmproj_previous
    # The group's own default is the 4-bit pick.
    assert g.mmproj_hf_filename == "mmproj-Q8_0.gguf"


def test_projector_in_a_quant_folder(home, monkeypatch):
    entries = [_entry("Q4_K_M/Tiny-Coder-Q4_K_M-00001-of-00002.gguf"), _entry("Q4_K_M/mmproj-Tiny-F16.gguf", 900_000_000),
               _entry("mmproj-Q8_0.gguf", 450_000_000)]
    g = _group(monkeypatch, entries)
    shards = (("Q4_K_M/Tiny-Coder-Q4_K_M-00001-of-00002.gguf", 1), ("Q4_K_M/Tiny-Coder-Q4_K_M-00002-of-00002.gguf", 1))
    c = models_catalog.choice_for_quant(g, "Tiny-Coder-Q4_K_M-00001-of-00002.gguf", 4.0, shards)
    assert c.mmproj_hf_filename == "Q4_K_M/mmproj-Tiny-F16.gguf"
    assert "/" not in c.mmproj_filename


def test_sidecars_survive_offline(home, monkeypatch):
    g = _group(monkeypatch, ENTRIES)
    hf_community.remember(g, "Tiny-Coder-BF16.gguf")
    hf_community._groups.clear()
    monkeypatch.setattr(hf_community, "_tree", lambda *a: pytest.fail("network used offline"))
    monkeypatch.setattr(hf_community, "repo_meta", lambda *a, **k: pytest.fail("network used offline"))
    choice = models_catalog.by_filename("Tiny-Coder-BF16.gguf")
    assert choice.mmproj_hf_filename == "mmproj-F16.gguf"


def test_catalog_groups_are_unchanged():
    for g in models_catalog.MODEL_GROUPS:
        assert g.sidecars == ()
    c = next(c for c in models_catalog.CHOICES if c.key == "gemma-12b")
    g = next(g for g in models_catalog.MODEL_GROUPS if g.hf_repo == c.hf_repo)
    minted = models_catalog.choice_for_quant(g, c.filename, c.size_gb)
    assert (minted.mmproj_filename, minted.mmproj_hf_filename, minted.drafter) == (c.mmproj_filename, c.mmproj_hf_filename, c.drafter)


# ---------------------------------------------------------------- draft heads

def test_dflash_head_from_the_same_repo_for_a_supported_architecture(home, monkeypatch):
    entries = [_entry("Qwen-X-Q4_K_M.gguf"), _entry("mtp-Qwen-X-Q8_0.gguf", 300_000_000),
               _entry("dflash-Qwen-X-Q8_0.gguf", 420_000_000, "c" * 64)]
    g = _group(monkeypatch, entries, arch="qwen35moe", repo="someone/Qwen-X-GGUF")
    c = models_catalog.choice_for_quant(g, "Qwen-X-Q4_K_M.gguf", 4.0)
    d = c.drafter
    # DFlash before MTP; a qwen35moe MTP sidecar is not one we drive.
    assert d.spec_type == "draft-dflash" and d.hf_repo == g.hf_repo and d.hf_filename == "dflash-Qwen-X-Q8_0.gguf"
    assert d.sha256 == "c" * 64 and d.size_bytes == 420_000_000 and d.revision == g.revision
    assert d.filename.startswith("dflash-community-")
    assert hf_community.draft_head_gb(g) == 0.42


def test_mtp_head_nearest_quant_for_gemma(home, monkeypatch):
    entries = [_entry("G-Q4_K_M.gguf"), _entry("MTP/mtp-G-Q8_0.gguf", 460_000_000), _entry("MTP/mtp-G-BF16.gguf", 900_000_000)]
    g = _group(monkeypatch, entries, arch="gemma4", repo="someone/G-GGUF")
    # The head sits in a folder that is not the quant's own: it does not qualify (llama.cpp's rule).
    assert models_catalog.drafter_for(g, "G-Q4_K_M.gguf") is None
    entries = [_entry("G-Q4_K_M.gguf"), _entry("mtp-G-Q8_0.gguf", 460_000_000), _entry("mtp-G-BF16.gguf", 900_000_000)]
    hf_community._groups.clear()
    g = _group(monkeypatch, entries, arch="gemma4", repo="someone/G-GGUF")
    assert models_catalog.drafter_for(g, "G-Q4_K_M.gguf").hf_filename == "mtp-G-Q8_0.gguf"
    assert models_catalog.drafter_for(g, "G-BF16.gguf").hf_filename == "mtp-G-BF16.gguf"


def test_no_head_for_an_unsupported_architecture_or_without_a_hash(home, monkeypatch):
    g = _group(monkeypatch, [_entry("L-Q4_K_M.gguf"), _entry("mtp-L-Q8_0.gguf"), _entry("dflash-L-Q8_0.gguf")], arch="llama")
    assert models_catalog.drafter_for(g, "L-Q4_K_M.gguf") is None and hf_community.draft_head_gb(g) == 0.0
    hf_community._groups.clear()
    g = _group(monkeypatch, [_entry("G-Q4_K_M.gguf"), _entry("mtp-G-Q8_0.gguf", sha="")], arch="gemma4", repo="x/G-GGUF")
    assert models_catalog.drafter_for(g, "G-Q4_K_M.gguf") is None


def test_pack_of_pups_takes_the_qwen4_drafter_it_was_measured_with(home, monkeypatch):
    meta = {**_meta("qwen4exp"), "cardData": {"license": "apache-2.0", "base_model": "LoyalAI/Pack-of-Pups"}}
    monkeypatch.setattr(hf_community, "repo_meta", lambda r, refresh=False: meta)
    monkeypatch.setattr(hf_community, "_tree", lambda r, rev: [_entry("pack-of-pups-PTQ1_S.gguf")])
    g = hf_community.group("hf:someone/Pups-GGUF")
    d = models_catalog.drafter_for(g, "pack-of-pups-PTQ1_S.gguf")
    assert d.n_max == 2 and d.sha256 == models_catalog.DRAFTER_QWEN4.sha256  # one shared file
    hf_community.remember(g, "pack-of-pups-PTQ1_S.gguf")
    hf_community._groups.clear()
    assert models_catalog.by_filename("pack-of-pups-PTQ1_S.gguf").drafter == d  # offline too
    # An untested Qwen4 fine-tune gets none.
    hf_community._groups.clear()
    meta["cardData"]["base_model"] = "someone/Qwen4-Other"
    assert models_catalog.drafter_for(hf_community.group("hf:someone/Other-GGUF"), "x-Q4_0.gguf") is None


def test_head_downloads_only_with_the_model_and_when_it_fits(home, monkeypatch, tmp_path):
    """The supervisor's existing rule applies: the head comes with the download only when model and
    head fit on the GPU together, and the row's size counts it."""
    from types import SimpleNamespace
    from localcode.ui.supervisor import Supervisor
    entries = [_entry("Qwen-X-Q4_K_M.gguf", 4_000_000_000), _entry("dflash-Qwen-X-Q8_0.gguf", 420_000_000)]
    g = _group(monkeypatch, entries, arch="qwen35moe", repo="someone/Qwen-X-GGUF")
    sup = Supervisor.__new__(Supervisor)
    q = SimpleNamespace(filename="Qwen-X-Q4_K_M.gguf", size_gb=4.0, shards=())
    assert sup._row_drafter_gb(q, g) == 0.42
    assert sup._row_total_gb(q, g) == pytest.approx(4.42)
    assert sup._drafter_fits(g, "Qwen-X-Q4_K_M.gguf", None) is False


def test_runtime_launches_a_community_head(home, monkeypatch, tmp_path):
    from localcode.config import RuntimeConfig
    from localcode.runtime import LocalCodeRuntimeGateway
    entries = [_entry("Qwen-X-Q4_K_M.gguf"), _entry("dflash-Qwen-X-Q8_0.gguf", 1000)]
    g = _group(monkeypatch, entries, arch="qwen35moe", repo="someone/Qwen-X-GGUF")
    hf_community.remember(g, "Qwen-X-Q4_K_M.gguf")
    head = models_catalog.drafter_for(g, "Qwen-X-Q4_K_M.gguf")
    monkeypatch.setattr(models_catalog, "model_dir", lambda: tmp_path)
    (tmp_path / head.filename).write_bytes(b"\0" * 1000)
    gw = LocalCodeRuntimeGateway(RuntimeConfig())
    drafter, path = gw._catalog_drafter_path(str(tmp_path / "Qwen-X-Q4_K_M.gguf"))
    assert drafter.spec_type == "draft-dflash" and path == tmp_path / head.filename
