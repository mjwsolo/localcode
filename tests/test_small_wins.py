"""Hugging Face references in search, listing hashes, "needs a Mac with", 429s, Metal errors, keep-awake."""
import hashlib
from types import SimpleNamespace

import httpx
import pytest

from localcode import bootstrap, hf_community, hf_quants
from localcode.ui import keep_awake, load_failure


# ---------------------------------------------------------------- item 3: references

@pytest.mark.parametrize("text, want", [
    ("unsloth/Qwen3-8B-GGUF:UD-Q4_K_XL", ("unsloth/Qwen3-8B-GGUF", "UD-Q4_K_XL")),
    ("hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M", ("unsloth/Qwen3-8B-GGUF", "Q4_K_M")),
    ("https://huggingface.co/unsloth/Qwen3-8B-GGUF", ("unsloth/Qwen3-8B-GGUF", "")),
    ("https://huggingface.co/unsloth/Qwen3-8B-GGUF/tree/main", ("unsloth/Qwen3-8B-GGUF", "")),
    ("llama-server -hf unsloth/Qwen3-8B-GGUF:Q8_0", ("unsloth/Qwen3-8B-GGUF", "Q8_0")),
    ("llama serve -hf unsloth/Qwen3-8B-GGUF:q8_0", ("unsloth/Qwen3-8B-GGUF", "q8_0")),
    ("llama-server --hf-repo=org/model-GGUF:Q4_0 --port 8080", ("org/model-GGUF", "Q4_0")),
    ("ollama run hf.co/unsloth/Qwen3-8B-GGUF:IQ2_M", ("unsloth/Qwen3-8B-GGUF", "IQ2_M")),
    ("qwen 8b", None),
    ("gemma", None),
    ("ollama run llama3", None),
])
def test_parse_reference(text, want):
    assert hf_community.parse_reference(text) == want


def test_search_with_a_reference_names_the_repo_to_open(monkeypatch):
    calls = []

    def get(url, params):
        calls.append(dict(params))
        return [{"id": "unsloth/Qwen3-8B-GGUF", "gguf": {"architecture": "llama", "tools": True}},
                {"id": "other/Qwen3-8B-GGUF", "gguf": {"architecture": "llama", "tools": True}}]
    monkeypatch.setattr(hf_community, "_get", get)
    out = hf_community.search("ollama run hf.co/unsloth/Qwen3-8B-GGUF:UD-Q4_K_XL")
    assert calls[0]["search"] == "unsloth/Qwen3-8B-GGUF"
    assert out["open"] == {"repo": "unsloth/Qwen3-8B-GGUF", "key": "hf:unsloth/Qwen3-8B-GGUF", "quant": "UD-Q4_K_XL"}
    assert "open" not in hf_community.search("qwen")


def test_match_quant_handles_case_and_the_ud_prefix():
    labels = ["IQ2_M", "Q4_K_M", "UD-Q4_K_XL", "Q8_0"]
    assert hf_quants.match_quant(labels, "q4_k_m") == 1
    assert hf_quants.match_quant(labels, "Q4_K_XL") == 2
    assert hf_quants.match_quant(labels, "UD-IQ2_M") == 0
    assert hf_quants.match_quant(labels, "Q5_K_M") is None
    assert hf_quants.match_quant(labels, "") is None


# ---------------------------------------------------------------- item 7: hashes

SHA = "ab" * 32


def test_listing_keeps_the_lfs_sha256(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_quants, "_home_dir", lambda: tmp_path)
    entries = [
        {"path": "m-Q4_K_M.gguf", "size": 1, "lfs": {"oid": SHA, "size": 5_000_000_000}},
        {"path": "m-Q8_0.gguf", "size": 9_000_000_000},
        {"path": "Big-Q4_0-00001-of-00002.gguf", "lfs": {"oid": "cd" * 32, "size": 10}},
        {"path": "Big-Q4_0-00002-of-00002.gguf", "lfs": {"oid": "ef" * 32, "size": 10}},
    ]
    monkeypatch.setattr(hf_quants.httpx, "get", lambda *a, **kw: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: entries))
    got = {q.label: q.sha256 for q in hf_quants.fetch_quants("org/m-GGUF", "main")}
    assert got == {"Q4_K_M": SHA, "Q8_0": "", "Q4_0": "cd" * 32}
    # The saved listing keeps them and stays fresh.
    quants, fetched = hf_quants._read_cache("org/m-GGUF", "main")
    assert fetched > 0 and {q.label: q.sha256 for q in quants}["Q4_K_M"] == SHA


def test_a_listing_saved_without_hashes_is_refetched(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(hf_quants, "_home_dir", lambda: tmp_path)
    p = hf_quants._cache_path("org/m-GGUF", "b" * 40)
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"header_labels": 4, "fetched_at": 1e12, "quants": [
        {"filename": "m-Q4_K_M.gguf", "size_gb": 5.0, "label": "Q4_K_M", "is_mmproj": False}]}))
    quants, fetched = hf_quants._read_cache("org/m-GGUF", "b" * 40)
    assert fetched == 0 and quants[0].sha256 == ""


def _group(**kw):
    from localcode.models_catalog import ModelGroup
    base = dict(key="hf:org/m-GGUF", display_name="M", maker="org", hf_repo="org/m-GGUF", family="community",
                architecture="llama", license="mit", notes="", revision="c" * 40, community=True)
    return ModelGroup(**{**base, **kw})


def test_choice_carries_the_listing_hash_for_unpinned_downloads():
    from localcode.models_catalog import choice_for_quant
    assert choice_for_quant(_group(), "m-Q4_K_M.gguf", 5.0, (), SHA).sha256 == SHA
    assert choice_for_quant(_group(community=False, revision="main"), "m-Q4_K_M.gguf", 5.0, (), SHA).sha256 == SHA
    # A pinned group's size that only the listing knows downloads from the listed commit, so the
    # listing's digest applies (the pin predates it: fetching there was a 404).
    pinned = choice_for_quant(_group(community=False), "m-Q4_K_M.gguf", 5.0, (), SHA)
    assert pinned.sha256 == SHA and pinned.revision != "c" * 40
    projector = choice_for_quant(_group(mmproj_filename="mm.gguf", mmproj_hf_filename="mmproj-F16.gguf",
                                        mmproj_sha256=SHA), "m-Q4_K_M.gguf", 5.0)
    assert projector.mmproj_sha256 == SHA


def test_community_projector_hash_from_the_tree_and_the_registry():
    meta = {"sha": "c" * 40, "gguf": {"architecture": "llama", "tools": True}}
    g = hf_community._build_group("org/vis-GGUF", meta, {"path": "mmproj-F16.gguf", "lfs": {"oid": SHA, "size": 9}})
    assert g.mmproj_sha256 == SHA
    g = hf_community._build_group("org/vis2-GGUF", meta, {"path": "mmproj-F16.gguf", "size": 9, "sha256": SHA})
    assert g.mmproj_sha256 == SHA


@pytest.mark.projector_download
def test_projector_download_is_checked_against_its_own_hash(monkeypatch, tmp_path):
    from localcode.models_catalog import choice_for_quant
    seen = {}
    monkeypatch.setattr(bootstrap, "download_model", lambda proxy, **_: (
        seen.update(sha=proxy.sha256, mm=proxy.mmproj_sha256) or (False, "stop")))
    choice = choice_for_quant(_group(mmproj_filename="mm.gguf", mmproj_hf_filename="mmproj-F16.gguf",
                                     mmproj_size_gb=0.5, mmproj_sha256=SHA), "m-Q4_K_M.gguf", 5.0)
    monkeypatch.setattr(type(choice), "mmproj_path", property(lambda self: tmp_path / "mm.gguf"), raising=False)
    bootstrap.download_mmproj(choice)
    assert seen == {"sha": SHA, "mm": None}


def test_a_mismatch_is_deleted_says_download_again_and_forgets_the_listing(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_quants, "_home_dir", lambda: tmp_path)
    cache = hf_quants._cache_path("org/m-GGUF")
    cache.parent.mkdir(parents=True)
    cache.write_text("{}")
    f = tmp_path / "m.gguf"
    f.write_bytes(b"weights")
    steps = []
    choice = SimpleNamespace(sha256=SHA, filename="m.gguf", hf_repo="org/m-GGUF")
    ok, reason = bootstrap._verify_download_integrity(choice, f, steps.append)
    assert not ok and not f.exists() and not cache.exists()
    assert "Download it again" in reason and "\u2014" not in reason
    assert steps == ["Verifying m.gguf..."]
    f.write_bytes(b"weights")
    good = SimpleNamespace(sha256=hashlib.sha256(b"weights").hexdigest(), filename="m.gguf", hf_repo="org/m-GGUF")
    assert bootstrap._verify_download_integrity(good, f) == (True, "")


# ---------------------------------------------------------------- item 8: which Mac

def test_needs_mac_rounds_up_to_real_mac_sizes():
    assert hf_quants.needs_mac_gb(5.0, 16, "m-Q4_K_M.gguf") is None
    need = hf_quants.needs_mac_gb(30.0, 16, "m-Q4_K_M.gguf")
    assert need in hf_quants.MAC_RAM_TIERS and need > 16
    assert hf_quants.fit_badge(30.0, need, "m-Q4_K_M.gguf") != "too_big"
    smaller = [t for t in hf_quants.MAC_RAM_TIERS if t < need]
    assert all(hf_quants.fit_badge(30.0, t, "m-Q4_K_M.gguf") == "too_big" for t in smaller)
    assert hf_quants.needs_mac_gb(5000.0, 16) is None
    assert hf_quants.needs_mac_label(48) == "Needs a Mac with 48 GB or more"


def test_supervisor_rows_say_which_mac_a_too_big_size_needs(monkeypatch):
    from localcode.hf_quants import Quant
    from localcode.ui.supervisor import Supervisor
    sup = Supervisor.__new__(Supervisor)
    sup.ram_gb = 16
    sup.models_dir = None
    monkeypatch.setattr(Supervisor, "_installed_models", lambda self: {})
    q = Quant("m-Q4_K_M.gguf", 30.0, "Q4_K_M", False)
    need = sup._row_needs_gb(q, None)
    from localcode.hf_quants import MAC_RAM_TIERS
    assert need in MAC_RAM_TIERS and need > 16
    assert sup._row_plan(q, None, need).fit != "too_big"
    below = MAC_RAM_TIERS[MAC_RAM_TIERS.index(need) - 1]
    placed = sup._row_plan(q, None, below)
    assert placed.fit == "too_big" and placed.where != "split"


# ---------------------------------------------------------------- item 9: 429 on search and headers

def test_search_and_header_reads_say_rate_limited(monkeypatch):
    monkeypatch.setattr(hf_community, "_limited_at", 0.0)
    monkeypatch.setattr(hf_community.httpx, "get", lambda *a, **kw: httpx.Response(
        429, request=httpx.Request("GET", "https://huggingface.co/api/models")))
    out = hf_community.search("qwen")
    assert out["error"] == hf_community.RATE_LIMITED
    assert hf_community.recently_rate_limited()

    class Client:
        def __init__(self, *a, **kw):
            pass

        def stream(self, *a, **kw):
            class R:
                status_code = 429

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def raise_for_status(self):
                    raise AssertionError("429 must not become a generic HTTP error")
            return R()

        def close(self):
            pass
    monkeypatch.setattr(hf_community.httpx, "Client", Client)
    verdict = hf_community.check_file("org/m-GGUF", "c" * 40, "m-Q4_K_M.gguf", 100)
    assert verdict["ok"] is False and verdict["reason"] == hf_community.RATE_LIMITED


# ---------------------------------------------------------------- item 11a: Metal

@pytest.mark.parametrize("line", [
    "ggml_metal_library_init: error: Error Domain=MTLLibraryErrorDomain Code=3 \"program_source:12: error\"",
    "ggml_metal_device_init: error: no Metal devices found",
    "llama_init_from_model: failed to initialize the Metal backend",
])
def test_metal_errors_have_their_own_plain_message(line):
    assert load_failure.classify(line) == ("metal", "")
    text = load_failure.explain(line, "Gemma 4 12B")
    assert "Metal" in text and "Update macOS" in text and "\u2014" not in text


def test_metal_buffer_failures_stay_memory():
    assert load_failure.classify("ggml_metal_buffer_init: error: failed to allocate buffer")[0] == "memory"


# ---------------------------------------------------------------- keep-awake

def test_keep_awake_holds_only_while_working(monkeypatch):
    monkeypatch.setattr(keep_awake.sys, "platform", "darwin")
    monkeypatch.setattr(keep_awake.os.path, "exists", lambda p: True)
    now = [0.0]
    spawned = []

    class Proc:
        def __init__(self, cmd, **kw):
            spawned.append(cmd)
            self.alive = True

        def poll(self):
            return None if self.alive else 0

        def terminate(self):
            self.alive = False

        def wait(self, timeout=None):
            return 0
    awake = keep_awake.KeepAwake(spawn=Proc, clock=lambda: now[0])
    assert awake.update(False) is False and not spawned          # idle: never held
    assert awake.update(True) is True
    assert spawned[0][:3] == ["/usr/bin/caffeinate", "-i", "-w"]
    now[0] = keep_awake.GRACE_S - 1
    assert awake.update(False) is True and len(spawned) == 1     # a pause between requests
    now[0] = keep_awake.GRACE_S + 1
    assert awake.update(False) is False                          # released once idle
    now[0] += 5
    assert awake.update(True) is True and len(spawned) == 2


def test_supervisor_working_means_a_download_or_a_turn(monkeypatch):
    from localcode.ui.supervisor import Supervisor
    sup = Supervisor.__new__(Supervisor)
    sup.download = {"state": "downloading"}
    sup.state = {"state": "ready"}
    assert sup.working()
    sup.download = None
    sup.proc = SimpleNamespace(poll=lambda: None)
    phases = iter([{"phase": "generating"}, {"phase": "reading", "warmup": True}, {"phase": "idle"}])
    monkeypatch.setattr(Supervisor, "progress", lambda self: next(phases))
    assert sup.working() is True
    assert sup.working() is False
    assert sup.working() is False
