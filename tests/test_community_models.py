"""Community models (Hugging Face repos outside the catalog), behind Experimental features.

Covers the GGUF header reader (bounds on untrusted bytes), the repo verdicts,
the per-file Metal check, the experimental switch, the offline registry, and
the supervisor refusing community repos while the switch is off.
"""
import json
import struct
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from localcode import gguf_header, hf_community
from localcode.gguf_header import GGUFError, NeedMore, parse, read_header

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- synthetic GGUF

def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _kv_str(key: str, value: str) -> bytes:
    return _s(key) + struct.pack("<I", 8) + _s(value)


def _kv_u32(key: str, value: int) -> bytes:
    return _s(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def _kv_str_array(key: str, items: list[str]) -> bytes:
    return _s(key) + struct.pack("<I", 9) + struct.pack("<IQ", 8, len(items)) + b"".join(_s(i) for i in items)


def _tensor(name: str, dims: tuple[int, ...], type_id: int, offset: int) -> bytes:
    return _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", type_id, offset)


def gguf(arch="llama", template="{% if tools %}{{ tool_call }}{% endif %}", tensors=None, vocab=0, extra=b"", n_kv=None):
    tensors = tensors if tensors is not None else [("blk.0.attn_q.weight", (64, 64), 12, 0), ("output_norm.weight", (64,), 0, 4096)]
    kvs = [_kv_str("general.architecture", arch), _kv_u32(f"{arch}.block_count", 2),
           _kv_str("tokenizer.chat_template", template)]
    if vocab:
        kvs.append(_kv_str_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(vocab)]))
    body = b"".join(kvs) + extra + b"".join(_tensor(*t) for t in tensors)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), n_kv if n_kv is not None else len(kvs))
    return head + body


def test_parses_metadata_tensors_and_skips_long_arrays():
    raw = gguf(vocab=5000)
    h = parse(raw + b"\0" * 64)
    assert h.arch == "llama" and h.get("block_count") == 2
    assert "tool_call" in h.chat_template
    assert h.metadata["tokenizer.ggml.tokens"] == {"array_len": 5000}   # counted, not kept
    assert [t.type_id for t in h.tensors] == [12, 0]
    assert h.data_start % 32 == 0 and h.data_start >= len(raw)


def test_read_header_fetches_more_until_the_header_ends():
    raw = gguf(vocab=20000)
    calls = []

    def fetch(a, b):
        calls.append((a, b))
        return raw[a:b]
    h = read_header(fetch, first=1024)
    assert h.arch == "llama" and len(calls) > 1 and calls[0] == (0, 1024)


@pytest.mark.parametrize("raw, message", [
    (b"GGML" + b"\0" * 64, "not a GGUF"),
    (b"GGUF" + struct.pack("<IQQ", 9, 0, 0), "version"),
    (b"GGUF" + struct.pack("<IQQ", 3, 0, 10 ** 9), "keys"),
    (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 40), "string of"),
    (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _s("k") + struct.pack("<I", 9) + struct.pack("<IQ", 4, 1 << 40), "array of"),
    (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _s("k") + struct.pack("<I", 99), "value type"),
])
def test_malformed_headers_are_refused_without_allocating(raw, message):
    with pytest.raises(GGUFError, match=message):
        parse(raw + b"\0" * 4096)


def test_tensor_claims_are_bounded():
    with pytest.raises(GGUFError, match="dims"):
        parse(gguf(tensors=[("x", (0, 4), 0, 0)]))
    with pytest.raises(GGUFError, match="past the end"):
        parse(gguf(tensors=[("x", (4, 4), 0, 10 ** 12)]), file_size=10 ** 6)


def test_a_truncated_file_is_an_error_not_a_loop():
    raw = gguf(vocab=3000)
    with pytest.raises(GGUFError):
        read_header(lambda a, b: raw[a:min(b, 2000)], first=1000)


def test_need_more_reports_the_byte_count():
    raw = gguf()
    with pytest.raises(NeedMore) as e:
        parse(raw[:40])
    assert e.value.need > 40


# ---------------------------------------------------------------- llama.cpp support file

def test_support_file_matches_the_vendored_llama_cpp():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/gen_llama_support.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_support_covers_the_catalog_architectures_and_common_quants():
    s = hf_community.support()
    # Names as GGUF headers spell them (general.architecture), read from files on the catalog's models.
    assert {"llama", "qwen3", "qwen3moe", "qwen35moe", "qwen4exp", "gemma3", "gemma4", "granite", "mistral3"} <= s["archs"]
    assert {"Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_XS", "F16", "BF16"} <= s["metal"]


# ---------------------------------------------------------------- verdicts

TOOLS = "{% for t in tools %}{{ t }}{% endfor %}<tool_call>"


def test_catalog_repos_are_verified():
    from localcode.models_catalog import MODEL_GROUPS, HIDDEN_GROUP_KEYS
    g = next(g for g in MODEL_GROUPS if g.key not in HIDDEN_GROUP_KEYS)
    v = hf_community.verdict(g.hf_repo, {})
    assert v.status == "verified" and v.catalog_key == g.key


@pytest.mark.parametrize("meta, status, reason", [
    ({"gguf": {"architecture": "llama", "chat_template": TOOLS}}, "community", ""),
    ({"gated": "auto", "gguf": {"architecture": "llama", "chat_template": TOOLS}}, "blocked", "login"),
    ({"gguf": {"architecture": "not-an-arch", "chat_template": TOOLS}}, "blocked", "not supported"),
    ({"gguf": {"architecture": "llama", "chat_template": "{{ messages }}"}}, "blocked", "tool calling"),
    ({}, "blocked", "No GGUF"),
    ({"pipeline_tag": "feature-extraction", "gguf": {"architecture": "qwen2", "chat_template": TOOLS}}, "blocked", "embedding"),
    ({"gguf": {"architecture": "llama", "tools": True}}, "community", ""),   # registry entry: template already checked
])
def test_repo_verdicts(meta, status, reason):
    v = hf_community.verdict("someone/Some-Model-GGUF", meta)
    assert v.status == status and reason in v.reason


@pytest.mark.parametrize("repo", ["a/b", "Org-1/model.v2_GGUF"])
def test_valid_repo_ids(repo):
    assert hf_community.valid_repo(repo)


@pytest.mark.parametrize("repo", ["", "a", "a/b/c", "../x", "a/..", "a/b?x=1", "-a/b", "a /b"])
def test_invalid_repo_ids(repo):
    assert not hf_community.valid_repo(repo)


def test_judge_header_accepts_ternary_experts_with_a_looked_up_table():
    """Pack of Pups: PTQ1_S experts run on the GPU; its PTQ1_0 n-gram table is never multiplied."""
    h = parse(gguf(arch="qwen4exp", tensors=[("blk.0.ffn_up_exps.weight", (128, 64), 146, 0),
                                             ("per_layer_token_embd.weight", (128, 64), 143, 4608)]))
    assert hf_community.judge_header(h) == {"ok": True, "reason": "", "cpu_types": [], "arch": "qwen4exp"}


def test_judge_header_flags_cpu_only_and_unknown_tensor_types():
    ok = hf_community.judge_header(parse(gguf()))
    assert ok == {"ok": True, "reason": "", "cpu_types": [], "arch": "llama"}
    # TQ1_0 (34) now has a Metal matmul kernel.
    ternary = hf_community.judge_header(parse(gguf(tensors=[("w", (256, 64), 34, 0)])))
    assert ternary["ok"] and not ternary["cpu_types"]
    unknown = hf_community.judge_header(parse(gguf(tensors=[("w", (64, 64), 63, 0)])))
    assert not unknown["ok"] and "weight format" in unknown["reason"]
    arch = hf_community.judge_header(parse(gguf(arch="mystery")))
    assert not arch["ok"] and "mystery" in arch["reason"]


def test_safe_repo_file_names():
    assert hf_community._safe_repo_file("mmproj-F16.gguf")
    for bad in ("../mmproj.gguf", "sub/mmproj.gguf", "mmproj.bin", ".hidden.gguf"):
        assert not hf_community._safe_repo_file(bad)


# ---------------------------------------------------------------- switch and registry

@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path / "lc"))
    hf_community._groups.clear()
    hf_community._meta.clear()
    yield tmp_path
    hf_community._groups.clear()
    hf_community._meta.clear()


def _experimental(home, on: bool, **own: bool):
    d = home / "config" / "localcode-agent"
    d.mkdir(parents=True, exist_ok=True)
    (d / "cli.json").write_text(json.dumps({"experimental": {"enabled": on, **own}}))


def test_switch_reads_cli_json(home):
    on = lambda: (hf_community.experiment_on("remote"), hf_community.experiment_on("computer"))  # noqa: E731
    assert on() == (False, False)
    _experimental(home, True)              # the old switch for both
    assert on() == (True, True)
    _experimental(home, True, computer=False)
    assert on() == (True, False)
    _experimental(home, False, computer=True)
    assert on() == (False, True)


META = {"sha": "a" * 40, "gguf": {"architecture": "llama", "chat_template": TOOLS}, "cardData": {"license": "mit"}}


def test_downloaded_community_file_is_recognised_offline(home, monkeypatch):
    from localcode import models_catalog
    monkeypatch.setattr(hf_community, "repo_meta", lambda repo, refresh=False: META)
    monkeypatch.setattr(hf_community, "_tree", lambda repo, rev: [{"path": "mmproj-F16.gguf", "size": 800_000_000}])
    g = hf_community.group("hf:someone/Tiny-Coder-GGUF")
    assert g.community and g.revision == "a" * 40 and g.mmproj_hf_filename == "mmproj-F16.gguf"
    assert models_catalog.by_filename("Tiny-Coder-Q4_K_M.gguf") is None
    hf_community.remember(g, "Tiny-Coder-Q4_K_M.gguf")

    # A new process: no cached groups, no network.
    hf_community._groups.clear()
    monkeypatch.setattr(hf_community, "_tree", lambda *a: pytest.fail("network used offline"))
    monkeypatch.setattr(hf_community, "repo_meta", lambda *a, **k: pytest.fail("network used offline"))
    choice = models_catalog.by_filename("Tiny-Coder-Q4_K_M.gguf")
    assert choice is not None and choice.hf_repo == "someone/Tiny-Coder-GGUF"
    assert choice.revision == "a" * 40 and choice.mmproj_hf_filename == "mmproj-F16.gguf"
    assert choice.mmproj_size_gb == 0.8 and choice.mmproj_filename.startswith("mmproj-community-")
    assert models_catalog.group_for_filename("Tiny-Coder-Q4_K_M.gguf").key == "hf:someone/Tiny-Coder-GGUF"


def test_blocked_repos_do_not_become_groups(home, monkeypatch):
    monkeypatch.setattr(hf_community, "repo_meta", lambda repo, refresh=False: {**META, "gated": "manual"})
    assert hf_community.group("hf:someone/Gated-GGUF") is None
    assert hf_community.group("hf:../etc") is None
    assert hf_community.group("gemma") is None


# ---------------------------------------------------------------- supervisor

@pytest.fixture
def sup(home):
    from localcode.ui.supervisor import Supervisor
    s = Supervisor.__new__(Supervisor)
    s.lock = threading.Lock()
    s._closing = threading.Event()
    s.current = None
    s.models_dir = home / "models"
    s.state = {"state": "idle"}
    return s


def test_supervisor_offers_community_repos_without_a_switch(sup, home, monkeypatch):
    # "Any model" is always in /models: searching and opening a community repo need no setting.
    monkeypatch.setattr(hf_community, "repo_meta", lambda repo, refresh=False: META)
    monkeypatch.setattr(hf_community, "_tree", lambda repo, rev: [])
    monkeypatch.setattr(hf_community, "search", lambda q: {"results": [{"repo": "x/y"}]})
    assert sup.hf_search("coder") == {"results": [{"repo": "x/y"}]}
    assert sup._group("hf:someone/Tiny-Coder-GGUF").community


def test_catalog_has_official_and_community_sections(sup, home):
    sup.ram_gb = 64
    groups = sup.catalog()["groups"]
    sections = {g["section"] for g in groups}
    assert sections == {"official", "community"}
    official = [g for g in groups if g["section"] == "official"]
    assert official and not any(g["community"] for g in official)
    picks = {g["hf_repo"]: g for g in groups if g["section"] == "community"}
    for repo, name, maker, _vision in hf_community.PICKS:
        assert picks[repo]["display_name"] == name and picks[repo]["maker"] == maker


def test_supervisor_refuses_a_file_that_would_run_on_the_cpu(sup, home, monkeypatch):
    monkeypatch.setattr(hf_community, "repo_meta", lambda repo, refresh=False: META)
    monkeypatch.setattr(hf_community, "_tree", lambda repo, rev: [])
    _experimental(home, True)
    g = sup._group("hf:someone/Tiny-Coder-GGUF")
    sup._quant_for = lambda g, f: SimpleNamespace(filename=f, size_gb=1.0, shards=())
    seen = {}

    def check(repo, rev, path, size):
        seen.update(repo=repo, rev=rev, path=path)
        return {"ok": True, "reason": "", "cpu_types": ["TQ1_0"], "arch": "llama"}
    monkeypatch.setattr(hf_community, "check_file", check)
    assert "CPU" in sup._check_community_file(g, "Tiny-Coder-TQ1_0.gguf")
    assert seen == {"repo": "someone/Tiny-Coder-GGUF", "rev": "a" * 40, "path": "Tiny-Coder-TQ1_0.gguf"}
    assert hf_community.repo_for_file("Tiny-Coder-TQ1_0.gguf") is None   # refused files are not recorded

    monkeypatch.setattr(hf_community, "check_file", lambda *a: {"ok": True, "reason": "", "cpu_types": [], "arch": "llama"})
    assert sup._check_community_file(g, "Tiny-Coder-Q4_K_M.gguf") is None
    assert hf_community.repo_for_file("Tiny-Coder-Q4_K_M.gguf") is None  # not installed yet


def test_search_failure_is_an_answer_not_a_dropped_connection(monkeypatch):
    """0.5.50rc2: httpx 1.0.dev6 has no httpx.get, the search raised AttributeError, the supervisor
    closed the socket and the UI crashed. Any failure must come back as a readable error."""
    from localcode import hf_community
    from localcode.ui.supervisor import Supervisor

    def broken(*_a, **_k):
        raise AttributeError("module 'httpx' has no attribute 'get'")
    monkeypatch.setattr(hf_community, "_get", broken)
    out = hf_community.search("qwen")
    assert out["results"] == [] and "not available right now" in out["error"]

    monkeypatch.setattr(hf_community, "search", lambda q: (_ for _ in ()).throw(RuntimeError("boom")))
    sup = Supervisor.__new__(Supervisor)
    out = sup.hf_search("qwen")
    assert out == {"query": "qwen", "results": [], "error": "Hugging Face search is not available right now. Try again in a moment."}


def test_search_keeps_hub_order_and_accepts_links(monkeypatch):
    calls = []
    def get(url, params):
        calls.append(dict(params))
        return [{"id": repo, "downloads": n, "gguf": {"architecture": "llama"}}
                for repo, n in [("Example/new", 1), ("Example/popular", 5000)]]
    monkeypatch.setattr(hf_community, "_get", get)
    results = hf_community.search("example")["results"]
    assert [r["repo"] for r in results] == ["Example/new", "Example/popular"]
    assert "sort" not in calls[0]
    hf_community.search("https://huggingface.co/Example/new/tree/main")
    assert calls[1]["search"] == "Example/new"


@pytest.mark.parametrize("post", [False, True])
def test_untagged_checkpoint_from_header(tmp_path, monkeypatch, post):
    from localcode import hf_quants as q
    repo, rev = "Example/weights", "b" * 40
    monkeypatch.setattr(q, "_home_dir", lambda: tmp_path)
    monkeypatch.setattr(q, "pinned_revision", lambda _: rev)
    cache = q._cache_path(repo, rev)
    cache.parent.mkdir(parents=True)
    cache.write_text('{"quants":[]}')
    assert q._read_cache(repo) is None
    entries = [{"type": "file", "path": name, "size": 6164000000}
               for name in ("weights.gguf", "mmproj-other.gguf", "sub/weights.gguf")]
    monkeypatch.setattr(q.httpx, "get", lambda *a, **kw: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: entries))
    raw = gguf(arch="qwen35", tensors=[("blk.0.ffn_gate.weight", (256, 256), 34, 0),
                        ("token_embd.weight", (512, 512), 1, 4096)],
               extra=_kv_str("prism.hadamard.sign_mode", "explicit-post"), n_kv=4) if post else gguf()
    calls = []
    def reader(url):
        calls.append(url)
        return SimpleNamespace(close=lambda: calls.append("closed")), lambda a, b: (raw + bytes(64))[a:b]
    monkeypatch.setattr(hf_community, "_range_fetch", reader)
    item, = q.fetch_quants(repo)
    assert (item.filename, item.size_gb, item.label) == ("weights.gguf", 6.164, "TQ1_0" if post else "Q4_K")
    assert not item.unsupported
    assert q.fetch_quants(repo) == [item]
    assert calls == [f"https://huggingface.co/{repo}/resolve/{rev}/weights.gguf", "closed"]

def test_unknown_hadamard_mode_still_blocked():
    h = parse(gguf(extra=_kv_str("prism.hadamard.sign_mode", "unknown"), n_kv=4) + bytes(64))
    assert not hf_community.judge_header(h)["ok"]


@pytest.mark.parametrize("heads", [False, True])
def test_qwen35_mtp_requires_actual_tensors(tmp_path, heads):
    from localcode.runtime import LocalCodeRuntimeGateway
    from localcode.config import RuntimeConfig
    tensors = [("output.weight", (32, 32), 1, 0)]
    if heads:
        tensors += [(f"blk.1.nextn.{part}.weight", (32, 32), 1, i * 2048)
                    for i, part in enumerate(("eh_proj", "enorm", "hnorm"), 1)]
    path = tmp_path / "model.gguf"
    path.write_bytes(gguf(arch="qwen35", tensors=tensors) + bytes(16384))
    gateway = LocalCodeRuntimeGateway(RuntimeConfig())
    gateway._gguf_kv_meta = lambda _: {"architecture":"qwen35", "n_layers":2, "n_mtp_layers":1}
    assert gateway._gguf_mtp_layers(str(path)) == int(heads)


def test_nested_gguf_files_keep_repo_path_but_download_flat(tmp_path, monkeypatch):
    from localcode import hf_quants as q
    monkeypatch.setattr(q, "_home_dir", lambda: tmp_path)
    names = ["gguf/model-Q4_K_M.gguf", "GGUF/model-Q8_0.gguf", "gguf/mmproj-Q8_0.gguf",
             "gguf/../bad-Q4_K_M.gguf", "MTP/head-Q4_K_M.gguf", "model-Q8_0.gguf"]
    monkeypatch.setattr(q.httpx, "get", lambda *a, **kw: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: [{"type":"file","path":n,"size":10**9} for n in names]))
    rows = {r.filename:r for r in q.fetch_quants("Example/nested","d"*40)}
    assert set(rows) == {"model-Q4_K_M.gguf", "model-Q8_0.gguf"}
    assert rows["model-Q4_K_M.gguf"].shards == ((names[0], 10**9),)
    assert not rows["model-Q8_0.gguf"].shards


def test_downloaded_variant_wins_over_cached_catalog_prefix(sup, home, monkeypatch):
    from localcode import models_catalog
    from localcode.ui.server_cmd import mmproj_for
    name = "Qwen4-35B-A3B-Variant-Q4_K_M.gguf"
    repo = "someone/Qwen4-35B-A3B-Variant"
    assert models_catalog.by_filename(name) is None
    monkeypatch.setattr(hf_community, "repo_meta", lambda *a, **kw: META)
    monkeypatch.setattr(hf_community, "_tree", lambda *a: [])
    hf_community.remember(hf_community.group("hf:" + repo), name)
    hf_community._groups.clear()
    sup.ram_gb = 64
    sup.models_dir.mkdir(exist_ok=True, parents=True)
    path = sup.models_dir / name
    path.write_bytes(gguf())
    monkeypatch.setattr(sup, "_installed_models", lambda: {name: path})
    row, = [r for r in sup.catalog()["groups"] if r["hf_repo"] == repo]
    assert row["section"] == "community" and row["installed_count"] == 1
    choice = models_catalog.by_filename(name)
    assert choice.hf_repo == repo and not choice.drafter
    assert mmproj_for(str(path)) is None


def test_forced_thinking_only_closes_generation_prefix(tmp_path):
    from localcode.ui.server_cmd import _community_template
    file = tmp_path / "variant.gguf"
    prefix = "old <think> history {% if add_generation_prompt %}\n<|im_start|>assistant\n<think>"
    file.write_bytes(gguf(tensors=[], template=prefix + "\n{%- endif %}\n"))
    assert _community_template(file, thinking=False) == prefix + "\n\n</think>\n\n\n{%- endif %}\n"
    assert _community_template(file, thinking=True) is None
    history = "<|im_start|>assistant\n{%- if message.get('content') %}{{ message.content }}{% endif %}"
    file.write_bytes(gguf(tensors=[], template=history))
    for thinking in (True, False):
        assert _community_template(file, thinking=thinking) == history.replace("{%-", "{%")
    for template in ("enable_thinking " + prefix + "{% endif %}", prefix + "</think>{% endif %}", "hello"):
        file.write_bytes(gguf(tensors=[], template=template))
        assert _community_template(file, thinking=False) is None


def test_successful_download_records_source_and_cancel_does_not(sup, monkeypatch):
    from localcode.ui import supervisor
    monkeypatch.setattr(hf_community, "repo_meta", lambda *a, **kw: META)
    monkeypatch.setattr(hf_community, "_tree", lambda *a: [])
    group = hf_community.group("hf:fixture/MyVariant")
    name = "MyVariant.gguf"
    sup.current = "another"
    sup.download_cancel = threading.Event()
    sup.download = {}
    sup.models_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(sup, "_quant_for", lambda *a: None)
    monkeypatch.setattr(sup, "_fetch_vision", lambda *a: None)
    monkeypatch.setattr(supervisor.bootstrap, "download_model", lambda *a, **kw: (True, str(sup.models_dir / name)))
    sup.download_cancel.set()
    sup._download_worker(group, name, "MyVariant")
    assert sup.download["state"] == "cancelled"
    assert hf_community.repo_for_file(name) is None
    sup.download_cancel.clear()
    (sup.models_dir / name).write_bytes(gguf())
    sup._download_worker(group, name, "MyVariant")
    assert sup.download["state"] == "done", sup.download
    assert hf_community.repo_for_file(name) == group.hf_repo


def test_registry_refreshes_after_other_window_replaces_it(home):
    path = hf_community._registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"files":{"shared.gguf":"a/one"}}')
    assert hf_community.repo_for_file("shared.gguf") == "a/one"
    tmp = path.with_suffix(".next")
    tmp.write_text('{"files":{"shared.gguf":"b/two"}}')
    tmp.replace(path)
    assert hf_community.repo_for_file("shared.gguf") == "b/two"
