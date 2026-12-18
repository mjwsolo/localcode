"""Re-uploads of installed community models: compared by blob sha256 (never by commit), checked
only when /models opens the model, downloaded only on confirm, verified before it replaces the file."""
import hashlib
import threading

import pytest

from localcode import hf_community

TOOLS = "{% if tools %}{{ tool_call }}{% endif %}"
OLD, NEW, DOC = "a" * 40, "c" * 40, "d" * 40
REPO = "someone/Tiny-Coder-GGUF"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path / "lc"))
    for cache in (hf_community._groups, hf_community._meta, hf_community._blobs_memo):
        cache.clear()
    yield tmp_path
    for cache in (hf_community._groups, hf_community._meta, hf_community._blobs_memo):
        cache.clear()


def _listing(commit, files):
    return {"sha": commit, "siblings": [{"rfilename": p, "size": 1, "lfs": {"sha256": sha, "size": n}} for p, (sha, n) in files.items()]}


def _install(monkeypatch, revisions):
    """Record a download of Tiny-Coder-Q4_K_M.gguf at OLD; serve the given listings per commit."""
    calls = []
    meta = {"sha": OLD, "gguf": {"architecture": "llama", "chat_template": TOOLS}, "cardData": {"license": "mit"}}
    monkeypatch.setattr(hf_community, "repo_meta", lambda r, refresh=False: meta)
    monkeypatch.setattr(hf_community, "_tree", lambda r, rev: [])

    def get(url, params=None):
        calls.append(url)
        rev = OLD if url.endswith("/revision/" + OLD) else "main"
        return revisions[rev]
    monkeypatch.setattr(hf_community, "_get", get)
    g = hf_community.group("hf:" + REPO)
    hf_community.remember(g, "Tiny-Coder-Q4_K_M.gguf")
    return g, calls


def test_a_changed_blob_is_an_update_with_its_size(home, monkeypatch):
    _install(monkeypatch, {OLD: _listing(OLD, {"Tiny-Coder-Q4_K_M.gguf": ("1" * 64, 4_000_000_000)}),
                           "main": _listing(NEW, {"Tiny-Coder-Q4_K_M.gguf": ("2" * 64, 4_100_000_000)})})
    up = hf_community.update_for(REPO, [("Tiny-Coder-Q4_K_M.gguf", "Tiny-Coder-Q4_K_M.gguf")])
    assert up == {"revision": NEW, "files": [("Tiny-Coder-Q4_K_M.gguf", "Tiny-Coder-Q4_K_M.gguf", "2" * 64, 4_100_000_000)],
                  "bytes": 4_100_000_000}


def test_a_new_commit_with_the_same_blob_is_not_an_update(home, monkeypatch):
    same = {"Tiny-Coder-Q4_K_M.gguf": ("1" * 64, 4_000_000_000)}
    _install(monkeypatch, {OLD: _listing(OLD, same), "main": _listing(DOC, {**same, "README.md": ("9" * 64, 10)})})
    assert hf_community.update_for(REPO, [("Tiny-Coder-Q4_K_M.gguf", "Tiny-Coder-Q4_K_M.gguf")]) is None


def test_same_commit_needs_one_call_and_a_renamed_file_is_no_update(home, monkeypatch):
    same = {"Tiny-Coder-Q4_K_M.gguf": ("1" * 64, 4)}
    _, calls = _install(monkeypatch, {OLD: _listing(OLD, same), "main": _listing(OLD, same)})
    assert hf_community.update_for(REPO, [("Tiny-Coder-Q4_K_M.gguf", "Tiny-Coder-Q4_K_M.gguf")]) is None
    assert len(calls) == 1
    hf_community._blobs_memo.clear()
    _install(monkeypatch, {OLD: _listing(OLD, same), "main": _listing(NEW, {"Tiny-Coder-Q4_K_M-v2.gguf": ("2" * 64, 4)})})
    assert hf_community.update_for(REPO, [("Tiny-Coder-Q4_K_M.gguf", "Tiny-Coder-Q4_K_M.gguf")]) is None


def test_listings_are_remembered(home, monkeypatch):
    _, calls = _install(monkeypatch, {OLD: _listing(OLD, {"Tiny-Coder-Q4_K_M.gguf": ("1" * 64, 4)}),
                                      "main": _listing(NEW, {"Tiny-Coder-Q4_K_M.gguf": ("2" * 64, 4)})})
    for _ in range(3):
        hf_community.update_for(REPO, [("Tiny-Coder-Q4_K_M.gguf", "Tiny-Coder-Q4_K_M.gguf")])
    assert len(calls) == 2


def test_download_verifies_then_swaps_and_records_the_commit(home, monkeypatch, tmp_path):
    from localcode import transfer
    models = tmp_path / "models"
    models.mkdir()
    (models / "Tiny-Coder-Q4_K_M.gguf").write_bytes(b"old")
    body = b"new weights"
    sha = hashlib.sha256(body).hexdigest()
    _install(monkeypatch, {OLD: _listing(OLD, {"Tiny-Coder-Q4_K_M.gguf": ("1" * 64, 3)}),
                           "main": _listing(NEW, {"Tiny-Coder-Q4_K_M.gguf": (sha, len(body))})})
    urls = []

    def fake_download(url, dest, **kw):
        urls.append(url)
        dest.write_bytes(body)
    monkeypatch.setattr(transfer, "download", fake_download)
    up = hf_community.update_for(REPO, [("Tiny-Coder-Q4_K_M.gguf", "Tiny-Coder-Q4_K_M.gguf")])
    hf_community.download_update(REPO, up, models, ["Tiny-Coder-Q4_K_M.gguf"])
    assert urls == [f"https://huggingface.co/{REPO}/resolve/{NEW}/Tiny-Coder-Q4_K_M.gguf"]
    assert (models / "Tiny-Coder-Q4_K_M.gguf").read_bytes() == body
    assert hf_community.installed_revision("Tiny-Coder-Q4_K_M.gguf") == NEW
    # Now current: nothing more to offer.
    assert hf_community.update_for(REPO, [("Tiny-Coder-Q4_K_M.gguf", "Tiny-Coder-Q4_K_M.gguf")]) is None


def test_a_bad_download_leaves_the_installed_file(home, monkeypatch, tmp_path):
    from localcode import transfer
    models = tmp_path / "models"
    models.mkdir()
    (models / "Tiny-Coder-Q4_K_M.gguf").write_bytes(b"old")
    _install(monkeypatch, {OLD: _listing(OLD, {"Tiny-Coder-Q4_K_M.gguf": ("1" * 64, 3)}),
                           "main": _listing(NEW, {"Tiny-Coder-Q4_K_M.gguf": ("2" * 64, 8)})})
    monkeypatch.setattr(transfer, "download", lambda url, dest, **kw: dest.write_bytes(b"tampered"))
    up = hf_community.update_for(REPO, [("Tiny-Coder-Q4_K_M.gguf", "Tiny-Coder-Q4_K_M.gguf")])
    with pytest.raises(ValueError):
        hf_community.download_update(REPO, up, models, ["Tiny-Coder-Q4_K_M.gguf"])
    assert (models / "Tiny-Coder-Q4_K_M.gguf").read_bytes() == b"old"
    assert sorted(p.name for p in models.iterdir()) == ["Tiny-Coder-Q4_K_M.gguf"]
    assert hf_community.installed_revision("Tiny-Coder-Q4_K_M.gguf") == OLD


def test_supervisor_offers_and_runs_the_update_only_on_request(home, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from localcode.ui.supervisor import Supervisor
    g, _ = _install(monkeypatch, {OLD: _listing(OLD, {"Tiny-Coder-Q4_K_M.gguf": ("1" * 64, 3)}),
                                  "main": _listing(NEW, {"Tiny-Coder-Q4_K_M.gguf": ("2" * 64, 2_500_000_000)})})
    sup = Supervisor.__new__(Supervisor)
    sup.download, sup.download_cancel, sup.models_dir = None, threading.Event(), tmp_path
    monkeypatch.setattr(sup, "_group", lambda key: g)
    q = SimpleNamespace(filename="Tiny-Coder-Q4_K_M.gguf", shards=())
    assert sup._community_update(g, q)["bytes"] == 2_500_000_000
    ran = []
    monkeypatch.setattr(hf_community, "download_update", lambda *a, **k: ran.append(a))
    res = sup.update_model(g.key, "Tiny-Coder-Q4_K_M.gguf")
    assert res["background"] and sup.download["size_gb"] == 2.5
    for _ in range(100):
        if sup.download["state"] != "downloading":
            break
        threading.Event().wait(0.02)
    assert ran and sup.download["state"] == "done"
    assert "error" in sup.update_model(g.key, "Other-Q8_0.gguf")


def test_catalog_models_are_never_checked(home, monkeypatch):
    from types import SimpleNamespace
    from localcode.models_catalog import MODEL_GROUPS
    from localcode.ui.supervisor import Supervisor
    monkeypatch.setattr(hf_community, "_get", lambda *a, **k: pytest.fail("network used for a catalog model"))
    sup = Supervisor.__new__(Supervisor)
    sup.download = None
    assert sup._community_update(MODEL_GROUPS[0], SimpleNamespace(filename="x-Q4_K_M.gguf", shards=())) is None


def test_download_progress_is_one_figure_over_every_file():
    from localcode.ui.supervisor import _CombinedProgress
    p = _CombinedProgress({"": 8.0, "drafter: ": 0.0, "image support: ": 2.0})
    seen = [p.pct("", n) for n in (0, 50, 100)] + [p.pct("image support: ", n) for n in (0, 50, 100)]
    assert seen == [0, 40, 80, 80, 90, 100]
    # A late or repeated low figure never moves it back.
    assert p.pct("", 10) == 100 and p.pct("", None) == 100


def test_select_download_reports_combined_progress(home, monkeypatch, tmp_path):
    """The weights reach 100 %, then the projector: the footer figure keeps rising instead of restarting."""
    from types import SimpleNamespace
    from localcode.ui import supervisor as supmod
    sup = supmod.Supervisor.__new__(supmod.Supervisor)
    sup.models_dir = tmp_path
    g = SimpleNamespace(community=False, sidecars=(), mmproj_filename="mm.gguf", mmproj_size_gb=1.0, drafter=None,
                        hf_repo="x/y", key="k")
    monkeypatch.setattr(sup, "_vision_missing", lambda *a: True)
    monkeypatch.setattr(sup, "_drafter_fits", lambda *a: False)
    p = sup._download_parts(g, "m-Q4_K_M.gguf", SimpleNamespace(filename="m-Q4_K_M.gguf", size_gb=3.0, shards=()))
    assert [p.pct("", 100), p.pct("image support: ", 0), p.pct("image support: ", 100)] == [75, 75, 100]
