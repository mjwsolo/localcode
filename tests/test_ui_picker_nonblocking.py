import threading
import time
from pathlib import Path
from types import SimpleNamespace

from localcode import hf_quants
from localcode.ui import supervisor


def test_drafting_status_is_explicit_for_every_family():
    expected = {
        "gemma-4-12b": "Auto draft",
        "qwen-4-35b-a3b": "Auto draft",
        "inkling-2-mini": "Auto draft",
        "diffusiongemma-26b-a4b": "",
        "qwen-3.8-27b": "Auto draft",
        "nemochonk-nano": "Auto draft",
        "muse-glimmer-1.5-30b": "Auto draft",
        "north-mini-code-1.0": "No drafter",
        "kolibri-1": "No drafter",
        "flint-1.1": "No drafter",
        "deepseek-v4.1-flash": "No drafter",
    }
    groups = {group.key: group for group in supervisor.MODEL_GROUPS}
    assert {key: supervisor._drafting_label(groups[key]) for key in expected} == expected
    assert supervisor._BUILT_IN_MTP_GROUPS <= set(groups)


def test_catalog_and_quant_picker_expose_drafting_status(tmp_path, monkeypatch):
    from localcode import models_catalog

    sup = _cold_sup(tmp_path, monkeypatch, lambda _: [])
    sup.proc = None
    sup._rec_repo = lambda: None
    sup._current_repo = lambda: None
    monkeypatch.setattr(models_catalog, "model_dir", lambda: tmp_path / "store")
    catalog = {group["key"]: group for group in sup.catalog()["groups"]}
    # Every catalog family says how it drafts; community rows without a family leave it blank.
    assert all("drafting" in catalog[g.key] for g in supervisor.MODEL_GROUPS if g.key in catalog)
    assert catalog["gemma-4-12b"]["drafting"] == "Auto draft"
    assert catalog["kolibri-1"]["drafting"] == "No drafter"
    assert sup.quants("north-mini-code-1.0")["drafting"] == "No drafter"
    assert sup.quants("diffusiongemma-26b-a4b")["drafting"] == ""


def test_drafter_download_needs_a_gpu_plan_that_keeps_the_drafter(tmp_path, monkeypatch):
    from localcode import placement

    sup = _cold_sup(tmp_path, monkeypatch, lambda _: [])
    group = next(g for g in supervisor.MODEL_GROUPS if g.key == "gemma-4-12b")
    model = tmp_path / "gemma.gguf"
    model.write_bytes(b"GGUF")
    monkeypatch.setattr(placement, "layout_for_file", lambda _: object())
    calls = []

    def fake_plan(layout, ram_gb, filename, **kwargs):
        calls.append(kwargs["drafter_gb"])
        return SimpleNamespace(where="gpu", fit="tight", drafter=True)

    monkeypatch.setattr(placement, "plan", fake_plan)
    assert sup._drafter_fits(group, model.name, group.drafter)  # "tight" still launches the drafter
    assert calls[-1] == group.drafter.size_gb
    monkeypatch.setattr(placement, "plan", lambda *a, **k: SimpleNamespace(where="gpu", fit="fits", drafter=False))
    assert not sup._drafter_fits(group, model.name, group.drafter)
    monkeypatch.setattr(placement, "plan", lambda *a, **k: SimpleNamespace(where="split", fit="fits", drafter=True))
    assert not sup._drafter_fits(group, model.name, group.drafter)
    monkeypatch.setattr(placement, "layout_for_file", lambda _: None)
    assert not sup._drafter_fits(group, model.name, group.drafter)
    assert not sup._drafter_fits(group, model.name, None)


def test_quant_picker_returns_before_slow_network_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('LOCALCODE_HOME', str(tmp_path))
    monkeypatch.setattr(hf_quants, '_read_cache', lambda _: None)
    release, done = threading.Event(), threading.Event()
    def slow(_, **_k):
        release.wait(timeout=4)
        done.set()
        return []
    monkeypatch.setattr(supervisor, 'fetch_quants', slow)
    sup = supervisor.Supervisor.__new__(supervisor.Supervisor)
    sup.models_dir = tmp_path; sup.current = None
    sup.ram_gb = 64; sup.bandwidth = 150
    sup.state = {'state': 'idle', 'pct': None}; sup.active = {}
    monkeypatch.setattr(supervisor, 'QUANT_COLD_WAIT_SEC', 0.2)
    try:
        start = time.monotonic()
        result = sup.quants(supervisor.MODEL_GROUPS[0].key)
        assert time.monotonic() - start < supervisor.QUANT_COLD_WAIT_SEC + 1, 'picker wait is bounded'
        assert result['quants'], 'trusted fallback choices must remain available offline'
        assert result['listing'] is True
    finally:
        release.set()
        assert done.wait(timeout=5)


def test_failed_selection_reaps_only_the_failed_new_model(tmp_path):
    (tmp_path / 'custom.gguf').write_bytes(b'GGUF')
    sup = supervisor.Supervisor.__new__(supervisor.Supervisor)
    sup.models_dir = tmp_path; sup.current = None; sup.proc = None
    sup.lock = threading.Lock(); sup.lock.acquire()
    sup.cancel = threading.Event(); sup.active = {}
    stopped = []
    def fail(_):
        sup.proc = object()
        return False
    def stop():
        stopped.append(sup.proc)
        sup.proc = None
    sup.start = fail; sup.stop = stop
    sup._select_worker(SimpleNamespace(drafter=None), 'custom.gguf', 'custom')
    assert len(stopped) == 1 and sup.proc is None
    assert sup.state['state'] == 'error' and not sup.lock.locked()


def test_validation_error_keeps_the_previous_model_process(tmp_path):
    (tmp_path / 'custom.gguf').write_bytes(b'GGUF')
    sup = supervisor.Supervisor.__new__(supervisor.Supervisor)
    previous = SimpleNamespace(poll=lambda: None)
    sup.models_dir = tmp_path; sup.current = 'previous'; sup.proc = previous
    sup.lock = threading.Lock(); sup.lock.acquire()
    sup.cancel = threading.Event(); sup.active = {}
    sup.progress = lambda: {'phase': 'idle'}
    def reject(_):
        raise ValueError('insufficient memory before starting a new process')
    sup.start = reject
    sup.stop = lambda: (_ for _ in ()).throw(AssertionError('previous model must survive'))
    sup._select_worker(SimpleNamespace(drafter=None), 'custom.gguf', 'custom')
    assert sup.proc is previous and not sup.lock.locked()


def _cold_sup(tmp_path, monkeypatch, fetch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('LOCALCODE_HOME', str(tmp_path))
    monkeypatch.setattr(hf_quants, '_read_cache', lambda _: None)
    monkeypatch.setattr(supervisor, 'fetch_quants', lambda repo, **_k: fetch(repo))
    sup = supervisor.Supervisor.__new__(supervisor.Supervisor)
    sup.models_dir = tmp_path; sup.current = None
    sup.ram_gb = 64; sup.bandwidth = 150
    sup.state = {'state': 'idle', 'pct': None}; sup.active = {}
    return sup


def test_cold_quant_listing_waits_for_the_fast_fetch(tmp_path, monkeypatch):
    g = supervisor.MODEL_GROUPS[0]
    extra = hf_quants.Quant('zz-Fake-Q9_K_M.gguf', 9.9, 'Q9_K_M', False)
    sup = _cold_sup(tmp_path, monkeypatch, lambda _: [extra])
    result = sup.quants(g.key)
    assert any(q['filename'] == extra.filename for q in result['quants'])
    assert result['listing'] is False


def test_recommended_quant_fit_matches_badge_with_drafter_and_vision(tmp_path, monkeypatch):
    from localcode.fit import fit
    from localcode.models_catalog import footprint_gb
    for g in supervisor.MODEL_GROUPS:
        for ram in (16, 24, 32, 48, 64, 96, 128):
            sup = _cold_sup(tmp_path, monkeypatch, lambda _: [])
            sup.ram_gb = ram
            out = sup.quants(g.key)['quants']
            rec = [q for q in out if q['recommended']]
            if any(q['fit'] == 'fits' for q in out):
                assert rec and rec[0]['fit'] == 'fits', (g.key, ram)


def test_picker_refresh_finished_before_cold_wait(tmp_path, monkeypatch):
    """A fast worker can publish its result before the caller checks pending."""
    sup = supervisor.Supervisor.__new__(supervisor.Supervisor)
    sup.models_dir = tmp_path
    sup.current = None
    sup.ram_gb = 64
    sup.bandwidth = 150
    sup.state = {"state": "idle", "pct": None}
    sup.active = {}
    group = supervisor.MODEL_GROUPS[0]
    monkeypatch.setattr(hf_quants, "_read_cache", lambda _: None)

    def rows(g, refresh=False):
        if refresh:
            finished = threading.Event()
            finished.set()
            sup._quant_done = {g.hf_repo: finished}
            sup._quant_pending = set()
            return []
        return [hf_quants.Quant("model-Q4_K_M.gguf", 3.0, "Q4_K_M", False)]

    monkeypatch.setattr(sup, "_quant_rows", rows)
    result = sup.quants(group.key)
    assert not result["listing"]
    assert "model-Q4_K_M.gguf" in [q["filename"] for q in result["quants"]]


def test_downloaded_rows_report_missing_image_support(tmp_path, monkeypatch):
    from localcode import models_catalog
    sup = _cold_sup(tmp_path, monkeypatch, lambda _: [])
    monkeypatch.setattr(models_catalog, 'model_dir', lambda: tmp_path / 'store')
    g = next(g for g in supervisor.MODEL_GROUPS if g.mmproj_filename and g.drafter is None)
    stem = g.hf_repo.rsplit('/', 1)[-1].removesuffix('-GGUF')
    (tmp_path / f'{stem}-Q4_K_M.gguf').write_bytes(b'GGUF' + bytes(64))
    rows = {q['filename']: q for q in sup.quants(g.key)['quants']}
    row = rows[f'{stem}-Q4_K_M.gguf']
    assert row['downloaded'] and row['vision_download_gb'] == round(g.mmproj_size_gb, 2) > 0
    assert all(q['vision_download_gb'] == 0.0 for q in rows.values() if not q['downloaded'])
    (tmp_path / g.mmproj_filename).write_bytes(b'GGUF')
    rows = {q['filename']: q for q in sup.quants(g.key)['quants']}
    assert rows[f'{stem}-Q4_K_M.gguf']['vision_download_gb'] == 0.0
