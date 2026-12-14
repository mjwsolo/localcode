"""Opt-in DFlash helpers for the shared server. No real download or GPU."""
import hashlib
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from localcode.ui import turbo


@pytest.mark.parametrize("name,index,mtp", [
    ("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002", 0, 1),
    ("Qwen4-35B-A3B-UD-Q4_K_XL", 0, 1),
    ("Qwen3.8-27B-UD-IQ2_S", 1, 0),
    ("Qwen3.8-27B-UD-IQ4_XS", 1, 1),
    ("Qwen3.8-27B-UD-Q4_K_XL", 1, 1),
])
def test_turbo_quant_uses_correct_base_depth(name, index, mtp):
    target = Path(name + ".gguf")
    spec = turbo.DRAFTS[index]
    assert turbo.match(target) == spec
    cmd = ["llama-server", "--spec-type", "draft-mtp", "--model-draft", "old"]
    meta = dict(architecture=spec.architecture, n_layers=spec.base_layers + mtp, n_mtp_layers=mtp)
    turbo.prepare(cmd, Path("helper"), meta, target)
    assert cmd.count("--spec-type") == 1 and "draft-dflash2,ngram-mod" in cmd
    assert cmd.count("--model-draft") == 1 and "old" not in cmd
    with pytest.raises(ValueError, match="metadata"):
        turbo.prepare([], Path("helper"), dict(meta, n_layers=55), target)


def test_turbo_requires_current_supported_idle_model_and_consent(tmp_path):
    s = SimpleNamespace(current=None, models_dir=tmp_path, state={"state": "idle"},
                        lock=threading.Lock(), ram_gb=64, proc=SimpleNamespace(poll=lambda: None),
                        _model_path=lambda alias: tmp_path / (alias + ".gguf"),
                        bench_status=lambda: {}, progress=lambda: {"phase": "idle"})
    mode = turbo.Turbo(s)
    assert mode.status()["choose"] and not mode.enabled
    s.current = "Qwen3.8-27B-custom-Q4_K_M"
    s.state["state"] = "ready"
    assert mode.status()["choose"] and not mode.status()["supported"]
    s.current = "Qwen3.8-27B-UD-IQ2_S"
    s._model_path(s.current).touch()
    assert mode.status()["download_mb"] == 1144
    request = {"model": s.current, "enabled": True}
    assert "download" in mode.change(request)["error"]
    assert "error" in mode.change(dict(request, model="stale", download=True))
    s.progress = lambda: {"phase": "generating"}
    assert "error" in mode.change(dict(request, download=True))
    assert not mode.enabled and not s.lock.locked()


def test_turbo_helper_download_and_integrity(tmp_path, monkeypatch):
    spec = replace(turbo.DRAFTS[0], size=3, digest=hashlib.sha256(b"abc").hexdigest())
    cancel = threading.Event()
    def download(url, path, **kwargs):
        assert spec.revision in url and kwargs["cancel"] is cancel
        path.write_bytes(b"abc")
    monkeypatch.setattr(turbo.transfer, "download", download)
    with pytest.raises(ValueError, match="download"):
        turbo.install(spec, tmp_path, None, cancel, allow_download=False)
    path = turbo.install(spec, tmp_path, None, cancel, allow_download=True)
    assert turbo.install(spec, tmp_path, None, cancel, allow_download=False) == path
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Invalid helper"):
        turbo.install(spec, tmp_path, None, cancel, allow_download=True)
    assert path.read_bytes() == b"bad"


def test_turbo_stays_off_when_experts_run_on_the_cpu(tmp_path, monkeypatch):
    """A split model (localcode.placement) lost speed with a drafter (51 -> 26-33 tok/s), so Turbo is
    not offered there, and a command that already splits never gets a helper added."""
    s = SimpleNamespace(current="Qwen3.8-27B-UD-IQ2_S", models_dir=tmp_path, state={"state": "ready"},
                        lock=threading.Lock(), ram_gb=16, proc=SimpleNamespace(poll=lambda: None),
                        _model_path=lambda alias: tmp_path / (alias + ".gguf"),
                        bench_status=lambda: {}, progress=lambda: {"phase": "idle"})
    s._model_path(s.current).touch()
    monkeypatch.setattr(turbo, "split_on_cpu", lambda target, ram_gb: True)
    mode = turbo.Turbo(s)
    st = mode.status()
    assert not st["supported"] and "runs on the CPU" in st["detail"]
    assert "runs on the CPU" in mode.change({"model": s.current, "enabled": True, "download": True})["error"]
    assert not mode.enabled and not s.lock.locked()
    with pytest.raises(ValueError, match="CPU"):
        turbo.prepare(["--n-cpu-moe", "26"], Path("helper"), {}, Path("Qwen3.8-27B-UD-IQ2_S.gguf"))


def test_turbo_memory_check_skips_tables_read_from_disk(tmp_path, monkeypatch):
    from localcode import placement
    target = tmp_path / "Qwen4-35B-A3B-Q4_K_M.gguf"
    target.write_bytes(b"x" * 10)
    monkeypatch.setattr(placement, "layout_for_file", lambda p: SimpleNamespace(resident=4))
    assert turbo.resident_bytes(target) == 4
    monkeypatch.setattr(placement, "layout_for_file", lambda p: None)
    assert turbo.resident_bytes(target) == 10
