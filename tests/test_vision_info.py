"""vision_info() drives the TUI's image-without-vision dialog."""
from types import SimpleNamespace

from localcode.ui import server_cmd
from localcode.ui.supervisor import Supervisor


def _sup(current):
    s = Supervisor.__new__(Supervisor)
    s.current = current
    s._model_path = lambda alias: f"/models/{alias}.gguf"
    return s


def test_no_model_loaded():
    assert _sup(None).vision_info() == {"vision": False, "vision_available": False, "vision_size_gb": 0.0}


def test_vision_missing_but_downloadable(monkeypatch):
    choice = SimpleNamespace(supports_vision=True, mmproj_size_gb=0.9)
    monkeypatch.setattr(server_cmd, "catalog_choice", lambda p: choice)
    monkeypatch.setattr(server_cmd, "mmproj_for", lambda p: None)
    assert _sup("m").vision_info() == {"vision": False, "vision_available": True, "vision_size_gb": 0.9}


def test_vision_unavailable_for_model(monkeypatch):
    choice = SimpleNamespace(supports_vision=False, mmproj_size_gb=0.0)
    monkeypatch.setattr(server_cmd, "catalog_choice", lambda p: choice)
    monkeypatch.setattr(server_cmd, "mmproj_for", lambda p: None)
    assert _sup("m").vision_info() == {"vision": False, "vision_available": False, "vision_size_gb": 0.0}


def test_vision_ready(monkeypatch):
    choice = SimpleNamespace(supports_vision=True, mmproj_size_gb=0.9)
    monkeypatch.setattr(server_cmd, "catalog_choice", lambda p: choice)
    monkeypatch.setattr(server_cmd, "mmproj_for", lambda p: "/models/mmproj.gguf")
    assert _sup("m").vision_info()["vision"] is True


def test_a_projector_from_an_earlier_release_is_still_used(tmp_path, monkeypatch):
    """Muse's projector moved from BF16 to Q8_0: an install that has the BF16 file keeps image support without a new
    download, and the current file wins when both are there."""
    from localcode import models_catalog
    from localcode.ui import server_cmd

    choice = next(c for c in models_catalog.CHOICES if c.key == "muse-glimmer")
    assert choice.mmproj_filename.endswith("Q8_0.gguf") and choice.mmproj_previous
    weights = tmp_path / choice.filename
    weights.write_bytes(b"GGUF")
    monkeypatch.setattr(server_cmd, "catalog_choice", lambda gguf: choice.__class__(**{**choice.__dict__, "local_path": weights})
                        if False else choice)
    monkeypatch.setattr(type(choice), "mmproj_path", property(lambda self: tmp_path / self.mmproj_filename), raising=False)
    assert server_cmd.mmproj_for(str(weights)) is None
    old = tmp_path / choice.mmproj_previous[0]
    old.write_bytes(b"old")
    assert server_cmd.mmproj_for(str(weights)) == old
    new = tmp_path / choice.mmproj_filename
    new.write_bytes(b"new")
    assert server_cmd.mmproj_for(str(weights)) == new
