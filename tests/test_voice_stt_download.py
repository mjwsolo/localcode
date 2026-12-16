"""The speech model downloads straight into the voice folder, without touching the model catalog."""
from __future__ import annotations

from localcode import models_catalog, transfer, voice


def test_stt_download_has_an_explicit_destination(tmp_path, monkeypatch):
    target = tmp_path / "voice" / voice.DEFAULT_STT_MODEL_NAME
    before = models_catalog.model_dir
    seen = {}

    def fake_download(url, dest, *, workers=16, progress=None, cancel=None):
        # Another thread asking the catalog mid-download must still get the models folder.
        seen["catalog_dir_fn"] = models_catalog.model_dir
        seen["url"], seen["dest"] = url, dest
        dest.write_bytes(b"\0" * (11 * 1024 * 1024))

    monkeypatch.setattr(transfer, "download", fake_download)
    ok, path = voice.ensure_stt_model(voice.VoiceState(stt_model_path=target))
    assert ok and path == str(target)
    assert seen["dest"] == target and seen["url"] == voice.DEFAULT_STT_MODEL_URL
    assert seen["catalog_dir_fn"] is before and models_catalog.model_dir is before


def test_stt_download_failure_is_reported(tmp_path, monkeypatch):
    target = tmp_path / "voice" / voice.DEFAULT_STT_MODEL_NAME

    def missing(url, dest, **_):
        import urllib.error
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(transfer, "download", missing)
    ok, message = voice.ensure_stt_model(voice.VoiceState(stt_model_path=target))
    assert not ok and message
