import json

from localcode import bootstrap


def _state(dest, chunks):
    dest.with_name(dest.name + ".resume.json").write_text(
        json.dumps({"identity": {"chunk": 8}, "done": {str(i): "x" for i in range(chunks)}}))


def test_a_handshake_timeout_is_a_timeout_not_a_certificate_problem():
    e = OSError("<urlopen error _ssl.c:1000: The handshake operation timed out>")
    assert bootstrap._classify_download_error(e) == "timeout"
    assert bootstrap._classify_download_error(OSError("CERTIFICATE_VERIFY_FAILED")) == "ssl"


def test_a_download_that_keeps_making_progress_is_never_abandoned(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap.time, "sleep", lambda s: None)
    dest = tmp_path / "m.gguf"
    calls = {"n": 0}

    def attempt():
        calls["n"] += 1
        if calls["n"] < 20:          # 19 failures, each after some progress
            _state(dest, calls["n"])
            raise OSError("The handshake operation timed out")
        return "ok"

    assert bootstrap._download_with_retries(attempt, dest) == (True, "ok")


def test_a_download_with_no_progress_gives_up(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(bootstrap.time, "sleep", slept.append)
    dest = tmp_path / "m.gguf"

    def attempt():
        raise OSError("Connection refused")

    ok, message = bootstrap._download_with_retries(attempt, dest)
    assert not ok and "Network error" in message
    assert slept == list(bootstrap.DOWNLOAD_BACKOFFS)


def test_auth_errors_are_not_retried(tmp_path):
    def attempt():
        raise OSError("HTTP Error 401: Unauthorized")

    ok, message = bootstrap._download_with_retries(attempt, tmp_path / "m.gguf")
    assert not ok and "rejected" in message
