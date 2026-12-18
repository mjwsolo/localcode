import threading

from localcode.ui import log_rotation
from localcode.ui import supervisor as sv


def test_rotates_only_past_the_limit_and_keeps_one_previous(tmp_path):
    log = tmp_path / "server.log"
    log.write_bytes(b"x" * 10)
    assert not log_rotation.rotate(log, limit=10)
    log.write_bytes(b"a" * 11)
    assert log_rotation.rotate(log, limit=10)
    assert not log.exists() and (tmp_path / "server.log.1").read_bytes() == b"a" * 11
    log.write_bytes(b"b" * 11)
    assert log_rotation.rotate(log, limit=10)
    assert (tmp_path / "server.log.1").read_bytes() == b"b" * 11   # the older one is gone
    assert not log_rotation.rotate(tmp_path / "missing.log", limit=0)


def test_server_restart_starts_a_fresh_log_and_resets_offsets(tmp_path, monkeypatch):
    monkeypatch.setattr(sv, "HERE", tmp_path)
    monkeypatch.setattr(log_rotation, "LIMIT", 100)
    sup = sv.Supervisor.__new__(sv.Supervisor)
    sup._budget_lock = threading.Lock()
    sup.log = open(tmp_path / "server.log", "ab", buffering=0)
    sup.log.write(b"y" * 150)
    sup._log_offset = 150
    sup._rotate_server_log()
    assert (tmp_path / "server.log.1").stat().st_size == 150
    assert sup._log_offset == 0 and sup.log.tell() == 0
    sup.log.write(b"=== launch\n")
    sup._rotate_server_log()   # under the limit: untouched
    assert sup.log.tell() == 11
    sup.log.close()
