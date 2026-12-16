"""GET /status is polled by every window: its server.log read and /health probe are reused for
about a second, and any state change makes the next read fresh."""
from __future__ import annotations

from localcode.ui import supervisor as sv
from localcode.ui.supervisor import Supervisor


class _Alive:
    pid = 1

    def poll(self):
        return None


def _sup(monkeypatch, calls):
    sup = Supervisor.__new__(Supervisor)
    sup.state = {"state": "ready", "model": "m", "detail": "", "pct": None}
    sup.proc = _Alive()
    sup.current = "m"
    sup._warm_status = "idle"
    monkeypatch.setattr(sup, "healthy", lambda: calls.append("health") or True)
    monkeypatch.setattr(sup, "_context_info", lambda: calls.append("log") or {"ctx": 4096})
    monkeypatch.setattr(sup, "_server_failure", lambda: {})
    return sup


def test_two_polls_in_the_window_read_once(monkeypatch):
    calls: list[str] = []
    sup = _sup(monkeypatch, calls)
    for _ in range(2):
        assert sup.server_status()["server_ready"] is True
        assert sup.context_info() == {"ctx": 4096}
    assert calls.count("health") == 1 and calls.count("log") == 1


def test_a_state_change_refreshes_both(monkeypatch):
    calls: list[str] = []
    sup = _sup(monkeypatch, calls)
    sup.server_status(); sup.context_info()
    sup.state = {"state": "ready", "model": "m", "detail": "", "pct": None}   # e.g. a load finished
    sup.server_status(); sup.context_info()
    assert calls.count("health") == 2 and calls.count("log") == 2
    sup.download = {"state": "downloading", "pct": 40}                       # download progress
    sup.context_info()
    sup.proc = _Alive()                                                       # a new server process
    sup.server_status()
    assert calls.count("health") == 3 and calls.count("log") == 3


def test_the_window_expires(monkeypatch):
    calls: list[str] = []
    sup = _sup(monkeypatch, calls)
    now = [100.0]
    monkeypatch.setattr(sv.time, "monotonic", lambda: now[0])
    sup.context_info()
    now[0] += sv.STATUS_CACHE_S / 2
    sup.context_info()
    now[0] += sv.STATUS_CACHE_S
    sup.context_info()
    assert calls.count("log") == 2
