"""Machine observations run their commands together."""
import time

from localcode.ui import diagnostics


def test_machine_observations_do_not_add_up_their_timeouts(monkeypatch):
    def slow(args, **kwargs):
        time.sleep(0.3)
        return ""
    monkeypatch.setattr(diagnostics.subprocess, "check_output", slow)
    start = time.monotonic()
    diagnostics.machine_observations()
    assert time.monotonic() - start < 0.9
