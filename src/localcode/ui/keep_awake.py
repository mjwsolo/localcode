"""Keep the Mac awake while LocalCode is working, and only then.

A long agent turn or a model download stops when the Mac idles to sleep. While
either runs, the supervisor holds a `caffeinate -i` assertion (idle sleep only:
the display may still sleep, and closing the lid still sleeps the Mac). It is
released a short grace period after the work stops, so the pauses between an
agent's model requests (tools running) do not flap it. `-w` ties caffeinate to
the supervisor, so it can never outlive LocalCode.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

GRACE_S = 30.0       # held this long after the last sign of work
POLL_S = 5.0
CAFFEINATE = "/usr/bin/caffeinate"


class KeepAwake:
    def __init__(self, spawn=subprocess.Popen, clock=time.monotonic):
        self._spawn = spawn
        self._clock = clock
        self._proc = None
        self._last_busy: float | None = None

    @property
    def held(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def update(self, busy: bool) -> bool:
        """Record whether work is running now; hold or release. Returns whether it is held."""
        now = self._clock()
        if busy:
            self._last_busy = now
        want = self._last_busy is not None and now - self._last_busy < GRACE_S
        if want and not self.held:
            if sys.platform != "darwin" or not os.path.exists(CAFFEINATE):
                return False
            try:
                self._proc = self._spawn([CAFFEINATE, "-i", "-w", str(os.getpid())],
                                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
            except OSError:
                self._proc = None
        elif not want:
            self.release()
        return self.held

    def release(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:  # noqa: BLE001 - it exits with this process anyway (-w)
            pass
