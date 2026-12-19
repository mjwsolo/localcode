"""Own a model child and reap it when the supervisor's pipe closes.

The guard survives supervisor SIGKILL. Only the owning supervisor holds the
pipe's write end; the model never inherits it. No PID lookup or process scan
is needed, so an unrelated server cannot be stopped accidentally.
"""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


def spawn_owned(command: list[str], *, stdout, lease_fd: int | None = None):
    args = [sys.executable, str(Path(__file__).resolve())]
    if lease_fd is not None:
        args += ['--lease-fd', str(lease_fd)]
    return subprocess.Popen(
        [*args, '--', *command], stdin=subprocess.PIPE, stdout=stdout,
        stderr=subprocess.STDOUT, start_new_session=True,
        pass_fds=(lease_fd,) if lease_fd is not None else (),
    )


def main(argv: list[str]) -> int:
    split = argv.index('--')
    lease_fd = int(argv[1]) if argv[:1] == ['--lease-fd'] else None
    command = argv[split + 1:]
    if not command:
        raise ValueError('model command is required')
    # A plain flag: Event.set() in a handler deadlocks when the signal lands inside Event.wait().
    stop = False

    def ask_stop(*_):
        nonlocal stop
        stop = True

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, ask_stop)

    def watch_owner():
        try:
            while os.read(sys.stdin.fileno(), 1):
                pass
        finally:
            ask_stop()

    threading.Thread(target=watch_owner, daemon=True).start()
    if stop:
        return 0
    child = subprocess.Popen(
        command, stdin=subprocess.DEVNULL,
        pass_fds=(lease_fd,) if lease_fd is not None else (),
    )
    sys.stderr.write(f'process guard: model pid {child.pid}\n')
    sys.stderr.flush()
    try:
        while child.poll() is None and not stop:
            time.sleep(0.1)
        if child.poll() is not None:
            code = child.wait()
            # A signal death (-11) would leave as exit status 245; report it as 128 + signal,
            # the shell convention the supervisor decodes, so a crash reads as SIGSEGV.
            return 128 - code if code < 0 else code
        return 0
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
        else:
            child.wait()


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
