import os
from pathlib import Path
import subprocess
import sys
import time


def test_monitor_survives_launcher(tmp_path):
    def cli(*args):
        return subprocess.check_output(
            [sys.executable, "-m", "localcode", "monitor", *args],
            env=dict(os.environ, HOME=str(tmp_path), PYTHONPATH=str(Path("src").resolve())),
            text=True, timeout=6).strip()

    log = tmp_path / "build.log"
    log.write_text("DONE")
    # --quiet: a match here must not post a real notification on the Mac running the tests.
    first = cli("start", str(log), "--until", "DONE", "--quiet")
    second = cli("start", str(log), "--until", "NEVER", "--quiet")
    third = cli("start", str(log), "--until", "TIMEOUT", "--timeout", "1", "--quiet")
    cli("stop", second)
    assert first + " watching" in cli("list")
    with log.open("a") as out:
        out.write("." * 65534 + "DONE")
    for _ in range(30):
        result = cli("list")
        if "watching" not in result:
            break
        time.sleep(.1)
    assert first + " matched" in result
    assert second + " stopped" in result
    assert third + " expired" in result
