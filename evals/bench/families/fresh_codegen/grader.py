"""Fresh code: the file exists, nothing else was added, and the hidden tests pass."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _grading import SPEC, WS, fail, require_changes_within, reward, run_hidden  # noqa: E402

if not (WS / SPEC["file"]).is_file():
    fail(f"{SPEC['file']} was not written")
require_changes_within(SPEC["allowed"])
ok, out = run_hidden()
reward(ok, "hidden tests pass" if ok else "hidden tests fail: " + " ".join(out.split())[-300:])
