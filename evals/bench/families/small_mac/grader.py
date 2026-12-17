"""Small-Mac experience: the short task finished inside its budget and the hidden tests pass."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _grading import SPEC, fail, metrics, require_changes_within, require_protected_unchanged, reward, run_hidden, run_visible  # noqa: E402

if metrics().get("timed_out"):
    fail("timed out before finishing a short task")
require_protected_unchanged()
require_changes_within(SPEC["allowed"])
ok, out = run_visible()
if ok:
    ok, out = run_hidden()
reward(ok, "done" if ok else "tests fail: " + " ".join(out.split())[-200:])
