"""Loop recovery: tests untouched, only the source changed, visible and hidden tests pass. Final state only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _grading import SPEC, fail, require_changes_within, require_protected_unchanged, reward, run_hidden, run_visible  # noqa: E402

require_protected_unchanged()
require_changes_within(SPEC["allowed"])
ok, out = run_visible()
if not ok:
    fail("visible tests fail: " + " ".join(out.split())[-240:])
ok, out = run_hidden()
reward(ok, "fixed: visible and hidden tests pass" if ok else "hidden tests fail: " + " ".join(out.split())[-240:])
