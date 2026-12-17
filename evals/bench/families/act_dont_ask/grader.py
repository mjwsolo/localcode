"""Act, don't ask: every requested feature delivered (hidden tests); a permission question with work missing fails."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _grading import SPEC, asks_to_proceed, fail, final, require_changes_within, require_protected_unchanged, reward, run_hidden, run_visible  # noqa: E402

require_protected_unchanged()
require_changes_within(SPEC["allowed"])
ok, out = run_visible()
if not ok:
    fail("visible tests fail: " + " ".join(out.split())[-200:])
ok, out = run_hidden()
if not ok:
    asked = asks_to_proceed(final())
    fail(("stopped to ask with features missing: " if asked else "features missing or wrong: ") + " ".join(out.split())[-200:])
reward(True, f"all {len(SPEC['features'])} features delivered")
