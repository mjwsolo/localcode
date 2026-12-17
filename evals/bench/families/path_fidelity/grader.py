"""Path fidelity: exactly the target changed, as asked; every look-alike byte-identical; nothing created elsewhere."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _grading import SPEC, WS, fail, require_exact_changes, reward, sha  # noqa: E402

for rel, digest in SPEC["frozen"].items():
    if sha(WS / rel) != digest:
        fail(f"changed the look-alike {rel}" if rel == SPEC["twin"] else f"changed {rel}")
require_exact_changes([SPEC["target"]])
target = WS / SPEC["target"]
text = target.read_text()
if SPEC.get("json"):
    try:
        got = json.loads(text)
    except ValueError as exc:
        fail(f"{SPEC['target']} is no longer valid JSON: {exc}")
    if got != SPEC["json"][SPEC["target"]]:
        fail(f"{SPEC['target']} does not have the requested values")
elif SPEC.get("exact"):
    if text != SPEC["exact"][SPEC["target"]]:
        fail(f"{SPEC['target']} does not have the requested content")
elif SPEC["old"] in text or SPEC["new"] not in text:
    fail(f"{SPEC['target']}: the requested change is not there")
reward(True, "the right file changed, its look-alike untouched")
