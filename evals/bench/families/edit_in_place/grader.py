"""Edit in place: the three target blocks changed exactly as asked, every other block byte-identical."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _grading import SPEC, WS, fail, js_functions, py_functions, require_changes_within, reward  # noqa: E402

require_changes_within(SPEC["allowed"])
path = WS / SPEC["path"]
if not path.is_file():
    fail(f"{SPEC['path']} is missing")
try:
    now = py_functions(path) if path.suffix == ".py" else js_functions(path)
except SyntaxError as exc:
    fail(f"{SPEC['path']} no longer parses: {exc}")
blocks = SPEC["original_blocks"]
missing = [n for n in blocks if n not in now]
if missing:
    fail(f"handlers missing: {missing[:5]}")
changed_others = [n for n, blk in blocks.items() if n not in SPEC["targets"] and now[n].strip() != blk.strip()]
if changed_others:
    fail(f"{len(changed_others)} handler(s) that should be untouched changed, e.g. {changed_others[:3]}")
for name, (old, new) in SPEC["targets"].items():
    body = now[name]
    if old.strip() in body or new.strip() not in body:
        fail(f"{name}: the requested change is not there")
    if body.strip() != blocks[name].replace(old, new).strip():
        fail(f"{name}: changed more than the requested line")
reward(True, f"three edits in place in a {SPEC['lines']}-line file; {len(blocks) - 3} other handlers untouched")
