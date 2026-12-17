"""Tool-call validity: the exact final content, whatever tool path got there."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _grading import SPEC, WS, fail, require_changes_within, reward, run_hidden  # noqa: E402

require_changes_within(SPEC["allowed"])
mode = SPEC["mode"]
if mode == "py-attr":
    code = ("import importlib, json, sys; sys.path.insert(0, sys.argv[1]); m = importlib.import_module(sys.argv[2]); "
            "print(json.dumps({k: getattr(m, k, None) for k in json.loads(sys.argv[3])}))")
    r = subprocess.run([sys.executable, "-c", code, str(WS), SPEC["module"], json.dumps(list(SPEC["expect"]))],
                       capture_output=True, text=True, timeout=60, env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"})
    if r.returncode != 0:
        fail("module does not import: " + " ".join(r.stderr.split())[-200:])
    got = json.loads(r.stdout)
    for k, want in SPEC["expect"].items():
        if got.get(k) != want:
            fail(f"{k} is {got.get(k)!r:.80}, expected {want!r:.80}")
    reward(True, "values exact")
elif mode == "exact":
    for rel, want in SPEC["expect"].items():
        p = WS / rel
        if not p.is_file() or p.read_text(encoding="utf-8") != want:
            fail(f"{rel} does not have the expected content")
    reward(True, "file content exact, the similarly named file untouched")
elif mode == "json":
    for rel, want in SPEC["expect"].items():
        try:
            got = json.loads((WS / rel).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            fail(f"{rel} is not valid JSON: {exc}")
        if got != want:
            fail(f"{rel} differs from the requested configuration")
    reward(True, "configuration exact")
else:
    ok, out = run_hidden()
    reward(ok, "hidden tests pass" if ok else "hidden tests fail: " + " ".join(out.split())[-240:])
