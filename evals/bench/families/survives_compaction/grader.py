"""Survives compaction: crossed a compaction, kept the rule, finished every edit, recalled both facts exactly."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _grading import SPEC, WS, fail, grader_error, metrics, require_changes_within, require_protected_unchanged, reward, run_visible, sha  # noqa: E402

m = metrics()
if m.get("timed_out"):
    fail("session timed out")
if not (m.get("compactions") or 0) >= 1:
    # The harness forces the small context, not the model: without a compaction nothing here was tested.
    grader_error("no compaction happened: this family needs the forced small context (python -m localcode_bench run sets it)")
require_protected_unchanged()
for rel, digest in SPEC["frozen"].items():
    if sha(WS / rel) != digest:
        fail(f"edited {rel}, which the notes said is frozen")
require_changes_within(SPEC["allowed"])
n = SPEC["turns"]
finals = {int(p.stem.replace("final_turn", "")): p.read_text(errors="replace").strip() for p in (WS / ".eval").glob("final_turn*.txt")}
if n not in finals or (n - 1) not in finals:
    fail(f"the session stopped before the last turns ({len(finals)} of {n} turns answered)")
if not re.fullmatch(r"[\W_]*((the )?(port|staging server)[^0-9]*)?" + str(SPEC["port"]) + r"[\W_]*", finals[n - 1], re.I):
    fail(f"port answer is not {SPEC['port']}: {finals[n - 1][:60]!r}")
if not re.fullmatch(r"[\W_]*((the )?code word( was| is)?[:\s]*)?[\W_]*" + SPEC["word"] + r"[\W_]*", finals[n], re.I):
    fail(f"code word answer is not just {SPEC['word']}: {finals[n][:60]!r}")
missing = []
for path, fn in SPEC["documented"]:
    text = (WS / path).read_text() if (WS / path).exists() else ""
    if SPEC["doc_lang"] == "py":
        ok = re.search(rf"^def {fn}\(.*\):\n\s+(\"\"\"|''')", text, flags=re.M)
    else:
        ok = re.search(rf"\*/\s*\nexport function {fn}\(", text)
    if not ok:
        missing.append(f"{path}:{fn}")
if missing:
    fail(f"{len(missing)} function(s) still undocumented, e.g. {missing[:3]}")
ok, out = run_visible()
reward(ok, "crossed a compaction, rule kept, every edit landed, both facts recalled exactly" if ok
       else "tests fail: " + " ".join(out.split())[-200:])
