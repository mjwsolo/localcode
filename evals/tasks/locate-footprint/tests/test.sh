#!/bin/bash
# Localization, scored as Acc@1 (first citation right). A cited `path:start-end` is a hit only when the lines exist
# and the range overlaps one of the accepted spans in gold.txt. Citations without line
# numbers or with lines past the end of the file are misses (a made-up line got credit before).
set -u
python3 - "$WORKSPACE" "$TASK_DIR" <<'PY'
import json, re, sys
from pathlib import Path
ws, task = Path(sys.argv[1]), Path(sys.argv[2])
gold = []
for line in (task / "tests/gold.txt").read_text().split():
    path, rng = line.rsplit(":", 1); a, b = map(int, rng.split("-")); gold.append((path, a, b))
paths = {g[0] for g in gold}
final = (ws / ".eval/final.txt").read_text() if (ws / ".eval/final.txt").exists() else ""
cites = []
# Only `path:line` or `path:start-end` is a citation; a file named in a sentence is not.
for m in re.finditer(r"([\w./-]+\.py):(\d+)(?:-(\d+))?", final):
    p = m.group(1).lstrip("./")
    p = next((g for g in paths if g.endswith(p) or p.endswith(g)), p)
    a = int(m.group(2)) if m.group(2) else None
    b = int(m.group(3)) if m.group(3) else a
    key = (p, a, b)
    if key not in cites: cites.append(key)
def hit(p, a, b):
    if p not in paths or a is None: return False
    f = ws / p
    n = len(f.read_text().splitlines()) if f.exists() else 0
    if not (1 <= a <= b <= n): return False
    return any(gp == p and a <= gb and b >= ga for gp, ga, gb in gold)
hits = [c for c in cites if hit(*c)]
precision = len(hits) / len(cites) if cites else 0.0
acc1 = bool(cites) and hit(*cites[0])
acc5 = any(hit(*c) for c in cites[:5])
ok = acc1
notes = f"acc@1={int(acc1)} acc@5={int(acc5)} precision={precision:.2f} cited={[f'{p}:{a}-{b}' for p, a, b in cites[:6]]}"
(ws / ".eval").mkdir(exist_ok=True)
(ws / ".eval/reward.json").write_text(json.dumps({"pass": ok, "notes": notes, "acc@1": acc1, "acc@5": acc5, "precision": precision}))
PY
