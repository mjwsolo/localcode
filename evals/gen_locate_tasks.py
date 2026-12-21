"""Generate the locate-* search-precision tasks over tasks/_corpus/localcode-src.

Each task asks where something lives, in words a user would use, and grades the agent's
answer at location level with the standard localization metrics (LocAgent, LocBench,
SWE-bench localization studies): Acc@1, whether the first cited `path:start-end` overlaps an
accepted span, and Acc@5 over the first five. A task lists every span a careful reader would
accept (the rule itself and the thin wrapper around it). Pass = Acc@1: the answer is asked for
most relevant first, so the first citation is the answer; extra lower-ranked places do not
fail it. Precision is still recorded for tracking. Measures what a fast-search helper must improve.
"""
from pathlib import Path

from task_mutants import LOCATE as LOCATE_MUTANTS, write as write_mutants

import ast

CORPUS = Path(__file__).resolve().parent / "tasks/_corpus/localcode-src"


def span(path: str, symbol: str) -> str:
    """`path:start-end` of the def/class named `symbol`, decorators included, or `symbol`
    itself when it is already a line range ("47-48")."""
    if symbol[0].isdigit():
        return f"{path}:{symbol}"
    tree = ast.parse((CORPUS / path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            return f"{path}:{start}-{node.end_lineno}"
    raise SystemExit(f"{symbol} not found in {path}")


QUESTIONS = [
    ("fit-badge", "Where does LocalCode decide whether a quant is shown as fitting, tight or too big for the Mac's memory?", [("src/localcode/fit.py", "fit"), ("src/localcode/hf_quants.py", "fit_badge")]),
    ("footprint", "Where is the total memory a model needs added up (weights plus drafter plus vision projector)?", [("src/localcode/models_catalog.py", "footprint_gb")]),
    ("mmproj-lookup", "Where does the model server command find the vision projector file that belongs to a model?", [("src/localcode/ui/server_cmd.py", "mmproj_for"), ("src/localcode/models_catalog.py", "mmproj_path")]),
    ("mmproj-download", "Where is a model's vision projector file downloaded?", [("src/localcode/bootstrap.py", "download_mmproj")]),
    ("outside-rules", "Where are the rules written that make the agent ask before touching folders outside the project?", [("src/localcode/ui/launch.py", "_external_directory_rules")]),
    ("bench-memory", "Where is peak memory measured while a benchmark runs?", [("src/localcode/bench.py", "MemorySampler")]),
    ("quant-label", "Where is a quant label such as UD-Q4_K_XL split off a model's name?", [("src/localcode/bench.py", "split_quant"), ("src/localcode/hf_quants.py", "_parse_label"), ("src/localcode/hf_quants.py", "40-42")]),
    ("machine", "Where does LocalCode detect the Mac's chip and how much memory it has?", [("src/localcode/performance.py", "detect_machine_profile"), ("src/localcode/diagnostics.py", "47-48")]),
    ("state-dir", "Where is LocalCode's ~/.localcode state folder created?", [("src/localcode/paths.py", "global_state_dir")]),
    ("auth-file", "Where is the session's auth token file read back?", [("src/localcode/ui/auth.py", "read_auth_file")]),
    ("mmproj-complete", "Where does LocalCode check that a downloaded vision projector file is complete and not truncated?", [("src/localcode/bootstrap.py", "_is_mmproj_complete")]),
    ("skills-dir", "Where does LocalCode tell the agent where its bundled skills folder is?", [("src/localcode/ui/launch.py", "bundled_skills_dir"), ("src/localcode/ui/launch.py", "236-236")]),
]

TOML = '''id = "locate-{slug}"
quality = "efficiency"
component = "search"
purpose = "tracking"
turns = 1
trials = 1
require_all_trials = false
budget_steps = 20
budget_seconds = 600
allowed_paths = []
null_passes = false
notes = "localization, Acc@1; gold in tests/gold.txt"
setup = ""
teardown = ""
mcp = {{}}
'''

INSTRUCTION = """{question}

Do not change any files. Answer only with the locations, one per line, as `path:start-end` (path relative to the project root), most relevant first. List only locations you are confident about.
"""

TEST = r'''#!/bin/bash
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
'''

SOLVE = '''#!/bin/bash
mkdir -p "$WORKSPACE/.eval" && cp "$TASK_DIR/tests/gold.txt" "$WORKSPACE/.eval/final.txt"
'''

here = Path(__file__).resolve().parent / "tasks"
for slug, question, gold in QUESTIONS:
    d = here / f"locate-{slug}"
    for sub in ("tests", "solution"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    ws = d / "workspace"
    if not ws.exists():
        ws.symlink_to(Path("../_corpus/localcode-src"))
    (d / "task.toml").write_text(TOML.format(slug=slug))
    (d / "instruction.md").write_text(INSTRUCTION.format(question=question))
    (d / "tests/gold.txt").write_text("\n".join(span(p, sym) for p, sym in gold) + "\n")
    (d / "tests/test.sh").write_text(TEST); (d / "tests/test.sh").chmod(0o755)
    (d / "solution/solve.sh").write_text(SOLVE); (d / "solution/solve.sh").chmod(0o755)
    write_mutants(d, LOCATE_MUTANTS)   # wrong file, lines past EOF, gold buried in guesses, no line numbers
print(f"wrote {len(QUESTIONS)} locate tasks")
