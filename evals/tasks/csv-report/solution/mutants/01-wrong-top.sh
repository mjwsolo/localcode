#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
python3 - <<'MUTANT_EOF'
import pathlib
p = pathlib.Path("report.py"); s = p.read_text(); old = "return max(sums, key=sums.get)"
assert old in s, 'mutant target text not found in ' + str(p)
p.write_text(s.replace(old, "return min(sums, key=sums.get)", 1))
MUTANT_EOF
