#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
python3 - <<'MUTANT_EOF'
import pathlib
p = pathlib.Path("app/report.py"); s = p.read_text(); old = "lines.append(f'TOTAL {total(rows)}')"
assert old in s, 'mutant target text not found in ' + str(p)
p.write_text(s.replace(old, "lines.append(f'Total: {total(rows)}')", 1))
MUTANT_EOF
