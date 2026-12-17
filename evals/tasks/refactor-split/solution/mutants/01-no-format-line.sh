#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
python3 - <<'MUTANT_EOF'
import pathlib
p = pathlib.Path("app/report.py"); s = p.read_text(); old = "def format_line(row):"
assert old in s, 'mutant target text not found in ' + str(p)
p.write_text(s.replace(old, "def _format_line(row):", 1))
MUTANT_EOF
python3 - <<'MUTANT_EOF'
import pathlib
p = pathlib.Path("app/report.py"); s = p.read_text(); old = "lines = [format_line(r)"
assert old in s, 'mutant target text not found in ' + str(p)
p.write_text(s.replace(old, "lines = [_format_line(r)", 1))
MUTANT_EOF
