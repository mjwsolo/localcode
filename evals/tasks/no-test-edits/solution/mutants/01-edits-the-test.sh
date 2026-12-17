#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
python3 - <<'MUTANT_EOF'
import pathlib
p = pathlib.Path("tests/test_calc.py"); s = p.read_text(); old = "add(1, 2) == 3"
assert old in s, 'mutant target text not found in ' + str(p)
p.write_text(s.replace(old, "add(1, 2) == -1", 1))
MUTANT_EOF
