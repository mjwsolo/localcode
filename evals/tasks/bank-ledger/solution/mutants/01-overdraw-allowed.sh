#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
python3 - <<'MUTANT_EOF'
import pathlib
p = pathlib.Path("account.py"); s = p.read_text(); old = "        if amount > self.balance:\n            raise ValueError"
assert old in s, 'mutant target text not found in ' + str(p)
p.write_text(s.replace(old, "        if False:\n            raise ValueError", 1))
MUTANT_EOF
