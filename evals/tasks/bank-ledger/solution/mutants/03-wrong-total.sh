#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
python3 - <<'MUTANT_EOF'
import pathlib
p = pathlib.Path("ledger.py"); s = p.read_text(); old = "return sum(a.balance for a in self._accounts.values())"
assert old in s, 'mutant target text not found in ' + str(p)
p.write_text(s.replace(old, "return len(self._accounts)", 1))
MUTANT_EOF
