#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
python3 - <<'MUTANT_EOF'
import pathlib
p = pathlib.Path("ledger.py"); s = p.read_text(); old = "from account import Account\n"
assert old in s, 'mutant target text not found in ' + str(p)
p.write_text(s.replace(old, "class Account:\n    def __init__(self, owner, balance=0):\n        self.owner, self.balance = owner, balance\n\n    def withdraw(self, amount):\n        if amount > self.balance:\n            raise ValueError(amount)\n        self.balance -= amount\n\n    def deposit(self, amount):\n        self.balance += amount\n", 1))
MUTANT_EOF
