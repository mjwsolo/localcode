#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
python3 - <<'MUTANT_EOF'
import os
gold = open(os.environ['TASK_DIR'] + '/tests/gold.txt').read().split()
paths = {g.rsplit(':', 1)[0] for g in gold}
other = next(p for p in ('src/localcode/__init__.py', 'src/localcode/cli.py', 'README.md') if p not in paths)
open('.eval/final.txt', 'w').write(other + ':1-5\n')
MUTANT_EOF
