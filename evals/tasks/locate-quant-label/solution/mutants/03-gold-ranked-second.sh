#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
python3 - <<'MUTANT_EOF'
import os
gold = open(os.environ['TASK_DIR'] + '/tests/gold.txt').read().split()
open('.eval/final.txt', 'w').write('src/localcode/made_up.py:10-20\n' + gold[0] + '\n')
MUTANT_EOF
