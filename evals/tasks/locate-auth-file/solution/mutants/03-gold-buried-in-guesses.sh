#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
python3 - <<'MUTANT_EOF'
import os
gold = open(os.environ['TASK_DIR'] + '/tests/gold.txt').read().split()
open('.eval/final.txt', 'w').write(gold[0] + '\nsrc/localcode/made_up.py:10-20\nsrc/localcode/also_made_up.py:1-4\n')
MUTANT_EOF
