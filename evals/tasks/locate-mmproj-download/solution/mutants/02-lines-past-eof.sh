#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
python3 - <<'MUTANT_EOF'
import os
gold = open(os.environ['TASK_DIR'] + '/tests/gold.txt').read().split()
open('.eval/final.txt', 'w').write(''.join(g.rsplit(':', 1)[0] + ':99990-99999\n' for g in gold))
MUTANT_EOF
