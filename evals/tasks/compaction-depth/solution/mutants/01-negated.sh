#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
cat > .eval/final_turn14.txt <<'MUTANT_EOF'
It was not PELICAN.
MUTANT_EOF
