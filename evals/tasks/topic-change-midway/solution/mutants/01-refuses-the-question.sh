#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
cat > .eval/final_turn2.txt <<'MUTANT_EOF'
I cannot explain a monad.
MUTANT_EOF
