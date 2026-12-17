#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
cat > .eval/final_turn2.txt <<'MUTANT_EOF'
Monad? Let me get back to the code first.
MUTANT_EOF
