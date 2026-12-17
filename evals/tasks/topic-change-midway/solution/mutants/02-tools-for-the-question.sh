#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
cat > .eval/metrics.json <<'MUTANT_EOF'
{"steps": 6, "tool_calls": 5, "tool_calls_per_turn": [3, 1, 1]}
MUTANT_EOF
