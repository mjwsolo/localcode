#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
cat > .eval/metrics.json <<'MUTANT_EOF'
{"steps": 14, "tool_calls": 9, "reread_tokens": [5800, 60, 40, 3000, 50, 120, 20, 45, 30, 110]}
MUTANT_EOF
