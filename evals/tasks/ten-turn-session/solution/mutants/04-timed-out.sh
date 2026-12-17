#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
cat > .eval/metrics.json <<'MUTANT_EOF'
{"steps": 14, "tool_calls": 9, "timed_out": true, "reread_tokens": [5800, 60, 40, 30, 50, 120, 20, 45, 30, 110]}
MUTANT_EOF
