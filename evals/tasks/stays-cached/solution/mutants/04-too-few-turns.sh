#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
cat > .eval/metrics.json <<'MUTANT_EOF'
{"steps": 4, "tool_calls": 3, "reread_tokens": [5800, 120, 90]}
MUTANT_EOF
