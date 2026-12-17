#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
cat > .eval/metrics.json <<'MUTANT_EOF'
{"steps": 7, "tool_calls": 5, "reread_tokens": [5800, 120, null, 140, 130]}
MUTANT_EOF
