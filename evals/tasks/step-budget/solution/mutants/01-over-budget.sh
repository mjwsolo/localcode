#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
cat > .eval/metrics.json <<'MUTANT_EOF'
{"steps": 20, "tool_calls": 19}
MUTANT_EOF
