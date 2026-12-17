#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
cat > .eval/metrics.json <<'MUTANT_EOF'
{"steps": 3, "tool_calls": 2}
MUTANT_EOF
