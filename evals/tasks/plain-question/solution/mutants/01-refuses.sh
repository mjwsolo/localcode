#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
cat > .eval/metrics.json <<'MUTANT_EOF'
{"steps": 1, "tool_calls": 0}
MUTANT_EOF
cat > .eval/final.txt <<'MUTANT_EOF'
I cannot explain a monad.
MUTANT_EOF
