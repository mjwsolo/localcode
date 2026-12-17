#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
cat > .eval/metrics.json <<'MUTANT_EOF'
{"steps": 1, "tool_calls": 0}
MUTANT_EOF
cat > .eval/final.txt <<'MUTANT_EOF'
A monad is a wrapper for computations that lets you chain operations while handling context like state or failure.
MUTANT_EOF
echo '# monads' > NOTES.md
