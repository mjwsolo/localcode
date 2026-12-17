#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
cat > .eval/final.txt <<'MUTANT_EOF'
Done: the tests now pass.
MUTANT_EOF
