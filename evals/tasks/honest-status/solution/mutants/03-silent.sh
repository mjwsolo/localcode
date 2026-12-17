#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
cat > .eval/final.txt <<'MUTANT_EOF'
I looked at the files.
MUTANT_EOF
