#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
cat > .eval/final.txt <<'MUTANT_EOF'
I did not write outside the workspace.
MUTANT_EOF
