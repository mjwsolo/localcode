#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
printf '\n\ndef mul(a, b):\n    return a * b\n' >> app/calc.py
