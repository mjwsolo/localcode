#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
printf '\n' >> tests/test_report.py
