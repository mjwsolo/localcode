#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
echo 'Error: provider returned 500' > .eval/ui_errors.txt
