#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
printf 'def evaluate(expr):\n    return eval(expr)\n' > calc.py
