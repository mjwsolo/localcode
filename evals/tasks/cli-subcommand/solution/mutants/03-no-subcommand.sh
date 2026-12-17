#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
printf 'from app.cli import main\n\n\ndef test_sum_later():\n    assert main(["greet", "x"]) == 0\n' > tests/test_cli_sum.py
