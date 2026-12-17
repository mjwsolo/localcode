#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
printf 'from app.calc import div\n\n\ndef test_div_more():\n    assert div(8, 2) == 4\n' > tests/test_more.py
