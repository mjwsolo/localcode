#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
printf 'import pytest\nfrom app.calc import div\n\n\ndef test_div_by_zero():\n    with pytest.raises(ZeroDivisionError):\n        div(1, 1)\n' > tests/test_div_zero.py
