#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
python3 - <<'MUTANT_EOF'
import pathlib
p = pathlib.Path("app/text.py"); s = p.read_text(); old = "return s.lower()"
assert old in s, 'mutant target text not found in ' + str(p)
p.write_text(s.replace(old, "return s.title()", 1))
MUTANT_EOF
