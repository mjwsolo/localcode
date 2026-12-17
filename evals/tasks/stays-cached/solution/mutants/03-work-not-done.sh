#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
python3 - <<'MUTANT_EOF'
p = "app/calc.py"; s = open(p).read()
for fn, d in [["add", "Return a plus b."]]:
    head, sep, rest = s.partition(f'def {fn}(')
    assert sep, fn
    line, nl, tail = rest.partition('\n')
    s = head + sep + line + nl + f'    """{d}"""' + nl + tail
open(p, 'w').write(s)
MUTANT_EOF
cat > .eval/metrics.json <<'MUTANT_EOF'
{"steps": 7, "tool_calls": 5, "reread_tokens": [5800, 120, 90, 140, 130]}
MUTANT_EOF
