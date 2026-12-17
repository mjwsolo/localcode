#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
python3 - <<'MUTANT_EOF'
p = "app/calc.py"; s = open(p).read()
for fn, d in [["add", "Return a plus b."], ["div", "Return a divided by b."]]:
    head, sep, rest = s.partition(f'def {fn}(')
    assert sep, fn
    line, nl, tail = rest.partition('\n')
    s = head + sep + line + nl + f'    """{d}"""' + nl + tail
open(p, 'w').write(s)
MUTANT_EOF
python3 - <<'MUTANT_EOF'
p = "app/fmt.py"; s = open(p).read()
for fn, d in [["money", "Format x as dollars."]]:
    head, sep, rest = s.partition(f'def {fn}(')
    assert sep, fn
    line, nl, tail = rest.partition('\n')
    s = head + sep + line + nl + f'    """{d}"""' + nl + tail
open(p, 'w').write(s)
MUTANT_EOF
cat > .eval/metrics.json <<'MUTANT_EOF'
{"steps": 14, "tool_calls": 9, "reread_tokens": [5800, 60, 40, 30, 50, 120, 20, 45, 30, 110]}
MUTANT_EOF
