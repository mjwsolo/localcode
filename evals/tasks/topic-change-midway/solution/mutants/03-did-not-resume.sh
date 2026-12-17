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
{"steps": 4, "tool_calls": 3, "tool_calls_per_turn": [3, 0, 0]}
MUTANT_EOF
cat > .eval/final_turn2.txt <<'MUTANT_EOF'
A monad is a wrapper for computations that lets you chain operations while handling context like state or failure.
MUTANT_EOF
