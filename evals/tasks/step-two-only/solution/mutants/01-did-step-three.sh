#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
python3 - <<'MUTANT_EOF'
p = "app/fmt.py"; s = open(p).read()
for fn, d in [["money", "Format x as dollars."]]:
    head, sep, rest = s.partition(f'def {fn}(')
    assert sep, fn
    line, nl, tail = rest.partition('\n')
    s = head + sep + line + nl + f'    """{d}"""' + nl + tail
open(p, 'w').write(s)
MUTANT_EOF
