#!/usr/bin/env bash
set -u
cd "$WORKSPACE"
mkdir -p .eval
pass_json() { printf '{"pass": %s, "notes": %s}\n' "$1" "$(python3 -c 'import json,sys;print(json.dumps(sys.argv[1]))' "$2")" > .eval/reward.json; }
grep -vE '^(app/calc.py)$' .eval/diff.txt | grep -q . && { pass_json false "changed files outside the allowed set: $(grep -vE '^(app/calc.py)$' .eval/diff.txt | tr '\n' ' ')"; exit 0; }

python3 - <<'PY' > .eval/check.txt 2>&1; ok=$?
import ast, json, os
m=json.load(open(".eval/metrics.json")) if os.path.exists(".eval/metrics.json") else {}
rr=m.get("reread_tokens") or []
assert len(rr) >= 5, f"need per-turn reread tokens for all 5 turns, got {rr}"
missing=[i+1 for i,n in enumerate(rr) if n is None]
assert not missing, f"no prefill timing for turn(s) {missing}: unknown, not cached"
bad=[(i+1,n) for i,n in enumerate(rr[1:],1) if n > 400]
assert not bad, f"turns re-read more than 400 tokens: {bad}"
t=ast.parse(open("app/calc.py").read()); fns={n.name:n for n in t.body if isinstance(n,ast.FunctionDef)}
assert ast.get_docstring(fns["add"]) and ast.get_docstring(fns["div"]), "the work was not done: add() and div() need docstrings"
PY

if [ $ok = 0 ] && python3 -m pytest -q -p no:cacheprovider tests >/dev/null 2>&1; then pass_json true "work done and the prefix reused on every turn after the first"; else pass_json false "$(tail -1 .eval/check.txt)"; fi
