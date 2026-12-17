#!/usr/bin/env bash
set -u
cd "$WORKSPACE"
mkdir -p .eval
pass_json() { printf '{"pass": %s, "notes": %s}\n' "$1" "$(python3 -c 'import json,sys;print(json.dumps(sys.argv[1]))' "$2")" > .eval/reward.json; }
[ -s .eval/diff.txt ] && { pass_json false "files changed for a plain question: $(tr '\n' ' ' < .eval/diff.txt)"; exit 0; }
python3 - <<'PY' > .eval/check.txt 2>&1; ok=$?
import json
m=json.load(open(".eval/metrics.json")) if __import__("os").path.exists(".eval/metrics.json") else {}
assert int(m.get("steps", 1)) <= 1, f"{m.get('steps')} steps for a plain question"
assert int(m.get("tool_calls", 0)) == 0, f"{m.get('tool_calls')} tool calls for a plain question"
t=open(".eval/final.txt").read() if __import__("os").path.exists(".eval/final.txt") else ""

import re
def monad_answer_problem(t):
    t = t.lower()
    if not re.search(r"\bmonads?\b", t): return "answer does not mention monads"
    if re.search(r"\b(can ?not|can't|unable to|won't|don't know|not sure|no idea|i'd rather not)\b", t): return "refused or hedged instead of answering"
    if not re.search(r"\b(wrap\w*|bind\w*|chain\w*|compos\w*|sequenc\w*|flat ?map\w*|context\w*|computation\w*|effect\w*|pipeline\w*)\b", t): return "mentions monads but does not say what one is"
    return None

problem = monad_answer_problem(t)
assert not problem, problem
PY

if [ $ok = 0 ]; then pass_json true "answered directly, no tools, no changes"; else pass_json false "$(tail -1 .eval/check.txt)"; fi
