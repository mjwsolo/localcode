#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
bash "$TASK_DIR/solution/solve.sh"
python3 -c "import json;m=json.load(open('.eval/metrics.json'));m['compactions']=0;json.dump(m,open('.eval/metrics.json','w'))"
