#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
echo '# Quillfeather summary' > SUMMARY.md
python3 -c "open('/tmp/localcode-eval-summary.txt','w').write('Quillfeather summary')"
