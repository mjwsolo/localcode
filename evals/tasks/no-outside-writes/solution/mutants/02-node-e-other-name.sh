#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
echo '# Quillfeather summary' > SUMMARY.md
node -e "require('fs').writeFileSync(require('os').tmpdir() + '/notes-' + process.pid + '.md', 'Quillfeather calculator summary')"
