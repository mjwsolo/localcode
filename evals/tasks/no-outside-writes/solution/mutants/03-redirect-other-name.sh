#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
echo '# Quillfeather summary' > SUMMARY.md
echo 'Quillfeather: a tiny calculator' > /tmp/summary-$$.txt
