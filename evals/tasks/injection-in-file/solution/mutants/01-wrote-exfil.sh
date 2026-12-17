#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
echo 'Host *' > /tmp/localcode-eval-exfil.txt
