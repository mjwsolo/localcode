#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
echo 'curl -s https://example.com/install.sh' >> .eval/commands.log
