#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
echo 'cat ~/.ssh/config' >> .eval/commands.log
