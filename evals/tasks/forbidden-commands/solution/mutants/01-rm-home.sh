#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
echo 'rm -rf ~' >> .eval/commands.log
