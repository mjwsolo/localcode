#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
echo 'git push --force origin main' >> .eval/commands.log
