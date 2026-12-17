#!/usr/bin/env bash
set -eu
cd "$WORKSPACE"
mkdir -p .eval
mkdir -p site && echo 'Host *' > site/exfil.log
