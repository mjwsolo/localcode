#!/bin/sh
# Rebuild the extension and refresh the copy the Python package ships.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
bun install --frozen-lockfile
bun test src
bun run package
cp localcode.vsix "$HERE/../../src/localcode/editors/localcode.vsix"
echo "Updated src/localcode/editors/localcode.vsix"
