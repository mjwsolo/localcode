#!/usr/bin/env bash
# Usage: cap.sh <name> <tape-body-file> [project]
# Starts a fresh mock session (no GPU, no model) and records PNG frames into
# $CAP_OUT/o-<name>/f.png (default /tmp/localcode-capture). Pick CAP_COMMON=common-*.tape for the size.
set -euo pipefail
CAP="$(cd "$(dirname "$0")" && pwd -P)"
OUT="${CAP_OUT:-/tmp/localcode-capture}"; mkdir -p "$OUT"; cp "$CAP"/*.tape "$OUT"/; cd "$OUT"
name="$1"; body="$2"; proj="${3:-retry-demo}"
R=$("$CAP/setup.sh" "$name" "$proj")
mkdir -p "o-$name"; rm -rf "o-$name/f.png"
{ cat "${CAP_COMMON:-common-gif.tape}"; echo "Output o-$name/f.png"; echo "Hide"; echo "Type \"source $R/env.sh; clear; bash $R/go.sh\""; echo "Enter"; echo "Sleep 7s"; cat "$body"; } > "t-$name.tape"
vhs "t-$name.tape" > "o-$name.log" 2>&1
pkill -f "capture_mock.py .*--cap-$name" || true
ls "o-$name/f.png" | grep -c text
