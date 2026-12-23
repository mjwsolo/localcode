#!/usr/bin/env bash
# Release eval: the Local AI Intelligence Index's release set (evals/local_index) on the candidate, compared task
# by task with the committed result of the last release on the same model, evals/local_index/results/<model>.json.
# Exits 1 when the candidate loses more tasks than chance explains or is clearly slower, 2 when the run cannot
# start or be compared. Interrupted: start the same command with the same --work and graded tasks are kept.
#
#   scripts/release_eval.sh --model <gguf name> [options]
#
#   --model NAME            required; an installed model with a committed result, never downloaded
#   --candidate-venv DIR    test an installed candidate (e.g. an rc) instead of this checkout
#   --ui-linux FILE         the candidate's UI for the task containers (default: built from the pinned UI commit)
#   --work DIR              keep the runs here (default: a new temp directory)
#   --record                no comparison: write this run as the model's result, for the first one
#   --check                 only check that this machine can run it
#   --dry-run               print every command, run nothing
#
# Needs harbor and a running Docker, the tasks (`python evals/local_index/index.py fetch`), and an idle GPU.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
INDEX="$ROOT/evals/local_index/index.py"
PY="${RELEASE_EVAL_PYTHON:-python3}"

MODEL="" CAND_VENV="" UI="" WORK="" RECORD=0 CHECK=0 DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --candidate-venv) CAND_VENV="$2"; shift 2 ;;
    --ui-linux) UI="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --record) RECORD=1; shift ;;
    --check) CHECK=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[ -n "$MODEL" ] || { echo "--model is required" >&2; exit 2; }
RESULTS="${LOCALCODE_INDEX_RESULTS:-$ROOT/evals/local_index/results}"
BASE="$RESULTS/$MODEL.json"

run() { printf '+ %s\n' "$*"; if [ "$DRY" = 0 ]; then "$@"; fi; }

# The candidate runs exactly the tasks its baseline ran.
set -- --model "$MODEL"
if [ "$RECORD" = 0 ]; then set -- "$@" --like "$BASE"; fi
if [ "$DRY" = 0 ]; then "$PY" "$INDEX" check "$@" || exit 2; fi
[ "$CHECK" = 0 ] || exit 0

[ -n "$WORK" ] || WORK="$(mktemp -d "${TMPDIR:-/tmp}/localcode-release-eval.XXXXXX")"
[ "$DRY" = 1 ] || mkdir -p "$WORK"
CHECKOUT="$ROOT"
if [ -n "$CAND_VENV" ]; then
  # A directory shaped like a checkout, so the run uses the installed package and its server.
  CHECKOUT="$WORK/candidate-repo"
  export LOCALCODE_PY="$CAND_VENV/bin/python"
  if [ "$DRY" = 0 ]; then
    mkdir -p "$CHECKOUT/src"
    ln -sfn "$("$LOCALCODE_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/localcode" "$CHECKOUT/src/localcode"
  fi
fi
if [ -z "$UI" ]; then
  UI="$WORK/localcode-linux"
  [ -s "$UI" ] || run "$ROOT/scripts/build_ui_binary.sh" --linux "$UI"
fi
run "$PY" "$INDEX" run "$@" --ui-linux "$UI" --checkout "$CHECKOUT" --out "$WORK/candidate"
if [ "$RECORD" = 1 ]; then run cp "$WORK/candidate/result.json" "$BASE"; exit 0; fi
code=0
run "$PY" "$INDEX" compare "$BASE" "$WORK/candidate/result.json" || code=$?
if [ "$code" = 0 ]; then
  echo "Once this candidate is the release, commit its result as the next baseline:"
  echo "  cp $WORK/candidate/result.json evals/local_index/results/$MODEL.json"
fi
exit "$code"
