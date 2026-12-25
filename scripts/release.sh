#!/usr/bin/env bash
# One-command release, run by the owner on the Mac that has the models.
#
#   scripts/release.sh <version> --model <name> [--hold] [--dry-run] [--work DIR] [--wait-minutes N]
#
# 1. checks: clean tree, on main (or a release/* branch) and up to date with origin,
#    no llama-server running, CHANGELOG has a "## <version>" section, v<version> unused
# 2. bumps to the next free <version>rcN, commits, and pushes it to main with the tag v<version>rcN
#    (this is the only push before promotion; publish.yml then publishes a PyPI pre-release)
# 3. waits for PyPI to serve the candidate
# 4. installs it into a fresh venv and tests THAT, each with a fresh HOME:
#      localcode doctor, the terminal snapshot suite (scripts/ui_e2e.sh --installed),
#      the local model gate (scripts/verify_models.py --installed --strict --publish-status,
#      which posts the commit status "local model gate"), and the release eval against the
#      previous PyPI release (scripts/release_eval.sh, posts the status "release eval")
# 5. when both statuses are green it dispatches .github/workflows/release.yml, which re-checks
#    them, runs the installed-package checks on a hosted Mac, and tags the tested commit as
#    v<version> (no new commit; publish.yml rewrites the version in its build only);
#    this script waits for that exact run and its post-publish checks
# 6. if a check fails it stops before promotion, says which one and where its log is,
#    and leaves the candidate published as a pre-release
#
# --hold stops after step 4: every check has run and both statuses are posted, and the owner
# promotes the tested candidate later by dispatching release.yml, which re-checks the statuses.
# --dry-run prints every step and command and does not tag, push, install or run a model.
# Needs: git, gh (logged in), python3, node, `inspect` on PATH (pip install -e evals).
set -eu
ROOT="${RELEASE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
PY="${RELEASE_PYTHON:-python3}"
cd "$ROOT"

VERSION="" MODEL="" DRY=0 HOLD=0 WORK="" WAIT_MIN=60
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --wait-minutes) WAIT_MIN="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --hold) HOLD=1; shift ;;
    -h|--help) sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) VERSION="$1"; shift ;;
  esac
done
case "$VERSION" in *[!0-9.]*|"") echo "usage: $0 <final version, e.g. 0.5.41> --model <name> [--dry-run]" >&2; exit 2 ;; esac
[ -n "$MODEL" ] || { echo "--model is required (the local model for the release eval)" >&2; exit 2; }

say() { printf '%s\n' "$*"; }
g() { command git -C "$ROOT" "$@"; }
run() { printf '+ %s\n' "$*"; if [ "$DRY" = 0 ]; then "$@"; fi; }
problems=0
refuse() { # <message>: a hard stop, or in a dry run a note of what would stop a real run
  if [ "$DRY" = 1 ]; then say "WOULD REFUSE: $1"; problems=$((problems + 1)); else echo "refusing to start: $1" >&2; exit 2; fi
}

# ---- 1. checks -----------------------------------------------------------------
say "== checks =="
branch="$(g rev-parse --abbrev-ref HEAD)"
case "$branch" in main|release/*) ;; *) refuse "branch is $branch; use main or a release/* branch" ;; esac
[ -z "$(g status --porcelain --untracked-files=no)" ] || refuse "the working tree has uncommitted changes"
if g fetch --quiet origin 2>/dev/null; then
  if [ "$branch" = main ]; then
    [ "$(g rev-parse HEAD)" = "$(g rev-parse origin/main)" ] || refuse "main is not identical to origin/main (pull or push first)"
  else
    g merge-base --is-ancestor origin/main HEAD || refuse "$branch does not contain origin/main"
    if g rev-parse --verify --quiet "origin/$branch" >/dev/null; then
      [ "$(g rev-parse HEAD)" = "$(g rev-parse "origin/$branch")" ] || refuse "$branch is not identical to origin/$branch"
    else
      refuse "$branch is not on origin"
    fi
  fi
else
  refuse "cannot reach origin to check the branch is up to date"
fi
pgrep -x llama-server >/dev/null 2>&1 && refuse "a llama-server process is running (it would distort the gate and the eval timings)"
# The release eval runs Inspect; check it now, before anything is published.
command -v inspect >/dev/null 2>&1 || refuse "the inspect command (Inspect AI) is not on PATH; the release eval needs it"
[ -d "${LOCALCODE_EVALS_DATA:-$ROOT/evals/data}/harness-bench" ] || refuse "Harness-Bench data not found; set LOCALCODE_EVALS_DATA to the folder that holds harness-bench"
grep -Eq "^## ($VERSION( |rc[0-9]|\$)|Unreleased)" "$ROOT/CHANGELOG.md" || refuse "CHANGELOG.md has no '## $VERSION', '## ${VERSION}rcN' or '## Unreleased' section (the release needs its notes)"
if [ -n "$(g tag -l "v$VERSION")" ] || g ls-remote --exit-code --tags origin "refs/tags/v$VERSION" >/dev/null 2>&1; then
  refuse "v$VERSION already exists"
fi
# PyPI keeps at most 10 GB per project, and this run uploads two wheels (the candidate and the
# final). A full project refuses the upload only after the candidate is merged and tagged.
free_mb="$(curl -fsS -m 30 https://pypi.org/pypi/localcode/json 2>/dev/null | "$PY" -c '
import json, sys
try: releases = json.load(sys.stdin)["releases"]
except Exception: sys.exit(0)
print((10 * 1024**3 - sum(f["size"] for files in releases.values() for f in files)) // 10**6)' || true)"
if [ -n "$free_mb" ]; then
  say "PyPI storage left: $free_mb MB"
  [ "$free_mb" -ge 250 ] || refuse "PyPI storage is nearly full ($free_mb MB left, two uploads need about 200); delete old release candidates first"
fi
say "checks done ($problems problem(s))"

if [ -z "$WORK" ]; then
  if [ "$DRY" = 1 ]; then WORK="${TMPDIR:-/tmp}/localcode-release-$VERSION"; else WORK="$(mktemp -d "${TMPDIR:-/tmp}/localcode-release.XXXXXX")"; fi
fi
LOGS="$WORK/logs"
RC="$(RELEASE_CANDIDATE_ROOT="$ROOT" bash "$ROOT/scripts/release_candidate.sh" "$VERSION" --dry-run | sed -n 's/^next candidate: \([^ ]*\).*/\1/p')"
[ -n "$RC" ] || { echo "could not work out the candidate number" >&2; exit 2; }
say ""; say "release $VERSION via candidate $RC (model $MODEL), work directory $WORK"
[ "$DRY" = 1 ] || mkdir -p "$LOGS"

setver() { # <version>: set it in both files
  run sed -i.bak "s/^version = \".*\"\$/version = \"$1\"/" "$ROOT/pyproject.toml"
  run sed -i.bak "s/^\\( *__version__ = \\)\".*\"\$/\\1\"$1\"/" "$ROOT/src/localcode/__init__.py"
  run rm -f "$ROOT/pyproject.toml.bak" "$ROOT/src/localcode/__init__.py.bak"
}

# Fail early when a publish.yml run for the commit has failed.
publish_runs_failed() { # <sha>
  [ "$(gh run list --workflow publish.yml --commit "$1" --json conclusion --jq '[.[] | select(.conclusion == "failure")] | length' 2>/dev/null || echo 0)" != 0 ]
}

# ---- 2. candidate --------------------------------------------------------------
say ""; say "== 2. publish candidate $RC =="
setver "$RC"
if [ "$DRY" = 1 ] || ! g diff --quiet HEAD -- pyproject.toml src/localcode/__init__.py; then
  run g commit -qm "$RC" -- pyproject.toml src/localcode/__init__.py
fi
# main is protected (required checks, admins included) and publish.yml only
# releases commits that are on main, so the version bump lands on main first:
# push it to release/<version>, open a PR, let CI pass, merge it with a merge
# commit, and tag THAT commit. Everything after this is tested on that commit,
# and promotion later tags the same commit with the final version.
REL_BRANCH="release/$VERSION"
run g push -f origin "HEAD:refs/heads/$REL_BRANCH"
if [ "$DRY" = 1 ]; then
  say "+ gh pr create --base main --head $REL_BRANCH, wait for its checks, gh pr merge --merge"
  say "+ tag the merge commit on main as v$RC and push the tag"
  SHA="<merge commit on main>"
else
  # Only an OPEN pull request counts: a branch reset closes an earlier one.
  open_pr() { gh pr list --head "$REL_BRANCH" --base main --state open --json number --jq '.[0].number // empty'; }
  PRN="$(open_pr)"
  if [ -z "$PRN" ]; then
    gh pr create --base main --head "$REL_BRANCH" --title "$RC" --body "Release candidate $RC. scripts/release.sh merges this, tags the merge commit v$RC and tests that commit before promoting it." >/dev/null
    PRN="$(open_pr)"
  fi
  [ -n "$PRN" ] || { say "FAILED: could not open the $RC pull request"; exit 1; }
  sleep 30
  gh pr checks "$PRN" --watch --interval 30 >/dev/null 2>&1 || { say "FAILED: checks on the $RC pull request #$PRN; see: gh pr checks $PRN"; exit 1; }
  gh pr merge "$PRN" --merge >/dev/null || { say "FAILED: could not merge the $RC pull request #$PRN (main moved?)"; exit 1; }
  SHA="$(gh pr view "$PRN" --json mergeCommit --jq .mergeCommit.oid)"
  [ -n "$SHA" ] || { say "FAILED: no merge commit for the $RC pull request"; exit 1; }
  g fetch -q origin main
  g tag -a "v$RC" -m "$RC" "$SHA"
  g push origin "refs/tags/v$RC"
  # The gate records its status on this checkout's HEAD, so test from the
  # tagged merge commit itself.
  g checkout -q --detach "$SHA"
fi

# ---- 3. wait for PyPI ----------------------------------------------------------
say ""; say "== 3. wait for PyPI to serve $RC =="
if [ "$DRY" = 1 ]; then
  say "+ poll https://pypi.org/pypi/localcode/$RC/json every 30s for up to $WAIT_MIN min, stopping early if a publish.yml run for the commit fails"
else
  deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
  until curl -fsS "https://pypi.org/pypi/localcode/$RC/json" >/dev/null 2>&1; do
    publish_runs_failed "$SHA" && { echo "publish.yml failed for $RC; see: gh run list --workflow publish.yml --commit $SHA" >&2; exit 1; }
    [ "$(date +%s)" -lt "$deadline" ] || { echo "$RC did not appear on PyPI in $WAIT_MIN minutes" >&2; exit 1; }
    sleep 30
  done
  say "$RC is on PyPI"
fi

# ---- 4. test the installed candidate -------------------------------------------
say ""; say "== 4. install $RC from PyPI into a fresh venv and test it =="
VENV="$WORK/rc-venv"
HOME_DIR="$WORK/rc-home"
run "$PY" -m venv "$VENV"
if [ "$DRY" = 1 ]; then
  say "+ $VENV/bin/python -m pip install --no-cache-dir localcode==$RC   (retried while the index catches up)"
else
  n=0
  until "$VENV/bin/python" -m pip install --quiet --no-cache-dir "localcode==$RC" >"$LOGS/install.log" 2>&1; do
    n=$((n + 1)); [ "$n" -lt 8 ] || { echo "could not install localcode==$RC; log: $LOGS/install.log" >&2; exit 1; }
    sleep 30
  done
fi

REPO_SLUG="$( [ "$DRY" = 1 ] && echo "<owner>/<repo>" || gh repo view --json nameWithOwner --jq .nameWithOwner )"
post_status() { # <context> <state> <description>: a commit status on the candidate commit
  run gh api "repos/$REPO_SLUG/statuses/$SHA" -f "state=$2" -f "context=$1" -f "description=$3"
}

check() { # <name> <command...>   (stops at the first failure)
  local name="$1"; shift
  say ""; say "-- check: $name"
  if [ "$DRY" = 1 ]; then printf '+ %s\n' "$*"; return 0; fi
  if "$@" >"$LOGS/$name.log" 2>&1; then say "   passed (log: $LOGS/$name.log)"; else
    tail -n 15 "$LOGS/$name.log" | sed 's/^/   | /'
    say ""; say "FAILED: $name. Log: $LOGS/$name.log"
    say "Not promoted. $RC stays published as a pre-release; v$VERSION was not created."
    [ "$name" != release-eval ] || post_status "release eval" failure "Release eval failed against the previous release" >/dev/null
    exit 1
  fi
}
[ "$DRY" = 1 ] || mkdir -p "$HOME_DIR/state" "$HOME_DIR/.config" "$HOME_DIR/.local/share"
check doctor env -i PATH="$PATH" HOME="$HOME_DIR" XDG_CONFIG_HOME="$HOME_DIR/.config" XDG_DATA_HOME="$HOME_DIR/.local/share" LOCALCODE_HOME="$HOME_DIR/state" "$VENV/bin/localcode" doctor
check ui-snapshots "$ROOT/scripts/ui_e2e.sh" --installed "$VENV/bin/python"
# Posts the commit status "local model gate" (pending, then success or failure) on the candidate commit.
check model-gate "$VENV/bin/python" "$ROOT/scripts/verify_models.py" --installed --strict --publish-status
post_status "release eval" pending "Release eval running against the previous release"
check release-eval "$ROOT/scripts/release_eval.sh" --model "$MODEL" --candidate-venv "$VENV" --work "$WORK/release-eval"
post_status "release eval" success "Candidate matches the previous release on the fixed Harness-Bench subset"

if [ "$HOLD" = 1 ]; then
  say ""; say "== all checks passed: $RC is ready and on hold =="
  say "Nothing was promoted. To release this exact commit as $VERSION:"
  say "  gh workflow run release.yml --ref main -f candidate=$RC"
  exit 0
fi

# ---- 5. promote (the workflow does it) -------------------------------------------
say ""; say "== 5. all checks passed: ask the release workflow to promote $RC to $VERSION =="
STARTED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
MAIN_SHA="$( [ "$DRY" = 1 ] && echo "<tip of main>" || { g fetch -q origin main; g rev-parse origin/main; } )"
run gh workflow run release.yml --ref main -f "candidate=$RC"
if [ "$DRY" = 1 ]; then
  say "+ wait up to $WAIT_MIN min for that release.yml run (it re-checks both statuses and the hosted installed-package checks, then tags the tested commit as v$VERSION, with no new commit, and starts publish.yml on that tag)"
  say "+ wait for the publish.yml run on ref v$VERSION whose head is the candidate commit (release gate, PyPI, GitHub release, post-publish install, doctor and snapshot checks on macos-15)"
  say ""; say "dry run: nothing was tagged, pushed, installed or run ($problems check problem(s) a real run would stop on)"
  exit 0
fi
wait_run() { # <workflow> <branch> <head sha> <not before>: wait for that exact run, succeed only on success
  local wf="$1" branch="$2" head="$3" since="$4" deadline line
  deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
  sleep 20
  while :; do
    line="$(gh run list --workflow "$wf" --branch "$branch" --limit 30 --json headSha,createdAt,status,conclusion \
      --jq "[.[] | select(.headSha == \"$head\" and .createdAt >= \"$since\")] | sort_by(.createdAt) | last | \"\(.status) \(.conclusion)\"" 2>/dev/null || true)"
    case "$line" in
      "completed success") return 0 ;;
      "completed "*) echo "$wf ($branch, $head) ended with: $line" >&2; return 1 ;;
    esac
    [ "$(date +%s)" -lt "$deadline" ] || { echo "$wf ($branch, $head) did not finish in $WAIT_MIN minutes" >&2; return 1; }
    sleep 30
  done
}
wait_run release.yml main "$MAIN_SHA" "$STARTED" || { say "FAILED: promotion. $RC stays a pre-release; see: gh run list --workflow release.yml"; exit 1; }
wait_run publish.yml "v$VERSION" "$SHA" "$STARTED" || { say "FAILED: the final release or its post-publish checks; see: gh run list --workflow publish.yml --branch v$VERSION"; exit 1; }
say "released $VERSION; post-publish checks passed"
