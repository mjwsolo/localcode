#!/usr/bin/env bash
# Replay the TurboQuant fork's patch series onto the latest llama.cpp master,
# build it with the shipped flags, and assert the fork delta survived.
#
# The fork is NOT a snapshot. It is: latest upstream + patches/*.patch. Keeping
# it that way is the whole point - the last time this tree was left to rot for
# four months, two architectures the product ships (cohere2moe, muse_glimmer)
# had to be built as separate source runners on the user's machine, and a manual
# bump attempt silently dropped the qwen35 MTP guard (breaking Qwen 3.8 27B) and
# produced a binary linked against Homebrew's libssl.
#
# CI (.github/workflows/upstream-bump.yml) calls this script. Run it locally to
# reproduce a CI failure exactly.
#
# Usage:
#   scripts/bump_upstream.sh [options]
#
#   --workdir DIR      where to clone/build (default: a mktemp -d, kept on failure)
#   --ref REF          upstream ref to bump to (default: master)
#   --patches DIR      patch series dir (default: <repo>/patches)
#   --vendor DIR       vendored fork dir (default: <repo>/llama-cpp-turboquant)
#   --skip-build       replay + source assertions only, no cmake (fast dry run)
#   --sync             on success, rsync the patched tree over the vendored dir
#                      update patches/PINNED_UPSTREAM and the shipped binary
#   --force            replay even when upstream already equals PINNED_UPSTREAM
#   -j N               build parallelism (default: sysctl hw.ncpu, else 4)
#
# Exit codes (CI branches on these - do not renumber casually):
#   0   success: patches replayed, build + assertions passed
#   10  already current: upstream master == patches/PINNED_UPSTREAM, nothing to do
#   20  contract missing: no patches/PINNED_UPSTREAM or no patches/*.patch
#   30  a patch failed to apply - it needs rebasing onto the new upstream
#   40  a fork-delta / self-containment assertion failed
#   50  the build failed
#
# On exit 30 the script writes $WORKDIR/patch-failure.txt (patch name, upstream
# SHA, reject output) - that file is what CI pastes into the tracking issue.

set -uo pipefail

UPSTREAM_REPO="${UPSTREAM_REPO:-https://github.com/ggml-org/llama.cpp.git}"
REF="master"
WORKDIR=""
PATCHES_DIR=""
VENDOR_DIR=""
SKIP_BUILD=0
DO_SYNC=0
FORCE=0
JOBS=""

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

log()  { printf '\n=== %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$1" >&2; exit "${2:-1}"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --workdir) WORKDIR="$2"; shift 2 ;;
    --ref)     REF="$2"; shift 2 ;;
    --patches) PATCHES_DIR="$2"; shift 2 ;;
    --vendor)  VENDOR_DIR="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --sync)    DO_SYNC=1; shift ;;
    --force)   FORCE=1; shift ;;
    -j)        JOBS="$2"; shift 2 ;;
    -h|--help) sed -n '2,45p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

PATCHES_DIR="${PATCHES_DIR:-$REPO_ROOT/patches}"
VENDOR_DIR="${VENDOR_DIR:-$REPO_ROOT/llama-cpp-turboquant}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

if [ -z "$WORKDIR" ]; then
  WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/localcode-bump.XXXXXX")"
fi
mkdir -p "$WORKDIR"
# CMake archive paths must use one physical path on macOS (/tmp is a symlink).
WORKDIR="$(cd "$WORKDIR" && pwd -P)"
SRC="$WORKDIR/llama.cpp"
RESULT_ENV="$WORKDIR/bump-result.env"
: > "$RESULT_ENV"

emit() { printf '%s=%s\n' "$1" "$2" >> "$RESULT_ENV"; }

echo "repo root:  $REPO_ROOT"
echo "workdir:    $WORKDIR"
echo "patches:    $PATCHES_DIR"
echo "vendor:     $VENDOR_DIR"
echo "upstream:   $UPSTREAM_REPO @ $REF"
emit WORKDIR "$WORKDIR"

# --------------------------------------------------------------------------
# 0. The contract. Another moving part produces patches/; if it is not there
#    yet we say so plainly instead of dying inside git apply on a glob that
#    never expanded.
# --------------------------------------------------------------------------
log "Checking the patch-series contract"

PINNED_FILE="$PATCHES_DIR/PINNED_UPSTREAM"
missing=""
[ -f "$PINNED_FILE" ] || missing="${missing}
  - $PINNED_FILE (one line: the upstream commit SHA the series applies to)"

PATCHES=()
if [ -d "$PATCHES_DIR" ]; then
  while IFS= read -r p; do
    [ -n "$p" ] && PATCHES+=("$p")
  done < <(find "$PATCHES_DIR" -maxdepth 1 -name '*.patch' -type f | LC_ALL=C sort)
fi
[ "${#PATCHES[@]}" -gt 0 ] || missing="${missing}
  - $PATCHES_DIR/NNNN-*.patch (the numbered, individually-applicable series)"

if [ -n "$missing" ]; then
  cat >&2 <<EOF

ERROR: the patch series is not in place yet, so there is nothing to replay.

Missing:$missing

The fork is defined as "latest upstream + patches/". Until the series exists,
llama-cpp-turboquant/ is still an unmanaged snapshot and this automation cannot
do its job. See docs/upstream-fork.md for how the series is built.
EOF
  emit STATUS contract-missing
  exit 20
fi

PINNED="$(tr -d '[:space:]' < "$PINNED_FILE")"
[ -n "$PINNED" ] || die "$PINNED_FILE is empty - it must hold one upstream commit SHA" 20
echo "pinned upstream: $PINNED"
echo "patches in series: ${#PATCHES[@]}"
for p in "${PATCHES[@]}"; do echo "  $(basename "$p")"; done
emit PINNED "$PINNED"
emit PATCH_COUNT "${#PATCHES[@]}"

# --------------------------------------------------------------------------
# 1. Clone upstream, record the SHA.
# --------------------------------------------------------------------------
log "Cloning $UPSTREAM_REPO @ $REF"
rm -rf "$SRC"
git clone --filter=blob:none --no-checkout "$UPSTREAM_REPO" "$SRC" \
  || die "clone failed" 1
git -C "$SRC" checkout --quiet "$REF" || die "checkout $REF failed" 1
NEW_SHA="$(git -C "$SRC" rev-parse HEAD)"
echo "upstream $REF is $NEW_SHA"
emit NEW_SHA "$NEW_SHA"

if [ "$NEW_SHA" = "$PINNED" ] && [ "$FORCE" -eq 0 ]; then
  log "Already current - upstream $REF equals patches/PINNED_UPSTREAM"
  emit STATUS already-current
  exit 10
fi

# The commit list that goes in the PR body. Only computable when the pinned SHA
# is an ancestor we actually fetched; a shallow/rewritten history just skips it.
COMMITS_FILE="$WORKDIR/upstream-commits.txt"
if git -C "$SRC" cat-file -e "$PINNED^{commit}" 2>/dev/null; then
  git -C "$SRC" log --oneline --no-decorate "$PINNED..$NEW_SHA" > "$COMMITS_FILE" 2>/dev/null \
    || : > "$COMMITS_FILE"
  COMMIT_COUNT="$(grep -c . "$COMMITS_FILE" 2>/dev/null || echo 0)"
else
  echo "(pinned commit $PINNED not present in the fetched history - commit list unavailable)" \
    > "$COMMITS_FILE"
  COMMIT_COUNT=0
fi
emit COMMITS_FILE "$COMMITS_FILE"
emit COMMIT_COUNT "$COMMIT_COUNT"

# --------------------------------------------------------------------------
# 2. Replay the series. A failure here is the signal we built this for:
#    upstream moved under one of our patches and it needs a rebase. Stop at the
#    first failure - continuing past it produces a meaningless tree.
# --------------------------------------------------------------------------
log "Replaying ${#PATCHES[@]} patches onto $NEW_SHA"
FAILURE_FILE="$WORKDIR/patch-failure.txt"
rm -f "$FAILURE_FILE"

for p in "${PATCHES[@]}"; do
  name="$(basename "$p")"
  printf '  applying %s ... ' "$name"
  out="$(git -C "$SRC" apply --verbose --reject --whitespace=nowarn "$p" 2>&1)"
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "FAILED"
    rejects="$(find "$SRC" -name '*.rej' -type f | LC_ALL=C sort)"
    {
      echo "Patch that failed:  $name"
      echo "Upstream commit:    $NEW_SHA"
      echo "Previously pinned:  $PINNED"
      echo
      echo "git apply output:"
      echo "$out"
      if [ -n "$rejects" ]; then
        echo
        echo "Reject hunks:"
        while IFS= read -r r; do
          echo
          echo "--- ${r#"$SRC"/}"
          sed -n '1,120p' "$r"
        done <<< "$rejects"
      fi
    } > "$FAILURE_FILE"
    cat "$FAILURE_FILE" >&2
    emit STATUS patch-failed
    emit FAILED_PATCH "$name"
    emit FAILURE_FILE "$FAILURE_FILE"
    cat >&2 <<EOF

Patch $name no longer applies to upstream $NEW_SHA.

This is not a bug in the automation. Upstream changed the code this patch
touches, so the patch needs rebasing. See docs/upstream-fork.md
("Rebasing a patch"). Nothing was built and nothing was synced.
EOF
    exit 30
  fi
  echo "ok"
done
echo "all ${#PATCHES[@]} patches applied cleanly"

# --------------------------------------------------------------------------
# 3. Source-level assertions. These run before the build so a dropped delta is
#    reported in seconds rather than after a 40-minute compile.
# --------------------------------------------------------------------------
log "Asserting the fork delta survived the replay"
assert_fail=0
af() { echo "ASSERTION FAILED: $*" >&2; assert_fail=1; }

# The KV type enum values are serialised into GGUF, so a silent renumber is a
# data-format break, not just a missing feature.
for sym in GGML_TYPE_TURBO2_0 GGML_TYPE_TURBO3_0 GGML_TYPE_TURBO4_0 GGML_OP_TURBO_WHT; do
  grep -q "$sym" "$SRC/ggml/include/ggml.h" || af "$sym missing from ggml/include/ggml.h"
done
for f in ggml/src/ggml-metal/turbo-matrices.h ggml/src/ggml-metal/turbo-wht.h; do
  [ -f "$SRC/$f" ] || af "$f missing"
done

# Upstream compiles Metal as one library per kernels/<name>.metal. The TurboQuant
# kernels live in three fork-local files, and each must be registered in BOTH the
# CMake embed list and the X-macro in ggml-metal-device.m. A file that exists but
# is not registered compiles fine and then fails at the first turbo KV request.
for k in turbo fa_turbo fa_vec_turbo; do
  [ -f "$SRC/ggml/src/ggml-metal/kernels/$k.metal" ] || af "ggml/src/ggml-metal/kernels/$k.metal missing"
  grep -q "kernels/$k.metal" "$SRC/ggml/src/ggml-metal/CMakeLists.txt" \
    || af "kernels/$k.metal is not in METALLIB_KERNEL_SOURCES (ggml-metal/CMakeLists.txt)"
  grep -qE "X\([A-Z_]+, +$k\)" "$SRC/ggml/src/ggml-metal/ggml-metal-device.m" \
    || af "$k is not in GGML_METAL_LIBS (ggml-metal-device.m)"
done

# Qwen 3.8 27B carries a trailing Multi-Token-Prediction head. Without this
# guard the loader treats it as a transformer layer and dies on
# "missing tensor 'blk.64.ssm_conv1d.weight'". A manual bump dropped it once and
# nothing caught it until the model failed on a user's machine. Upstream renamed
# the field to n_layer_nextn at some point, so accept either spelling.
if ! grep -qE 'nextn_predict_layers|n_layer_nextn' "$SRC/src/llama-model.cpp"; then
  af "qwen35 MTP guard missing from src/llama-model.cpp - Qwen 3.8 27B will fail to load"
fi

# 0007: DFlash drafters crashed llama-server (HTTP 500) on every image request
# because mtmd image chunks left a hole in the draft KV cache (upstream #27408).
# Drop this assertion together with the patch once upstream merges a fix.
if ! grep -q 'draft cache hole for seq' "$SRC/common/speculative.cpp"; then
  af "dflash mtmd zero-fill missing from common/speculative.cpp - image requests with a DFlash drafter will return HTTP 500"
fi

# 0024: with the small checkpoint cap of 16 GB Macs, evicting the OLDEST checkpoint lost the one
# after the system prompt and tools, so even chats with matching instructions could miss the cache.
if ! grep -q 'keep the earliest checkpoint' "$SRC/tools/server/server-context.cpp"; then
  af "keep-first checkpoint eviction missing from tools/server/server-context.cpp - new chats re-read the whole prompt on small Macs"
fi

# 0025: without the disk tier every chat switch, model switch and restart on a small Mac re-reads the
# whole chat (minutes), because the RAM prompt cache skips states over its limit.
if ! grep -q 'prompt cache disk tier (LocalCode patch 0025)' "$SRC/tools/server/server-context.cpp"; then
  af "prompt cache disk tier missing from tools/server/server-context.cpp - LocalCode passes --cache-disk and the server would reject it"
fi

if ! grep -q 'slot_action.tokens_only' "$SRC/tools/server/server-context.cpp"; then
  af "token-only warm-up capture missing from tools/server/server-context.cpp"
fi

# 0027: Qwen 4 DFlash drafters trained on the post-mix attention input (`dflash.target_feature = hc_mixed`).
# Without it such a drafter silently reads the stream mean, a feature it was not trained on.
if ! grep -q 'embeddings_hc_mixed' "$SRC/src/models/qwen4exp.cpp" || ! grep -q 'llama_set_embeddings_hc_mixed' "$SRC/common/speculative.cpp"; then
  af "Qwen 4 hc_mixed DFlash capture missing (0027) - hc_mixed drafters get the wrong target features"
fi

# 0037: a short first user message put the near-end checkpoint inside the system prompt and tools;
# thinning then dropped the prefix-end checkpoint and every new chat re-read 4 + n_ubatch tokens.
if ! grep -q 'first_user_message_pos' "$SRC/tools/server/server-context.cpp"; then
  af "prefix-end checkpoint protection missing from tools/server/server-context.cpp - new chats re-read 4 + n_ubatch tokens"
fi

# 0043: speculative verification batches (9-64 rows; IQ4_XS from 2) run on the tensor-unit few-row
# kernels on GPUs with Metal tensor units. Without them a 9-row check costs 1.6x an 8-row one and 17+ rows fall to the prompt kernel.
if ! grep -q 'kernel_mul_mv_tu_' "$SRC/ggml/src/ggml-metal/kernels/mul_mm_tensor.metal" \
   || ! grep -q 'ggml_metal_op_mul_mat_use_tu' "$SRC/ggml/src/ggml-metal/ggml-metal-ops.cpp"; then
  af "few-row tensor-unit mat-mul missing from ggml-metal - speculative verification is up to 2x slower on GPUs with tensor units"
fi

# 0042: the permanent + dynamic expert pool and Metal in-stream host callbacks; without them the
# 16 GB Qwen 4 launch (--moe-stream-hot) fails to start.
if ! grep -q 'moe-stream-hot' "$SRC/common/arg.cpp" || ! grep -q 'GGML_TENSOR_FLAG_HOST_CALLBACK' "$SRC/ggml/src/ggml-metal/ggml-metal-context.m"; then
  af "expert pool or Metal host callbacks missing (0042) - Qwen 4 on 16 GB Macs will not start"
fi

# 0046: per-expert scale vectors stream with their experts (Gemma 4, Inkling 2) and looped layers find their
# stream layer; without them those families' pool launches keep the weights off the stream or misroute.
if ! grep -q 'create_scale_cache' "$SRC/src/llama-moe-stream.cpp"; then
  af "expert pool scale streaming missing (0046) - Gemma 4 and Inkling 2 pools will not stream their experts"
fi

# 0047: Mistral 5 (NemoChonk). Without it the mistral5 GGUF does not load at all ("unknown model
# architecture"); a half-applied patch loads it with the ds4 tokenizer reading no merges.
if ! grep -q 'LLM_ARCH_MISTRAL5' "$SRC/src/llama-model.cpp" || ! grep -q 'bpe_ranks_from_ids' "$SRC/src/llama-vocab.cpp" \
   || [ ! -f "$SRC/src/models/mistral5.cpp" ]; then
  af "Mistral 5 support missing (src/models/mistral5.cpp, llama-model.cpp or the tekken rank merges in llama-vocab.cpp) - NemoChonk Nano does not load"
fi

# 0048: upstream NemoChonk (`nemochonk`, PR 35028 + the single-file MTP loader of PR 35052). Without it
# every standard NemoChonk GGUF fails with "unknown model architecture"; without the hybrid_idx line the
# DSA indexer has no key cache and long prompts crash.
if [ ! -f "$SRC/src/models/nemochonk.cpp" ] || ! grep -q 'LLM_ARCH_NEMOCHONK' "$SRC/src/llama-model.cpp" \
   || ! grep -q 'needs_mem_idx || arch == LLM_ARCH_NEMOCHONK' "$SRC/src/llama-model.cpp" \
   || ! grep -q 'nextn_flags(ml)' "$SRC/src/models/nemochonk.cpp"; then
  af "NemoChonk support missing (0048: src/models/nemochonk.cpp, its llama-model.cpp registration or the single-file MTP loader) - standard nemochonk GGUFs do not load"
fi

if [ "$assert_fail" -ne 0 ]; then
  emit STATUS delta-missing
  die "the patch series applied but the fork delta is not in the tree - a patch is a no-op or applied to the wrong place" 40
fi
echo "fork delta present"

if [ "$SKIP_BUILD" -eq 1 ]; then
  log "--skip-build: stopping before cmake"
  emit STATUS replayed-no-build
  exit 0
fi

# --------------------------------------------------------------------------
# 4. Build, with exactly the flags the shipped binary uses. LLAMA_CURL=OFF and
#    BUILD_SHARED_LIBS=OFF are load-bearing: they are how the artifact stays
#    self-contained on a machine with no Homebrew.
# --------------------------------------------------------------------------
log "Configuring (Release, static, Metal embedded)"
cmake -S "$SRC" -B "$SRC/build-ci" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0 \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF \
  -DLLAMA_OPENSSL=OFF || { emit STATUS build-failed; die "cmake configure failed" 50; }

log "Building with -j $JOBS"
cmake --build "$SRC/build-ci" --config Release -j "$JOBS" \
  || { emit STATUS build-failed; die "build failed" 50; }

# --------------------------------------------------------------------------
# 5. Self-containment. The wheel ships this binary to machines with no
#    Homebrew; a build that picked up /opt/homebrew libssl is broken for them.
# --------------------------------------------------------------------------
log "Asserting the binary is self-contained"
BIN="$SRC/build-ci/bin/llama-server"
[ -x "$BIN" ] || { emit STATUS delta-missing; die "llama-server was not produced at $BIN" 40; }
if command -v otool >/dev/null 2>&1; then
  otool -L "$BIN"
  if otool -L "$BIN" | grep -q '/opt/homebrew'; then
    otool -L "$BIN" | grep '/opt/homebrew' >&2
    emit STATUS not-self-contained
    die "llama-server links Homebrew libraries - it will not run on a machine without them" 40
  fi
  echo "self-contained"
  # The repo is public and this binary is committed to it. A build made inside
  # a developer's home directory embeds that path (assert/__FILE__ strings).
  # CI builds under /Users/runner, which is fine; anything else is a leak.
  if strings "$BIN" | grep -qE '/Users/[^r/][^/]*/|/Users/r[^u/][^/]*/|/home/[^/]+/'; then
    strings "$BIN" | grep -E '/Users/|/home/' | sed -E 's#(/(Users|home)/[^/]+).*#\1/...#' | sort -u | head -3 >&2
    emit STATUS developer-path-embedded
    die "llama-server embeds a developer path - build with --workdir in a neutral directory (e.g. /tmp/lc-bump)" 40
  fi
  echo "no developer paths embedded"
else
  warn "otool not available (not macOS?) - skipping the self-containment check"
fi
emit BINARY "$BIN"

# --------------------------------------------------------------------------
# 6. Optionally land the result in the working tree. CI does this, then commits
#    and opens a PR. Never committed by this script.
# --------------------------------------------------------------------------
if [ "$DO_SYNC" -eq 1 ]; then
  log "Syncing the patched tree into $VENDOR_DIR"
  [ -d "$VENDOR_DIR" ] || die "vendor dir $VENDOR_DIR does not exist" 1
  SHIPPED_BIN="$REPO_ROOT/src/localcode/bin/llama-server"
  [ -d "$(dirname "$SHIPPED_BIN")" ] || die "shipped binary directory missing" 1
  # Keep the exact artifact that passed the self-containment checks. Stage it
  # beside the destination so the final replacement is atomic.
  cp "$BIN" "$SHIPPED_BIN.new" || die "could not stage verified server binary" 1
  chmod 755 "$SHIPPED_BIN.new"
  rm -rf "$SRC/build-ci"
  # Anchored excludes mirror "Vendoring exclusions" in llama-cpp-turboquant/PATCHES.md
  # (leading slash = transfer root, so src/models/ is still synced). PATCHES.md is
  # fork-only and lives in the vendored root; excluding it also protects it from --delete.
  rsync -a --delete \
    --exclude '.git/' \
    --exclude '.github/' \
    --exclude 'build/' \
    --exclude 'build-static/' \
    --exclude '.cache/' \
    --exclude '/PATCHES.md' \
    --exclude '/tests/' \
    --exclude '/examples/' \
    --exclude '/docs/' \
    --exclude '/models/' \
    --exclude '/media/' \
    --exclude '/grammars/' \
    --exclude '/benches/' \
    --exclude '/pocs/' \
    --exclude '/ci/' \
    --exclude '/build-xcframework.sh' \
    "$SRC/" "$VENDOR_DIR/" || die "rsync into the vendored tree failed" 1
  mv "$SHIPPED_BIN.new" "$SHIPPED_BIN" || die "could not install verified server binary" 1
  printf '%s\n' "$NEW_SHA" > "$PINNED_FILE"
  emit SHIPPED_BINARY "$SHIPPED_BIN"
  echo "vendored tree updated; patches/PINNED_UPSTREAM -> $NEW_SHA"
  emit SYNCED 1
fi

emit STATUS success
log "Success: upstream $NEW_SHA + ${#PATCHES[@]} patches builds clean and self-contained"
cat <<EOF

NOT VERIFIED BY THIS SCRIPT: whether the models still work.

Loading a model needs a real Metal device and 7-38 GB of weights. Before this
bump is merged, run locally and paste the output into the PR:

    pytest -m real_models -q tests/test_real_models.py

Check the output for skipped models: the pytest tier skips a GGUF that is not
downloaded. The strict local gate also covers long prompts and native/legacy Metal KV variants.
EOF
exit 0
