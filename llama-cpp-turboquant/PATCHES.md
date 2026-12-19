# Fork-local patches on top of upstream `llama.cpp`

`llama-cpp-turboquant/` is a vendored copy of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
plus a small set of fork-local changes. This file is the durable inventory of
those changes, so that bumping to a newer upstream is a mechanical replay
instead of an archaeology project.

The machine-readable form of this inventory lives at the repo root:

| file | meaning |
| --- | --- |
| `patches/PINNED_UPSTREAM` | the upstream commit the series applies to |
| `patches/000N-*.patch` | numbered patches, applied in order with `git apply` |

**Pinned upstream:** `e3f4539a85d2a2e25ad692aa27661ca271f0c054` (2026-12-18,
master, `metal : more rows a simdgroup for k-quant MUL_MAT_ID mat-vec (#34822)`,
504 commits after `74e7f4465`). Brings upstream's MoE cache follow-ups (`--moe-cache-mib`,
`--moe-cache-fit` #34318, macOS direct I/O for the cache #34226, in-graph lookup and fill
#33963), the disk prompt cache (`--cache-disk`, #32303), NemoChonk (#35028, #35052),
PTQ1_0 (#29672), native Metal F8_E4M3 and the split of `test-backend-ops` (#35075).
Rebased with the 3-way recipe below. Dropped because upstream now covers them:

- `0018-qwen4exp-mtp-hnorm.patch` **deleted**: it was the backport of #33778, which is in the pin.
- `0025-server-prompt-cache-disk-tier.patch` **replaced** by
  `0025-server-prompt-cache-disk-floor.patch`: upstream's `--cache-disk` (#32303) is the same
  design (LRU state files, written when the RAM cache drops a state and at stop/sleep, restored by
  longest prefix, also after a restart) and takes the same flag name, so the old tier could not be
  carried next to it. The new 0025 is a thin layer on upstream's, see its section.
- `0027-qwen4-dflash2-mixed-attention.patch` **deleted**: upstream #33695 adds the same capture
  (`llama_set_embeddings_layer_inp_attn`, selected by the drafter's `dflash.target_feature_tap`).
  No catalog drafter used ours.
- `0048-nemochonk.patch` **deleted**: #35028 and #35052 are in the pin (its own note said so).

Resolutions:

- 0001: upstream's `GGML_TYPE_PTQ1_0` is 143, so **`GGML_TYPE_COUNT` is 144** (TurboQuant keeps
  64-68; `LLAMA_FTYPE_MOSTLY_PTQ1_0` 143 does not collide with our 200/201). `GGML_OP_COUNT` stays
  102. CPU type switches list PTQ1_0 and TQ3_1S/TQ4_1S side by side. CUDA (not built here, best
  effort, compile on a CUDA box before relying on it): #34513 moved the vec FA helpers into
  `fattn-vec-quant.cuh`, so the turbo2/3/4 `vec_dot_fattn_vec_KQ_*` and `dequantize_V_*` and their
  dispatch moved there; the mul_mat code moved to `mm.cu`, so the TQ weight routing and the
  MUL_MAT_ID `is_tq_weight_id` guard moved with it; `fusion.cu` keeps the TQ exclusion with
  upstream's BF16 dst. Metal: upstream folded CPY support into `ggml_metal_supports_cpy_type`
  (TQ3_1S/TQ4_1S added as sources) and replaced `use_kv_f16` with
  `ggml_metal_op_flash_attn_ext_kv_type()`; the mixed K/V guard (different K and V types never take
  the F16 dequant path) moved into that function and the mixed-pair kernel names now test
  `kv_type == K type`. Vulkan keeps upstream's native-FP8 macros plus the turbo3 dequant pipeline.
- 0005: `common_chat_prompt_part::is_input` is a method now; diffusion stop reasons use the new
  `STOP_TYPE_LIMIT_CONTEXT` / `STOP_TYPE_LIMIT_TOKEN`.
- 0015: the FA pipeline getters take upstream's `kv_type` plus our `has_ibias`.
- 0016: `test_situ_glu` moved to `tests/test-backend-ops/other.cpp` (#35075 split the file).
- 0020: the MoE cache lookup still skips streamed layers and keeps upstream's new bias flag; mmap
  prefetch stays off under streaming and otherwise follows upstream's new RAM heuristic (#34074).
- 0023: upstream now runs F8_E4M3 mat-muls on Metal; TQ1_0 keeps its MUL_MAT-only exception and
  PTQ1_0 is rejected like upstream.
- 0037: upstream #34101 rewrote checkpoint thinning (keep the newest of every min-step span,
  walking back from the end); the prefix-end checkpoint is exempt from it as before.
- 0047: `needs_mem_idx` lists upstream's `NEMOCHONK` and our `MISTRAL5`.

Live on a 16 GB Mac (static build, Gemma 4 12B UD-Q4_K_XL and Qwen 3.6 35B-A3B UD-IQ2_M, load,
greedy generation, a tool call, vision with the projector): same tokens and speed as the previous
binary on every path, see the bump PR. The previous binary aborted on Gemma 4 12B with q8_0 K and
turbo4 V (`smem <= max_theadgroup_memory_size` in the FA encoder); this one runs it.

**Pin before that:** `74e7f44650e264c311e777cd894e24f9847dc050` (2026-12-03,
master `b12969`, `model: qwen4 (#33626)`, 366 commits after `6792507b7`; brings
the `qwen4exp` architecture with the `qwen4` pre-tokenizer). Rebased with the
3-way recipe below. Resolutions:

- 0001: `llama-bench` KV-type parsing moved to `common_parse_kv_cache_type` in
  `common/arg.cpp` (#32831), whose list already carries `turbo2/3/4`, so the
  bench hunk is dropped. TQ3_1S/TQ4_1S sit in the relocated
  `llama_ftype_get_default_type`. Metal: the TurboQuant tables follow
  upstream's new `value_type_4/value_type_2` templates in `common.h`, the TQ
  `mul_mm`/`mul_mm_id` instances use the new 7-argument template (after the
  BF16 `#endif`), and `fa_turbo.metal`/`fa_vec_turbo.metal` take upstream's new
  `FA_TYPES` lists (#32677 changed their arity; with the old lists the whole
  Metal library failed to compile, which `--version` and the script's asserts
  do not notice, so load a model after every bump). The ISWA Q pre-rotation
  calls the new `build_attn_mha(..., kq_b, nullptr, sinks, ...)`. CUDA: the
  mmvq fuse guard moved to `fusion.cu`, the TQ fused path returns false, the
  turbo D%64 guard sits next to upstream's indexed-bias block in `fattn.cu`,
  and the D=640 template instances are gone with upstream's. HIP keeps
  upstream `CU_CHECK` plus the shuffle macros. **`GGML_OP_COUNT` is 102**
  (upstream reached 101 on its own, so the TurboQuant bump to 101 merged as a
  no-op; the two static_asserts in `ggml.c` were fixed by hand).
- 0005: `no_forced_thinking` follows upstream's new `tokenize` and
  `json_schema` fields; `gemma4-common.h` drops the per-tensor `*_s` scales
  and DiffusionGemma's `build_attn` calls drop the `wo_s` argument, mirroring
  upstream's gemma4 (#28898).
  Two more found by the model gate on this pin: the router weight
  `ffn_gate_inp` is loaded with `TENSOR_NO_SCALE` like upstream's gemma4 (its
  `.scale` is the router's input scale, which the new automatic weight-scale
  check rejected, so the model did not load); and `process_token` tokenizes a
  committed diffusion block (`common_chat_input_tokenize`) instead of tagging
  the whole block with one token id. Upstream's chat parser now finds
  `<|tool_call>` and `<|channel>` by token id, so without it no tool call or
  thought was parsed from a DiffusionGemma reply.
- 0016: upstream now has its own `test_situ` (a fused-chain test), so ours is
  `test_situ_glu`.
- `0013-inkling2-loop-scales.patch` **deleted**: upstream #32704 is in the pin.
- `0014-metal-nvfp4-kernels.patch` **deleted**: upstream #32825 adds Metal
  NVFP4 for mul_mv, mul_mm, mul_mm_id, get_rows and cpy and enables it in
  `supports_op`.
- `0015-inkling-banded-attention.patch` **rewritten**, see below.

`0015-inkling-banded-attention.patch` is now a Metal port of upstream's
indexed flash-attention bias (#33063, CUDA/HIP only): `ggml_flash_attn_ext_set_bias`
puts the bias in `src[6]` and the bin indices in `src[7]`, and the score gets
`bias[bias_idxs[kv, q], head, q]` after scale and softcap. Upstream's Inkling 2
graph (#32948, #33186) already builds exactly that bias from the relative
positions, so the Unsloth stack (Inkling 1, the `FLASH_ATTN_EXT_BANDED` op, its
CUDA kernels and graph slimming) is no longer needed and is not carried. Without
this patch Metal rejects the biased op, so attention either leaves the GPU or
runs without flash attention: at 128K that is a 19.2 GB Metal compute buffer.
The patch adds the bias to the half8x8 kernel (`fa_common.metal`, function
constant `FC_FLASH_ATTN_EXT + 5`) and the M5 tensor kernel (`fa_tensor.metal`,
`FC_FLASH_ATTN_EXT_TENSOR + 4`), keeps biased attention off the vec and sparse
paths, and allows it in `supports_op` only for an indexed F32 bias with I32
indices, no K/V row lists and no turbo K/V. test-backend-ops: all 38 indexed-bias
cases Metal supports pass (row lists and F8 K/V report not supported), and the
bias adds no error over plain FA (NMSE about 4.5e-8 against 4.8e-8 without it at
the Inkling shape). Inkling 2 Mini UD-Q4_K_XL at 128K, `-ub 512`, f16 KV: Metal
compute buffer 1086 MiB (the previous 0015 on `6792507b7`: 892 MiB; the bin
indices are an I32 input of n_kv x n_ubatch, about 256 MiB at 128K), 2 graph
splits, no CPU-resident weights beyond the usual 469 MiB, flash attention on.
Greedy output is token-identical to the previous build on a short prompt; on a
5K-token prompt the paths drift apart within a few tokens, as do CPU flash
attention and non-flash attention on the same build, because this model is
sensitive to f16 rounding. **Delete it** once upstream Metal supports the
indexed bias.

`0016-situ-glu-op.patch` takes the SiTU GLU op from unslothai #403
(`GGML_GLU_OP_SITU`, CPU/CUDA/Vulkan) and adds the Metal kernel it lacked
(`kernel_situ_f32/f16`), so the MoE SiTU chain is one op: 384 fewer graph
nodes per Inkling step. #403's graph rewrite is not taken; upstream's own
slimming (#32948) covers the same code. The DSpark drafter (ggml-org
#32218/#32773) is not taken either: it changed greedy output on Inkling
(longer hidden reasoning, different answers).

The upstream test `test_flash_attn_ext_kv_rows(..., kv=257, ...)` asserts on
Metal (`ne11_attn % OP_FLASH_ATTN_EXT_NCPSG == 0`): upstream's `supports_op`
accepts row lists that are not a multiple of the chunk size. The KV cache pads
row lists to 256, so inference never hits it; it is upstream's, not ours.

**Pin before that:** `6792507b7f611a6fc68bfae3eeae85e88017fc60` (2026-11-21,
master, 244 commits after `v1.0.0`; brings `inkling2_loop`, #32694), with
0013 (upstream #32704), 0014 (Metal NVFP4 from unslothai #348) and the Unsloth
version of 0015 (unslothai #378/#385/#386/#404).
**Pin before that:** `b1b770d90d94cad9e9ea5b993bdbc383a522fb28` (2026-11-13,
tag `v1.0.0`, 148 commits after `7d7f02875`). Rebased with the 3-way recipe below:
0001 kept upstream's new `GGML_TYPE_F8_E4M3` CUDA paths beside the TurboQuant
ones (convert, fattn vec/common/mma, mul_mat and mul_mat_id dispatch),
`GGML_OP_COUNT` is 100 (upstream removed three ops), and the KV cache layer
keeps upstream's per-layer `k_cache_s`/`v_cache_s` scales beside the
TurboQuant rotation tensors; 0005 adds `no_forced_thinking` after upstream's
new `media_allow_private_urls` server parameter. The other patches replayed
unchanged.

**Pin before that:** `7d7f0287530bc8981690f361d8c1627dbae1c99a` (2026-11-08,
master, `mtmd: refactoring: remove clip.h, consolidate code into mtmd (#31865)`,
269 commits after `338fce651`, the previous pin). Rebased with the 3-way recipe
below: 0001 needed upstream's new `GGML_TYPE_F8_E4M3` (43), `FC_GROUP_NORM`
(TurboQuant's Metal constant moved to 2600), the `kv_rows` argument to
`build_attn_mha` and per-layer `self_v_rot[il]`; 0005 needed the new
`llm_attn_mask` struct (`self_attn_mask.raw`), keeps its own `encode()` output
handling, and its diffusion reply cleanup gained a third case: with this upstream's
flash attention the model can answer a tool result as ONE closed thought block with
nothing after it (`<|channel>thought. answer<channel|>`), which the parser filed
entirely as reasoning (the model gate's tool-loop check caught the empty reply).
0004 no longer ships raw benchmark logs.

**Previous pins:** `338fce6511c744893cc0d3d958b275f40552c7a4` (2026-10-27), `62df1815bc053066761f4eac58e288f23778e164` (2026-10-14),
`5c8854fd88319125125dc4b836c98b1b215b0f23` (2026-10-11),
`62a6f74bab748b1755f4cd8dfc0871caf865c6c8` (2026-10-11), `836d57176dc699a726c55418e4f96b8ca628e1bf` (2026-10-03),
`3f545beccee69d9975f466ec7e45fd9aacd8ba90` (2026-08-22), and before it `c08d28d08871715fd68accffaeeb76ddcaede658` (2026-04-05). That
commit was never recorded anywhere; it was recovered for this bump by
blob-matching the vendored tree against upstream history. Do not let that
happen again — update `patches/PINNED_UPSTREAM` on every bump.

## How to bump

`scripts/bump_upstream.sh --ref <new-sha> --sync` does the whole thing when
every patch still applies: replay, source assertions, static build,
self-containment check, sync into this directory (honouring the vendoring
exclusions below), and the `patches/PINNED_UPSTREAM` update.

When a patch no longer applies, do **not** hand-edit reject hunks out of
`git apply`. It has no merge base, so six weeks of drift produced 26 rejects
across 12 files at the 2026-10-03 bump. Turn the series into real history and
let git do a 3-way merge instead; that cut the same bump to 10 conflicted files,
most of them one hunk each:

```sh
git clone https://github.com/ggml-org/llama.cpp upstream && cd upstream
git checkout -b fork-old "$(cat /path/to/patches/PINNED_UPSTREAM)"
# If `upstream` was cloned from a local blobless clone, git drops the promisor
# settings and the checkout fails with "unable to read sha1 file". Restore them
# first: git config remote.origin.promisor true &&
#        git config remote.origin.partialclonefilter blob:none
# `git apply --3way` cannot be used with these patches (no preimage blobs);
# the fork-old -> rebase route below is the one that works.
for p in /path/to/patches/*.patch; do
  git apply --index "$p" && git commit -qm "$(basename "$p" .patch)"
done
git rebase <new-sha>            # resolve, `git add`, `git rebase --continue`
# build + test here, committing fixes with `git commit --fixup=<patch commit>`
GIT_SEQUENCE_EDITOR=true git rebase -i --autosquash <new-sha>
# one plain diff per commit, in order (no author headers end up in the repo):
git diff --binary <new-sha> <c1> > 0001-….patch ; git diff --binary <c1> <c2> > 0002-….patch ; …
```

Then run `scripts/bump_upstream.sh --ref <new-sha> --sync --force` so the
regenerated series is proven to replay from a pristine clone before it lands.
`UPSTREAM_REPO=file:///path/to/that/clone` avoids a second network clone.

### Vendoring exclusions

The vendored copy deliberately omits these upstream top-level paths:
`tests/`, `examples/`, `docs/`, `.github/`, `models/`, `media/`, `grammars/`,
`benches/`, `pocs/`, `ci/`, `build-xcframework.sh`.

## Hard gates before any bump is considered done

1. Static build links nothing from Homebrew:
   `otool -L build/bin/llama-server | grep /opt/homebrew` must be **empty**.
   A previous rebuild linked Homebrew `libssl` and would have broken every user
   without Homebrew installed. `-DLLAMA_OPENSSL=OFF` is what prevents it
   (upstream defaults it ON); the bump script was missing that flag until the
   2026-10-03 bump, where this gate caught exactly that binary.
2. `bash dev/verify_models.sh` — **all 11** bundled-server configs pass
   (load + generate + tool-call, including the `turbo4` KV path and
   DiffusionGemma on the same binary).

A bump that regresses a working model is strictly worse than staying stale.

---

## The patches

### `0001-turboquant.patch` — TurboQuant KV cache + TQ weight quants

The product's headline feature. Zero upstream equivalent.

Two sub-features that are **inseparable in practice** — they share the WHT
rotation machinery, the ggml type-traits tables, and the Metal/CUDA kernel
files, so splitting them yields patches that do not independently compile:

**(a) TurboQuant KV cache** — `--cache-type-k/-v turbo2|turbo3|turbo4`
- `GGML_TYPE_TURBO2_0` / `TURBO3_0` / `TURBO4_0`, `GGML_OP_TURBO_WHT`
- `ggml/src/ggml-metal/turbo-matrices.h`, `turbo-wht.h`, `ggml-metal.metal`
- `ggml/src/ggml-turbo-quant.c`, `src/turbo-rotation-data{,-32}.h`
- `src/llama-kv-cache.{h,cpp}`, `src/llama-graph.cpp`, `src/llama-context.cpp`
- CLI plumbing in `common/arg.cpp`, `tools/llama-bench`

**(b) TQ3_1S / TQ4_1S weight quants** — WHT-rotated Lloyd-Max
- `GGML_TYPE_TQ3_1S` / `TQ4_1S`, `LLAMA_FTYPE_MOSTLY_TQ3_1S` / `TQ4_1S`
- `ggml/src/ggml-quants.{c,h}`, `src/llama-quant.cpp`, `tools/quantize`

#### ⚠ Enum renumbering — read this before touching the type ids

A `ggml_type` id is **serialised into the GGUF tensor header**, and a
`llama_ftype` is serialised as `general.file_type`. If upstream takes an id we
already use, a merge does not fail to compile — it silently *reinterprets
tensor data*.

That is exactly what happened at this bump: the fork held 41/42/43 for the
TURBO types and 44/45 for the TQ types, and upstream took 41 (`GGML_TYPE_Q1_0`)
and 42 (`GGML_TYPE_Q2_0`).

The fork types were therefore moved into **reserved high blocks** with ~20 ids
of runway, so this class of collision cannot recur:

| symbol | old | new |
| --- | --- | --- |
| `GGML_TYPE_TURBO3_0` | 41 | **64** |
| `GGML_TYPE_TURBO4_0` | 42 | **65** |
| `GGML_TYPE_TURBO2_0` | 43 | **66** |
| `GGML_TYPE_TQ3_1S` | 44 | **67** |
| `GGML_TYPE_TQ4_1S` | 45 | **68** |
| `GGML_TYPE_COUNT` | 46 | **69** |
| `LLAMA_FTYPE_MOSTLY_TQ3_1S` | 43 | **200** |
| `LLAMA_FTYPE_MOSTLY_TQ4_1S` | 44 | **201** |

`gguf-py/gguf/constants.py` mirrors all of the above and must be kept in sync.

The three TURBO types are KV-cache-only and never appear in a GGUF, so
renumbering them is free. TQ3_1S/TQ4_1S *are* weight types, but no catalog
model and no code in localcode's `src/` uses them, so renumbering them now was
free too — and it was the only cheap moment to do it. **Any pre-existing
TQ3_1S/TQ4_1S GGUF must be requantized.** None are known to exist.

#### Metal layout since the 2026-10-03 bump

Upstream deleted the monolithic `ggml-metal.metal` (#26561, #29329): Metal is
now one library per `ggml/src/ggml-metal/kernels/<name>.metal`, compiled in
parallel, with shared code in `kernels/*.h`. The TurboQuant shader delta
(2,015 lines in the old file) was redistributed, not rewritten:

| where | what |
| --- | --- |
| `kernels/common.h` | WHT sign tables, `turbo_fwht_128*`, `turbo_rotate_*`, all centroid / midpoint LUTs (every kernel file sees them) |
| `kernels/quantize.h` | `quantize_turbo{2,3,4}_0` |
| `kernels/dequantize.h` | `dequantize_turbo{2,3,4}_0` (+ `_t4`), and the TQ3_1S / TQ4_1S constants and dequantizers |
| `kernels/turbo.metal` (new) | `kernel_turbo_wht`, `kernel_turbo4_dequant_f16`, `kernel_set_rows_turbo{,2,4}` and their instantiations |
| `kernels/fa_turbo.metal` (new) | non-vec flash-attention instantiations for every turbo / turbo-q8_0 K/V pair |
| `kernels/fa_vec_turbo.metal` (new) | the same for the vec kernel, baseline config only (see below) |
| `kernels/fa_vec_common.metal` | the `TURBO_SPARSE_V` skip in the quantized-V loop |
| `kernels/mul_mv.metal`, `mul_mm.metal`, `quantize.metal` | TQ3_1S / TQ4_1S mat-vec kernels and `mul_mm` / `mul_mm_id` / `mul_mv_ext` / `mul_mv_id` / `cpy` / `get_rows` instantiations; larger `mul_mm_id_map0` tiles (32…256) |

**A new kernel file must be registered twice**: in `METALLIB_KERNEL_SOURCES`
(`ggml-metal/CMakeLists.txt`) and in the `GGML_METAL_LIBS` X-macro
(`ggml-metal-device.m`). The bump script asserts both for the three turbo files.

Host-side decisions that differ from the pre-bump fork:

- **Flash-attention pipeline names.** The fork used to rename every FA kernel to
  `k<K>_v<V>`. Now symmetric K/V keeps upstream's single-type name
  (`kernel_flash_attn_ext_turbo4_dk128_dv128`) and only mixed pairs encode both
  (`…_kturbo4_vq8_0_…`), so upstream's own instantiation files are untouched.
- **Vec kernel: baseline only.** Upstream instantiates tuned `_q<Q>_ne<NE>`
  variants per dtype and picks them from `ggml_metal_tuning::fa_vec_pick`. The
  table has no turbo entries, so the pick always falls back to the baseline
  (`Q=1`, `NE=fa_vec_baseline_ne(dk,dv)`), which is what `fa_vec_turbo.metal`
  instantiates. If the baseline NE table changes upstream, regenerate that file.
- **`TURBO_SPARSE_V`** now skips a cache position only when the attention weight
  is negligible for *every* query in the threadgroup (upstream batches `Q`
  queries per threadgroup; the old check assumed one).
- **`use_kv_f16`** (upstream's dequantize-KV-to-F16 prefill path, #27390) is
  disabled for mixed K/V pairs; it assumes one type for both.
- **`FC_TURBO_WHT`** moved 1700 → 2300 → 2400 → 2500; upstream took 1700 (`FC_NORM`),
  then 2300 (`FC_MUL_MV_MMA`, the few-row MMA mat-mul added in v0.6.0), then
  2400 (`FC_TOP_K_MASK`, at the 2026-10-27 bump).
  The TQ3_1S / TQ4_1S dispatch condition in `ggml_metal_op_mul_mat_mv` is the
  only other v0.6.0 touch point: upstream moved that body into a helper.
- **Compile-time knobs** (`TURBO_USE_4MAG`, `TURBO_SPARSE_V`,
  `TURBO_PROFILE_MODE`) are set on the shared `prep` dictionary in
  `ggml_metal_library_init`, so every per-kind library sees them.

Measured after the port (gemma-4-12b Q4_K_XL, 16 prompts, mean KL of the first
generated token's top-20 distribution against the same binary's f16 KV):

| K / V | pre-bump binary | post-bump binary |
| --- | --- | --- |
| q8_0 / q8_0 | 0.0000 | 0.0000 |
| turbo4 / turbo4 | 0.0005 | 0.0014 |
| turbo3 / turbo3 | 0.0699 | 0.0009 |
| turbo3 / q8_0 | 0.0448 | 0.0527 |
| turbo4 / turbo2 | 0.0017 | 0.0099 |
| q8_0 / turbo2 | 0.0023 | 0.0017 |
| turbo2 / turbo2 | 5.58 | 4.97 |

**turbo2 as the K type is a precision limit, not a kernel bug** (re-measured
2026-10-04). The first-token metric above is too weak to judge this: with short
prompts the cache barely matters, and the same metric puts f16 on CPU 0.58 KL
away from f16 on Metal. A teacher-forced run settles it (gemma-4-12b Q4_K_XL,
96 positions of one passage, incremental decode so every step reads the cache):

| K / V | backend | perplexity | top-1 same as f16 Metal |
| --- | --- | --- | --- |
| f16 / f16 | Metal | 24.7 | 96/96 |
| f16 / f16 | CPU | 23.4 | 83/96 |
| q8_0 / q8_0 | Metal | 24.0 | 93/96 |
| turbo4 / turbo4 | Metal | 25.2 | 75/96 |
| turbo3 / q8_0 | Metal | 38.8 | 69/96 |
| turbo3 / turbo3 | Metal | 52.8 | 54/96 |
| q8_0 / turbo2 | Metal | 67.1 | 50/96 |
| turbo2 / q8_0 | Metal | 65.5 | 56/96 |
| turbo2 / q8_0 | CPU | 55.3 | 52/96 |
| turbo2 / turbo2 | Metal | 54.2 | 44/96 |
| turbo2 / turbo2 | CPU | 72.5 | 40/96 |

Metal and the CPU reference path lose the same amount, so the Metal kernels are
doing what the design says. The design is the limit: a 2-bit Lloyd-Max code on
the rotated unit vector reaches cosine 0.94 with the original (0.98 at 3 bits),
about a third of each key's length in error, and attention logits take that
error directly. There is nothing to repair in a kernel. localcode therefore
never passes turbo2 as the key type: `kv_cache_type_k = "turbo2"` launches with
q8_0 keys (`runtime.py`, covered by `test_turbo2_keys_fall_back_to_q8_0`).

The same run shows every type below turbo4 costs real quality on this model,
turbo2 and turbo3 values included. The shipped default (q8_0 / q8_0) and
turbo4 are the only pairs within noise of f16. One passage of 96 tokens is a
small sample; treat the ranking as solid and the exact numbers as rough.

#### Rebased at the 2026-10-27 bump

Every conflict was an append-at-the-same-spot collision with new upstream code;
no TurboQuant behaviour changed.

- Upstream added the `GGML_OP_TOP_K_MASK` op (CPU, Metal) and the BF16
  tensor flash-attention kernel `kernels/fa_tensor.metal`. `GGML_OP_TURBO_WHT`
  now follows `TOP_K_MASK` in the op enum, name and symbol tables
  (`GGML_OP_COUNT` 102 → 103), and `fa_turbo` follows `fa_tensor` in both
  Metal registration lists. `FC_TURBO_WHT` moved to 2500 (see above).
- Upstream moved KV buffer allocation into `llama_memory_bufs::emplace()`
  (#31141, #31200), which allocates and clears the buffer itself, and moved
  `no_alloc` out of `llama_hparams`. The turbo rotation matrices and the InnerQ
  identity scale are now written right after `emplace()` (so still after the
  clear), gated on `ctxs_bufs.no_alloc` instead of `model.hparams.no_alloc`.

#### Known gaps deliberately accepted at the 2026-10-03 bump

- **Metal TQ-weight rotated fast path removed entirely.** The previous bump
  left `get_pipeline_mul_mm_tq_rotated` / `tq3_rotate_act` and the in-place
  activation rotation in `mul_mat_id` half-wired; they are gone, along with the
  `*_rotated` dequantizers and the concurrency-reset hack they needed.
  TQ3_1S / TQ4_1S weights run the generic `mul_mv` / `mul_mm` kernels. No
  catalog model uses these types.
- **CUDA turbo flash-attention instances are no longer compiled.** Upstream
  replaced the hand-listed `fattn-vec-instance-*.cu` files with a generator
  driven by `GGML_CUDA_FA_QUANTS`, which only accepts upstream's type names.
  Turbo K/V on CUDA therefore takes upstream's convert-to-F16 fallback (correct
  but slow), and the fork's `template-instances/*turbo*.cu` files are dead until
  the generator is taught the turbo types. **Not built or tested**: only Metal
  ships.
- **The extra 512 bytes of FA-vec threadgroup memory** ("turbo block cache") was
  dropped; nothing in the kernel read it.

#### Known gaps deliberately accepted at the 2026-08-22 bump

- **Metal TQ-weight `mul_mm` fast path dropped.** Upstream restructured the
  `mul_mm` dispatch (pipelines now carry `nr0`/`nr1`/`nsg`); the fork's
  "rotate activations → rotated mul_mm → un-rotate" path did not survive.
  TQ3_1S/TQ4_1S weights now take the generic path. Safe because no shipped
  model uses these types. `get_pipeline_mul_mm_tq_rotated` and
  `get_pipeline_tq3_rotate_act` are no longer called.
- **Upstream's own activation rotation is defaulted OFF.** Master gained
  graph-level `attn_rot_k`/`attn_rot_v` (default on for quantized KV). This
  fork rotates inside the KV kernels, so upstream's rotation would be a second,
  redundant rotation. `LLAMA_ATTN_ROT_DISABLE` now defaults to `true`;
  set it to `0` to opt back in. Worth re-evaluating for non-turbo KV types.
  At the 2026-10-14 bump upstream added a per-model switch
  (`llama_model_set_attn_rot`, `model.attn_rot`); the two compose as
  `!model.attn_rot || (env ? atoi(env) != 0 : true)`, so the fork default
  (off) and the env opt-in are unchanged and the model switch can only turn
  it further off.
- **`mul_mm_id_map0` threadgroup memory cap (32 KB).** At the 2026-10-14 bump
  upstream rewrote `kernel_mul_mm_id_map0` (#30373, duplicate expert ids): its
  smem is now `2*ne02*4 + ne02*ne20*2` (per-expert count + base, then id
  staging). The fork keeps upstream's formula and its own clamp to 32768
  after `GGML_PAD`, and the fork's larger `map0` instantiations (32..256)
  still apply to the new kernel.
- **CUDA RDNA `DKQ=640` flash-attention tuning** now reuses upstream's
  `576,512` RDNA numbers rather than the fork's own tuned values.
- **Vulkan `rte` shader variants** for TURBO3_0 are gone; upstream removed the
  `float_controls_rte_fp16` split they hung off.

Only the Metal path is compiled in the shipped macOS wheel
(`-DGGML_METAL=ON`), so the CUDA/Vulkan/WebGPU notes above are not
product-affecting today.

### `0002-server-no-context-cap.patch` — do not cap `n_ctx` to the training context

`tools/server/server-context.cpp`. Upstream clamps a requested slot context to
the model's training context. localcode configures rope scaling
(`--rope-scale` / `--rope-scaling yarn`) to run beyond it, so the clamp is
replaced with a warning. No upstream equivalent. Since the 2026-10-03 bump the
clamp lives in `n_ctx_slot()` (the `std::min` against `n_ctx_train`), and
`load_model()` only reports it; the patch edits both.

### `0004-fork-local-bench-scripts.patch` — bench artifacts

`scripts/turbo-quality-gate.sh`, `scripts/bench-smem-m5.sh` and two recorded
benchmark outputs. Development aids, not product code. Safe to drop if they
ever conflict.

### `0005-diffusion-gemma-pr24423.patch` — DiffusionGemma (upstream PR #24423) inside llama-server

**Status: OPEN upstream PR, unmerged.** [ggml-org/llama.cpp#24423](https://github.com/ggml-org/llama.cpp/pull/24423),
vendored at head SHA `daca8075d871483545dd85d58ce11970b304b541`.
**When it merges, keep only the fork-local server integration below** (the PR
itself does not touch `tools/server`); bump past it and shrink this patch to
those hunks.

Adds the `diffusion-gemma` architecture (`src/models/diffusion-gemma.cpp`,
`src/models/gemma4-common.h`, `LLM_ARCH_DIFFUSION_GEMMA` plumbing in
`llama-arch`/`llama-model`/`llama-context`, `llama_set_causal_attn` support,
`diffusion.*` GGUF keys in `gguf-py`), the entropy-bound block-diffusion
decoder, the `--diffusion-eb*` / `--diffusion-blocks` / `--diffusion-kv-cache`
/ `--diffusion-gpu-sampling*` CLI flags, and a CUDA on-device sampling kernel
(`ggml-cuda/diffusion-sampling.cu`, not compiled in the Metal wheel).

#### Fork-local: the denoiser runs inside `llama-server`

The PR ships its own programs (`llama-diffusion-cli`, two stdin "servers") and
touches `tools/server` zero times: diffusion generates by iterative denoising
of a whole 256-token canvas, not by autoregressive decode, so the server's
slot/completion loop has nowhere to host it. The product mandate is **one
binary, one process, `/v1/chat/completions` for everything**, so this patch
hosts the denoiser in the server instead. Shipped binary list: exactly
`llama-server`.

| file | what |
| --- | --- |
| `common/common.cpp` | `common_init_result` enables `llama_diffusion_set_sc()` between model load and context creation for canvas diffusion models (the graph reserve must size the self-conditioning input). No-op for every other arch. |
| `tools/server/server-context.cpp` | `diffusion_probe()` (vocab-only GGUF peek before the context exists: single slot, `ctx_shift`/`cache_reuse`/`fit`/`warmup` off, `n_ubatch >= canvas`, `n_outputs_max = canvas`), `diffusion_init()` (entropy-bound params from GGUF metadata, prompt-KV cache + device SC auto on single GPU, `llama_set_causal_attn(false)`), and `diffusion_process_slot()`: `update_slots()` routes every task there. It applies the **same** chat template / tokenizer as any model (so OpenAI `tools` and `<\|channel>thought…` reasoning work through the normal chat parser), maps `max_tokens` to `n_blocks = ceil(max_tokens / 256)`, runs `diffusion_generate_entropy_bound()` block by block, commits each finished block and feeds its text through `process_token()` (stop strings, budget, EOG) as ONE streaming chunk, and finishes through `send_final_response()`. `finish_reason` is `stop` on EOG / repetition stop, `length` when the block budget is exhausted. `seed` is honoured; unset draws a fresh one except at `temperature: 0`, where it is pinned so the turn is reproducible. |
| `tools/server/CMakeLists.txt` | links the `llama-diffusion` static library (the loop) into `server-context`. |
| `tools/server/server-queue.{h,cpp}` | `server_queue::has_pending_cancel(id)`: the denoiser's per-step callback polls it (4x/s) so a client disconnect aborts the turn within a step, instead of the server denoising the abandoned request to completion before the queued CANCEL is even looked at. |
| `tools/diffusion/*` | the denoising loop, now a library plus an **opt-in** CLI (`-DLLAMA_BUILD_DIFFUSION_TOOLS=ON`, dev aid, not shipped). `diffusion_trim_canvas()` moved here and **fixed**: the PR's repetition-loop detector compared only every other token at stride 2, so any comma-separated list (`, tides, salt, blue`) was cut as a "loop". It now requires a genuinely periodic run. |
| `tools/diffusion-gemma-server/*` | the PR's stdin servers, opt-in only (same flag), not shipped. |

Constraints, by design: single slot, strictly synchronous (one request at a
time, `n_parallel` is forced to 1), text only (no mtmd). A client disconnect
is honoured between denoise steps (~100 ms), not mid-step. `/props`, `/v1/models`, `/health` and `/slots`
are the stock endpoints and need no special-casing. The request must leave
room for one canvas: `prompt + 256 <= n_ctx`, else `ERROR_TYPE_EXCEED_CONTEXT_SIZE`.

Known model behaviour, not a server bug: with `chat_template_kwargs:
{"enable_thinking": false}` the model emits end-of-generation at canvas
position 0 (empty reply) on every seed. The Gemma-4 template variant is one
this checkpoint was not trained on. localcode never sends it for this arch
(`reasoning_capabilities` → `NONE`); `dev/verify_models.sh` omits it for the
diffusion line.

#### Relocation: `examples/diffusion*` → `tools/diffusion*`

Upstream keeps these under `examples/`, which this vendored tree omits
entirely (see *Vendoring exclusions*). They are product code for us (the
library is linked into the server), so they live under `tools/diffusion/` and
`tools/diffusion-gemma-server/` and are wired into `tools/CMakeLists.txt`.
The shipped build stays `-DLLAMA_BUILD_EXAMPLES=OFF` and one cmake invocation
produces `llama-server` only. `diffusion-gemma-eval` was dropped (eval harness,
not product).

#### Other fork-local edits on top of the PR

- `common/arg.cpp`: `-no-cnv` gained `LLAMA_EXAMPLE_DIFFUSION` (the PR put it
  on the `-cnv` option; upstream had since narrowed that option's example set,
  so the hunk needed re-targeting).
- `diffusion-gemma-visual-server.cpp`: `chat.h` now takes `common_json`, not
  nlohmann; the request is parsed once more with `common_json::parse` for the
  chat-template calls.
- `common/parsers/gemma4.cpp` (was `common/chat.cpp` until upstream moved the
  per-template inits into `common/parsers/`): the Gemma 4 format's `preserved_tokens` gained `<|"|>`,
  the string delimiter of the tool-call syntax (`call:f{path:<|"|>.<|"|>}`).
  The server renders a CONTROL token into the generated text only if the
  format preserves it. The official Gemma 4 GGUFs and our
  `diffusiongemma-*-Q4_K_M` export it as USER_DEFINED (always rendered), but
  `diffusiongemma-26B-A4B-it-BF16.gguf` exports it as CONTROL, so the text
  handed to the parser read `{path:.}`, the PEG grammar rejected the call and
  `/v1/chat/completions` returned empty content and null `tool_calls` for
  every tool turn (the model's own output was correct; the loss happened in
  token-to-text). Applies to the autoregressive path too. Suitable upstream.

#### API drift fixed at the 2026-10-03 bump

- `hparams.n_ff_exp` became per-layer (`n_ff_exp_arr` / `n_ff_exp()`);
  `diffusion-gemma.cpp` now loads it with `get_key_or_arr(…, false)` exactly as
  upstream `gemma4.cpp` does.
- `llama_batch_allocr::init()` takes `(batch, vocab, output_all)` and
  `llama_batch_ext` has no `n_tokens`; the memoryless-encode `output_all`
  computation uses `batch_inp.tokens.size()`.

#### Verified (2026-08-23, M-series, `diffusiongemma-26B-A4B-it-Q4_K_M.gguf`)

`llama-server -m … -c 8192 -ngl 999 --jinja -fa on` loads in ~18 s and answers
`/v1/chat/completions` from one resident process: text (`Reply with exactly:
OK` → `OK`, reproducible at temperature 0), a second request with no reload,
streaming one SSE chunk per committed block, a `get_weather` tool call through
the OpenAI `tools` key, `max_tokens` honoured exactly, ~55 tok/s over a
4-block answer. `otool -L` shows only system frameworks.

**Thought-channel handling (2026-10-09).** DiffusionGemma opens `<|channel>thought`
itself and cannot be told not to (`--reasoning off` ends generation at canvas
position 0). Two server-side rules in `update_slots_diffusion` keep the reply
usable with the Gemma 4 parser on (`--reasoning-format auto`): a leading EMPTY
thought block (`<|channel>thought\n<channel|>`, what the model emits after a
tool result) is dropped before parsing, since the parser otherwise filed the
answer after it as reasoning; and a one-block reply that opens a thought and
ends without closing it is treated as the answer. `server_chat_params::
no_forced_thinking` additionally strips a thought opener the template appends
after a tool response, so the model always decides itself. Verified: plain
question, one-word reply, tool call, post-tool answer, streamed and not.

**2026-10-11 bump:** upstream's `chat : refactor API` (#30210) replaced
`common_chat_templates_apply()` in `oaicompat_chat_params_parse` with a
`common_chat_session` whose prompt and generation prompt are private and
already tokenised, so the `no_forced_thinking` opener strip can no longer live
in `tools/server/server-common.cpp`. It is now a `bool no_forced_thinking` on
`common_chat_session_params` (`common/chat.h`) applied to `applied.prompt` /
`applied.generation_prompt` at the top of the `common_chat_session` constructor
(`common/chat.cpp`), before the parser's generation prompt is tokenised, so
prompt, parser prefix and the emitted generation prompt stay consistent;
`server-common.cpp` only forwards the flag. Everything else in the patch
rebased unchanged (upstream still has no DiffusionGemma, no denoiser, no
thought-channel rules).

**2026-10-14 bump:** upstream's `chat: replace output string with parts`
(#30389) turned `common_chat_params::prompt` into a `common_chat_prompt`
(template parts and user-input parts). The `no_forced_thinking` strip now
trims the opener from the last prompt part, and only when that part is
template text (the opener is never user input). `tools/diffusion/diffusion-cli.cpp`
and `tools/diffusion-gemma-server/diffusion-gemma-visual-server.cpp` take
`.prompt.str()`. Upstream's no-cache attention now pads K/V to the mask's KV
dimension (#30416); the DiffusionGemma masks are built at the exact K/V
length, so no padding is added for them.

### `0007-dflash-mtmd-zero-fill.patch` — images with a DFlash drafter

**Status: open upstream.** Still needed at the 2026-10-11 pin: upstream's #30257
(`spec: properly handle mtmd input for mtp`) fixes only the MTP drafter, not
DFlash. Minimal port of
[ggml-org/llama.cpp#30220](https://github.com/ggml-org/llama.cpp/pull/30220)
(issue [#27408](https://github.com/ggml-org/llama.cpp/issues/27408)). **When
upstream merges a fix for #27408, delete this patch** and re-run the model gate's
vision check on every DFlash model.

mtmd image chunks are decoded into the target context by the mtmd helper and
never pass through the DFlash `process()` hook, so the draft KV cache is left
with a positional hole and the next injection fails the consecutive-position
check: `llama_process(ctx_dft) failed rc=-1` and HTTP 500 on every image
request when `--spec-type draft-dflash` is loaded. Upstream's earlier #28587
(in the pinned tree) skips M-RoPE-pinned image batches but leaves the hole.
The patch seeds the hole with zero target-layer features. Drafted tokens are
still verified by the target, so output is unchanged; only draft acceptance
right after an image drops.

Found by the shipping gate's vision check (`scripts/verify_models.py`), which
sends one image to every model that pairs a projector: Qwen 3.6 35B-A3B with
its ggml-org DFlash drafter answered 500 on both quants, text requests and
partial-prefix reuse were fine, and the same request without the drafter or
with Gemma's MTP drafter passed.

## Retired at the 2026-08-22 bump

Patches that no longer exist because upstream implemented the same thing,
usually better. **Do not resurrect these.**

### qwen35 MTP guard — retired, upstream is now strictly better

This was the fork's most fragile patch and the one that broke Qwen 3.8 27B on a
previous bump attempt (`missing tensor 'blk.64.ssm_conv1d.weight'`). It marked
the trailing Multi-Token-Prediction block as not-a-transformer-layer by hand,
in the giant `switch (arch)` blocks of `llama-model.cpp`.

Upstream now models MTP as a first-class concept:

- `hparams.n_layer_nextn`, and `hparams.n_layer()` (effective, excludes MTP)
  versus `hparams.n_layer_all`
- `is_recr_impl[i] = (i < hparams.n_layer()) && ...` — literally our guard
- `src/models/qwen35.cpp::load_block_mtp()` actually *loads* the `nextn.*`
  tensors instead of merely claiming them
- `LLM_GRAPH_TYPE_DECODER_MTP` + `graph_mtp` — it can *run* the MTP head

Upstream also independently reclassified the `NEXTN_*` tensors as
`LLM_TENSOR_LAYER_REPEATING`, which was the other half of our patch.

### Cherry-picks absorbed by upstream

- **Gemma 4 tokenizer fixes** (`add_bos` override, BPE byte-fallback in
  `token_to_byte`, `LLAMA_TOKEN_ATTR_BYTE` in `token_to_piece`) — all in master.
- **HunyuanOCR chat template** — generalised upstream to `HUNYUAN_VL`.

### Reverse drift discarded

Hunks that looked like fork changes but were only the vendored tree being
*older* than upstream. These were dropped in favour of upstream:
`src/unicode.cpp` (would have deleted upstream's newline regex splitter),
`ggml/src/ggml-webgpu/ggml-webgpu.cpp`, `tools/server/server-task.h` and the
timing-field initialisers in `server-context.cpp`, and `common/download.cpp`
(upstream's version adds GGUF-split handling).

This category is the reason a bump must diff against a *known* base commit
rather than against whatever upstream happens to be today.

## Watch list for the next bump

- **Muse Glimmer thinking tags.** Upstream's
  `common_chat_params_init_muse_glimmer()` sets `supports_thinking = true` and
  a PEG grammar for ` to=self<|message|>` … `<|eom|>`, but does **not** set
  `thinking_start_tag` / `thinking_end_tags`. Upstream PR **#27475** proposes
  exactly that. If Muse returns empty `content`, that is the first thing to
  check; add it as a fork patch and drop it when #27475 merges.
- **`ggml_mul_mat_aux()`** in `src/llama-kv-cache.cpp` may now be dead —
  upstream replaced its call site with `llama_mul_mat_hadamard()`.
- **CUDA `GET_ROWS` claims TQ4_1S/TQ3_1S support** in `supports_op`, but
  `ggml-cuda/getrows.cu` has no TQ case and would `GGML_ABORT`. Pre-existing,
  not introduced by the bump, but it should be decided one way or the other.

## Mixed-KV Metal vector selection

Mixed q8/TurboQuant and symmetric TurboQuant caches have baseline vector
kernels only. Select by both K and V types, keeping these caches on baseline
Q/NE variants. Standard symmetric caches retain their upstream tuning. A
missing pipeline is checked before querying its thread limit. The regression
case is an 8K-token Qwen prompt followed by decode with q8 keys/TurboQuant
values and the tensor API disabled; it previously SIGSEGVed at the pipeline
thread-limit query.

### `0010-metal-precompiled-library.patch` — load precompiled Metal kernels when they match

The shipped binary embeds its Metal sources, and compiling them took 20-30 s on
every launch with a cold macOS shader cache (first run after an install or
update). `ggml_metal_library_init` now first looks next to the executable for
`ggml-metal-<key>.bundle`, where `<key>` is an FNV-1a hash of every embedded
kind's source plus the exact runtime macro set and language version. A match
loads each kind's precompiled library from that one file (the kinds share helper symbols, so they cannot be linked into a single metallib); anything else (other sources,
other hardware, an override environment variable, a load error) falls back to
the runtime compile. `scripts/build_metallibs.py` builds the two variants
(Metal 4 tensor devices, and the rest) on the CI runner and `--check` fails the
build when the files in `src/localcode/bin` no longer match the sources.

### `0011-kolibri1-community-gguf-compat.patch` - load the catalog Kolibri-1 GGUF on upstream's loader

Upstream added the `kolibri1` architecture (#30673, refined in #30865), which
retired `0006-kolibri1.patch`. The catalog GGUF (`Hob-forge/Kolibri-1-GGUF`,
`Kolibri-1-Q4_K_M.gguf`, sha256 `c2ac1301...`) was converted with the community
patch that 0006 carried, and differs from upstream's converter in two metadata
values only (every other key and tensor name matches):

- `tokenizer.ggml.pre = "kolibri1"`; upstream writes `qwen2` and rejects the
  unknown name. `src/llama-vocab.cpp` maps `kolibri1` to the qwen2 split, which
  is what the community patch did too.
- `kolibri1.expert_gating_func = 5` (the community `SIGMOID_LOGIT_ADD`:
  select top-k on `logits + bias`, weight by the unbiased `sigmoid(logits)`).
  Upstream's `kolibri1` graph builds exactly that biased selection itself and
  passes `SIGMOID` for the weights; it has no type 5. `src/models/kolibri1.cpp`
  reads 5 as `SIGMOID`.

**Delete this patch** when the catalog points at a GGUF converted by upstream's
`conversion/kolibri1.py` (or when Kolibri leaves the catalog).

### `0012-decision-models-keep-chat.patch` - OpenJev keeps answering on the chat endpoint

Upstream's MiniCPM-OCR-Jev support (#30980, 2026-10-27) made the server refuse
every completion request (HTTP 501, "decision model without text generation")
for each decision type whose output modalities are only `decisions`, which
includes OpenJev. The stated reason is specific to MiniCPM-OCR-Jev: its
checkpoint is a pooled value head with no LM head. OpenJev is a Qwen 3.5 causal
LM that generated text fine before #30980, and LocalCode serves it on
`/v1/chat/completions` too (the catalog says so, and the model gate checks
chat and an OpenCode runtime turn on it). Found by the gate at this bump.

`server_decision_context::can_generate()` now refuses only
`COMMON_DECISION_TYPE_MINICPM_OCR_JEV`; every other decision type generates
as it did before #30980. `/v1/models` still reports upstream's output
modalities. **Delete this patch** if upstream narrows the check to head-less
checkpoints, or if OpenJev chat is dropped from the product.

### `0017-north-untagged-reasoning.patch` - North tool calls with thinking off

`common/parsers/cohere2moe.cpp` (and a `tests/test-chat.cpp` case block).
LocalCode serves North-Mini-Code with `--reasoning off --reasoning-budget 0`.
The template forces `<|START_THINKING|>` and the budget closes it at once (with
the template's `reasoning=false` it renders an empty block instead). North
reasons anyway: it opens `<|START_TEXT|>` (sometimes nothing, sometimes a new
`<|START_THINKING|>`), writes its reasoning, closes it with `<|END_THINKING|>`
and then emits `<|START_ACTION|>[...]<|END_ACTION|>`. Upstream's parser read
`<|START_TEXT|>` to the end of the turn as the answer, so the reply was text
with the raw action markers in it and no tool call ran (9 of 12 tasks of a
locate eval). The parser now accepts a second reasoning block after the first,
opened by `<|START_TEXT|>`, `<|START_THINKING|>` or nothing, but only once its
`<|END_THINKING|>` has arrived (`atomic`). A text that ends in `<|END_TEXT|>`,
or has no closing tag at all, parses exactly as before, and an answer is never
streamed as reasoning; the cost is that a North text answer reaches the client
when it is complete instead of token by token. Both the extracted-reasoning and
the `reasoning_format=none` branches. **Delete it** if upstream handles the
misplaced block itself.

### `0020-moe-stream.patch` - stream MoE experts from the SSD into a GPU cache

A port of upstream PR #25294 (open, unreviewed; its base is 3,091 commits older
than the pin), for models whose experts do not fit in memory. `--moe-stream-cache
<NG|Ns>` keeps a fixed number of expert slots per layer on the GPU; a CPU op after
the router's top-k maps expert ids to slots and an I/O pool loads misses from the
GGUF. A micro-batch that touches more experts than the cache holds runs in waves.
`--moe-stream-direct` reads past the page cache (`F_NOCACHE` and `F_RDAHEAD 0` on
macOS, `O_DIRECT` on Linux). New files `src/llama-moe-stream.{h,cpp}`; hooks in the
loader, `build_moe_ffn`, the context and `common/arg.cpp`.

Changes from the PR:
- `TENSOR_STREAMED` is `1<<7`: the PR's `1<<4` is the pin's `TENSOR_ALLOW_RESHAPE`.
- mmap stays on (the PR forces it off): DeepSeek V4.1's lazily read Engram table
  needs it, and streamed expert tensors are never mapped in. Lazy tensors and
  expert weights with `.scale`/`.input_scale` companions are not streamed (those
  scales would be indexed by slot).
- Streaming plugs into the pin's `build_experts(ids, mm_ids, cached)`: slots go in
  as `mm_ids`, biases and router weights keep the real expert ids. Streamed layers
  skip the pin's own `moe_cache`.
- The automatic slot count is at least 3 x `n_expert_used` (the PR's 2x aborts in
  the wave sizing for 6+ experts per token, e.g. DeepSeek).
- `graph_max_nodes()` sizes the waves from `n_ubatch`; hit/miss/stall stats print
  when the model is freed.
- Prefill speed-ups on top of the PR: each wave computes only the experts it
  holds (others are skipped, not masked; the adds are exact, so output is
  bit-identical), cached experts run before missing ones so reads overlap compute,
  and free slots are prefetched with the most used experts of the next 4 layers on
  a lower-priority queue.
- `ggml-metal-ops.cpp`: the sparse attention path is skipped for batches of more
  than 32 queries and fewer than 20 x 640 keys, where the dense kernel (which skips
  fully masked blocks) is faster. Decode never takes this branch. DeepSeek greedy
  text drifts after ~20 tokens against the sparse path (summation order only).

Verified 2026-12-15 (dev/evals/runs/deepseek41/moe-stream): Qwen 4 35B-A3B streamed
vs not, greedy, 4 prompts x 64 tokens: every token and top-3 logprob equal, tool call
equal, at -ub 512 and 2048 incl. a multi-wave prompt. DeepSeek V4.1 1-bit on 128 GB,
75 GiB cache + direct: prompt 111.5 tok/s, replies 11.3 (stock `--n-cpu-moe 22`: 30 /
6.6). With the prefill speed-ups, 5,940-token cold prompts read at 184-196 tok/s
under load (old build 90-118 in the same sessions), 201-232 on a quieter machine;
replies unchanged. Gate passed (auth, template, chat, vision, tool-loop, agent). **Single context only** (the cache is shared per model). Drop or rebase when
upstream merges an expert-streaming design.

### `0021-stream-cache-guards.patch` - stream cache argument and slot guards

Copied from the release tree with 0020. `--moe-stream-cache` rejects 0 and sizes past 32 bits,
one slot per layer is refused (the waves need two), and a budget below 3 x `n_expert_used` slots
per layer fails with the minimum size in GiB. A failed preload or lookahead read leaves its slot
empty for a later demand load instead of aborting. The lookahead prefetch runs only for ubatches
that touch at least 90% of a layer's experts. Hit/miss statistics count in-flight hits.

### `0022-explicit-post.patch` - Hadamard sign mode `explicit-post` (Loyal models)

Adapted from LoyalAI loyal-6gb's `runtime/llama-cpp-explicit-post.patch` (Apache-2.0), graph and
model changes only (`src/llama-context.cpp`, `src/llama-graph.cpp`, `src/llama-model.{cpp,h}`).
A new Hadamard sign mode `explicit-post` (`W_f = W*H*D`) multiplies the signs into the input after
the Hadamard instead of before it; the Hadamard graph check looks through that multiply. Drop when
upstream reads this sign mode.

### `0023-metal-tq1.patch` - TQ1_0 weights on Metal

Metal dequantize, mat-vec and mat-mat kernels for `TQ1_0` (`ggml-metal-common.cpp`,
`ggml-metal-device.{cpp,m}`, `kernels/dequantize.h`, `mul_mm*.metal`, `mul_mv*.metal`), so the
TQ1_0 explicit-post models of 0022 run on the GPU instead of falling back to the CPU.

### `0024-server-keep-first-checkpoint.patch` - the checkpoint after the instructions survives

On hybrid and sliding-window models a rewrite can require a checkpoint before
the first differing token. The earliest checkpoint often covers the instructions
and tool schemas. Preserve it at capacity when at least two checkpoints fit,
both during generation and on slot restore. Refresh an existing position before
evicting anything for capacity. A four-entry cache then retains four positions
when the latest one is refreshed. A new position displaces the second oldest.

This trades one recent position for an earlier one. A change inside the saved
prefix can still force a full reread. Revisit when upstream handles both cases.

### `0025-server-prompt-cache-disk-floor.patch` - the disk prompt cache on small Macs

`common/arg.cpp`, `common/common.h`, `tools/server/server-slot-sched.{h,cpp}`,
`tools/server/server-context.cpp`. Upstream's `--cache-disk` (#32303) replaced our own disk tier at
the 2026-12-18 bump. Three things LocalCode relied on are added on top of it:

- `--cache-disk-keep-free-mib N`: before every write the volume must keep N MiB free after the file;
  the least recently used files are removed first and a state that still does not fit is skipped
  (counted as a quota skip). Upstream only checks its own size limit, after the write.
- `--cache-ram 0` with `--cache-disk` is a disk-only cache (`ram_off`): every state the slot gives up
  is written to disk and dropped from RAM in `update()`. Upstream needs a RAM cache for the disk tier,
  and LocalCode's RAM tier is 0 on 16 GB Macs. Decision models still get no prompt cache.
- A state larger than the `--cache-ram` limit goes to disk instead of being skipped.

LocalCode passes `--cache-disk DIR --cache-disk-max-size N --cache-disk-keep-free-mib M`
(`localcode/prompt_cache.py`, which probes for both flags). Upstream's `--cache-disk-min-tokens`
(1024) is left at its default. Live on a 16 GB Mac (Gemma 4 12B, `--cache-ram 0`): a 3,150-token
chat was saved when another chat took the slot and came back with 3,146 tokens cached (5 re-read),
also after a restart; with the floor above the free space nothing was written and the log says why.
Files are not owner-only any more (upstream writes them 0644); LocalCode's cache folder is 0700.
Drop the patch when upstream accepts a free-space floor and a disk-only mode.

### `0026-warmup-token-capture.patch` - avoid saving the entire chat to learn a prefix

The optional `tokens_only` field on slot save writes a temporary LCT1 file with
a 12-byte header and four bytes per token before the first media placeholder.
A busy slot rejects the request to avoid deferred capture. The UI removes the
file and retains only the verified pre-user prefix. Ordinary saves still write
the KV cache, checkpoints and draft state for restoration. Older servers ignore
the option and the UI can still read their slot header.

### `0037-server-keep-prefix-end-checkpoint.patch` - a new chat resumes after the instructions

The first request of a chat takes checkpoints at the start of the user message
(the end of the system prompt and tools), at n - (4 + n_ubatch) and at n - 4.
When the first user message is shorter than 4 + n_ubatch tokens, the
n - (4 + n_ubatch) checkpoint falls inside the shared prefix. At the next
request thinning keeps the earliest checkpoint of a min-step window and 0024
keeps the earliest at capacity, so the prefix-end checkpoint was dropped and
every new chat restored the earlier one and re-read 4 + n_ubatch tokens
(516 at ubatch 512).

The checkpoint at the current prompt's first user message is now exempt from
thinning and is the one kept at capacity (0024's earliest-checkpoint rule
still applies when there is none). Batching and the checkpoints created are
unchanged, so replies are identical; only the eviction choice differs. The
position comes from the request's message spans, so nothing extra is stored.
Measured with Qwen 3.8 27B IQ2_S, 4 checkpoints, min step 2048: new chats
re-read 95-101 tokens instead of 509-515, follow-ups unchanged.

### `0042-moe-expert-pool.patch` - permanent + dynamic expert pool, GPU-only, on top of 0020

The permanent-plus-dynamic expert bank comes from Betelgeuse
(github.com/Betelgeuse-AI/Betelgeuse, MIT, CUDA). This is a Metal port of the idea, not of its code.

`--moe-stream-hot FILE` reads a routing profile (`localcode-expert-profile 1`: per layer, how often
each expert was routed while decoding). With `--moe-stream-cache <size>M`, the size is split into a
dynamic part of 4 x `n_expert_used` slots per layer and a permanent part: the experts with the most
routings per byte, ranked over all layers, until the size is used. The permanent experts are read
once at load and never evicted; the dynamic slots keep 0020's hotness + LRU eviction. Single-pass
ubatches only need the dynamic slots for experts outside the permanent set; multi-pass waves count
only those too, so a prompt ubatch runs in fewer waves. Layers of the MTP block are left out when
MTP is not loaded.

Metal: a custom op flagged `GGML_TENSOR_FLAG_HOST_CALLBACK` runs inside the GPU's command stream on
unified memory. The command buffer signals an MTLSharedEvent at the node, the host runs the
callback on a listener thread, and the next command buffer waits for the host's signal. Before, the
stream remap ops split the graph at every MoE layer (CPU backend round trip, about 0.5 ms per layer
per token). The nodes are copied when encoded: llama builds the next ubatch's graph in the same
tensor structs while the GPU is still running. Only for shared (unified memory) buffers; other
backends and graphs without flagged nodes are unchanged.

Qwen4 35B-A3B GSQ-RCO-IQ2_S, laptop with the experts capped at what a 16 GB Mac gives them
(5712 MiB: 4931 permanent + 1280 dynamic experts), 9 held-out coding prompts x 400 tokens, greedy:

| setup | decode tok/s | prompt tok/s | identical to all-GPU |
|---|---|---|---|
| all experts on the GPU (reference) | 55.1 | 907 | - |
| shipping 16 GB split (`--n-cpu-moe 18 --no-repack`) | 26.6 | 574 | 0/9 (CPU math) |
| 0020 stream cache, same size (145 slots per layer) | 25.9 | 831 | 9/9 |
| this pool, before host callbacks | 27.5 | 523 | 9/9 |
| this pool | 43.0 | 605 | 9/9 |
| this pool, `-ub 2048` | 42.8 | 685 | 9/9 |

Identical means every token and its top-2 log-probabilities, 3557 tokens. Agent turns with a file
read (edit_in_place, honest_completion): pool 27.8 tok/s decode vs split 7.4, 9/9 identical.
The pool reads 2x fewer experts from the SSD than the uniform cache (decode routing in the profile
is skewed: the top 64 of 256 experts per layer take 78% of routings, the top 128 94%).

On a real 16 GB Mac (12 GiB GPU working set, no image projector), same prompts, 64K window:
the shipping split (`--n-cpu-moe 14 --no-repack`) decodes 13.0 tok/s and reads prompts at 61 tok/s;
the pool (7181 MiB, the size placement picks there) 21.5 and 199, agent turns 19.8 and 241. Token
choices match the split's at the same places where both differ from the laptop (GPU arithmetic
differs between chips); all-GPU does not fit there, so exact identity was checked on the laptop.
`-ub 2048` read prompts 17% faster but pushed swap up with 8K-token prompts, so it stays 512.

### `0043-metal-few-row-tensor-matmul.patch` - speculative verification on the tensor units

Speculative decoding checks a batch of drafted tokens in one pass: 5 rows for
the 4-token MTP drafts, 8 for DFlash blocks and up to 65 when copy drafting
(ngram-mod, 48 to 64 tokens) fires on a file rewrite. Stock Metal runs 2-8
rows on the few-row MMA kernels, doubles their work at 9-16 rows and sends 17
and more to the prompt kernel, so Qwen 3.8 27B Q4_K_XL took 37 ms for one
token, 93-101 ms for 9-16 and 234-274 ms for 17-65.

On GPUs with Metal tensor units (`has_tensor`) a register-fed kernel
(`kernel_mul_mv_tu_*` in `mul_mm_tensor.metal`) now takes 9 to 80 src1 rows
for Q4_K, Q5_K, Q6_K and Q8_0, and 2 to 80 for IQ4_XS. Each lane dequantizes
8 weights of 4 of the threadgroup's 32 src0 rows straight into the right
input of a 16x32x32 `matmul2d`; activations are rounded to half; 4
simdgroups split K and reduce through threadgroup memory. Grid y covers the
rows in slices of 16, 32 or 64. No weight repacking and no extra memory.
The thresholds are where it measured faster: K-quants at 2-8 rows were
1.0-1.3x slower, and from 128 rows the prompt kernel wins (it is 1.4x at 512).

Checked against an f64 CPU reference on dequantized weights with signed,
peaked and outlier activations for every type, real shapes and 2-200 rows:
NMSE at most 1.4e-7 (342 cases); against the CPU backend, which also
quantizes the activations, at most 5e-5 (162 cases). Isolated matmul time (real Qwen 3.8 shapes,
stock / new): IQ4_XS 17408x5120 at 9 rows 258 / 136 us, at 32 rows 439 / 190;
Q5_K at 17 rows 474 / 207; Q6_K at 32 rows 188 / 100. Whole forward pass of a
verify-sized batch, llama-bench, alternating stock and patched:

| model | 9 rows | 17 rows | 32 rows | 64 rows |
| --- | --- | --- | --- | --- |
| Qwen 3.8 27B Q4_K_XL | 93-115 -> 69-85 ms | 234-300 -> 90-116 | 242-286 -> 108-134 | 273-281 -> 187-200 |
| Qwen 3.6 35B-A3B Q4_K_XL | 23.0 -> 21.9 | 54.2 -> 39.9 | 54.6 -> 40.4 | 64.2 -> 52.8 |
| Qwen4 35B-A3B Q4_K_XL | 25.3 -> 25.4 | 76.7 -> 43.8 | 81.1 -> 47.8 | 92.1 -> 64.5 |

Single-token decode and prompt batches above 80 rows run the stock kernels.
Drop this patch when upstream routes small batches to the tensor units.

### `0046-moe-pool-scales-and-loops.patch` - the expert pool for Gemma 4 and looped MoEs, on top of 0042

0020 kept any expert weight with a per-expert scale off the stream, so Gemma 4 26B (and Inkling 2)
could not use the pool. Per-expert F32 scale vectors now stream with their experts into a slot-indexed
copy (4 bytes per slot, read in the same worker pass), single scales load as before, and the stream
cache's buffer type is checked together with the weight's scale (NVFP4 and FP8 experts need one).
Looped models (Inkling 2 runs layers 6-17 three times) look up the stream layer that owns the exps
tensors when the graph layer index has no stream layer of its own. Placement finds the
`moe-stream-scales` text in the binary before it pools a family that needs this.

Routing profiles (decode only, synthetic coding prompts: 18 calibration and 18 held-out agent turns
and fresh prompts), share of held-out routings that land in each layer's top experts by calibration rank:

| model | experts (used) | top 1/8 | top 1/4 | top 1/2 | flat router |
|---|---|---|---|---|---|
| Qwen 3.6 35B-A3B UD-IQ2_M | 256 (8) | 50% | 68% | 88% | 12/25/50% |
| Gemma 4 26B-A4B UD-IQ3_S | 128 (8) | 64% | 84% | 97% | 12/25/50% |

Laptop, experts capped at what a 16 GB Mac gives them, 9 held-out prompts x 400 tokens, greedy,
"identical" = every token and its top-2 log-probabilities equal to the all-GPU run:

| setup | decode tok/s | prompt tok/s | identical |
|---|---|---|---|
| Qwen 3.6 IQ2_M all on the GPU | 79.8 | 1183 | - |
| Qwen 3.6 split `--n-cpu-moe 10` (shipping 16 GB), A / A | 42.5 / 38.6 | 794 / 783 | 0/9 |
| Qwen 3.6 pool 7037 MiB, B / B | 55.2 / 54.8 | 843 / 813 | 9/9 |
| Gemma 26B IQ3_S all on the GPU | 49.3 | 1267 | - |
| Gemma 26B split `--n-cpu-moe 7`, A / A | 17.5 / 16.6 | 844 / 752 | 0/9 |
| Gemma 26B pool 6882 MiB, B / B | 39.4 / 39.8 | 767 / 887 | 9/9 |

Real 16 GB Mac, 64K window, image projector loaded, A B B A (+B):
Qwen 3.6 IQ2_M split decodes 13.6 / 17.6 tok/s and reads prompts at 66 / 61; the pool (7037 MiB)
19.2 / 21.8 / 23.4 and 178-197; agent turns 10.6-12.7 vs 17.2-19.8.
Gemma 26B IQ2_M on 16 GB stays on the release tree's plan (all on the GPU with the MTP drafter, image
projector on the CPU): 39.6 tok/s decode, 19-20 s per image. The pool with the projector back on the
GPU reads images in 3.7-4.2 s but decodes 25 tok/s (the all-GPU run without drafter or projector does
31; adding the drafter to the pool gives 25.4, a 4-token verify touches too many experts). Coding turns
far outnumber images, so the drafter plan stays. Polling the host-callback event from a host thread
instead of a listener notification was tried: +6% on the 16 GB Mac, -28% on the laptop, not kept.

### `0047-mistral5.patch` - NemoChonk Nano (Mistral 5) loads and runs

`src/models/mistral5.cpp` (new), `src/models/models.h`, `src/llama-arch.*`,
`src/llama-model.*`, `src/llama-hparams.*`, `src/llama-graph.*`,
`src/llama-vocab.cpp`. Mistral's NemoChonk Nano preview (Mistral 5, 95B, about
7B active) has no llama.cpp support anywhere yet (upstream draft PR 35025 is
empty). The only GGUF llama.cpp could read is a community quant in the layout of
antirez/ds4 PR 1421 (`general.architecture = mistral5`), so this patch reads that
layout as published, no reconversion:

- 44 blocks from `mistral5.hybrid_layer_pattern`: 32 Gated DeltaProduct mixers
  (recurrent), 8 NoPE MQA attention layers (1 KV head of 256) with a DSA top-k
  indexer (4 heads of 128, top 2048, using `ggml_lightning_indexer` and
  `build_top_k_mask` as in kimi-k31), 28 latent shortcut MoE FFNs (512 MXFP4
  experts in a 768-wide latent, 10 used, sigmoid routing with a score-space
  bias, scale 3.16, plus a shared expert) and 4 dense FFN blocks. Activations
  are a tanh-clamped squared ReLU (`LLM_FFN_RELU_SQR_TANH`).
- A 3-stream wide residual: every sublayer reads a sigmoid-weighted sum of the
  streams and writes back with a per-stream retain gate.
- GDP with 3 Householder steps per token runs on the existing
  `ggml_gated_delta_net` as 3 sub-steps per token (decay on the first, query read
  on the last); value heads (64) are zero-padded to the key size (128) so the op
  keeps its square state. Hybrid memory with an indexer key cache
  (`llama_memory_hybrid_idx`), no partial rollback.
- Tokenizer: the ds4 GGUF stores the Tekken vocab in rank order with no merges
  and `tokenizer.ggml.tekken_special_count`. BPE merge ranks are then read from
  token ids (tiktoken semantics, ids under the special count excluded) and the
  pre-tokenizer is `TEKKEN_NUM3`.
- The MTP head (`mtp.*`, 30 tensors) is renamed to a trailing block at load
  (`blk.44.*`, `nextn.*` for enorm/hnorm/eh_proj/shared_head_norm) and runs as
  `graph_mtp` (ds4's `mistral5_ref_mtp_predict`): `eh_proj([enorm(e); hnorm(h)])`
  with h the normed trunk output, NoPE MQA with its own indexer, the shortcut
  latent MoE, `shared_head_norm`, the shared output. The MTP draft context keeps
  only that block's KV and indexer cache; rejected drafts roll the recurrent
  state back through the server's checkpoints. It drafts best one token per
  step: 56.6 -> 66.1 tok/s on fresh code (93% accepted) and 52.1 -> 62.0 on a
  file rewrite (99.9%), greedy output byte-identical. No chat template in
  the GGUF; LocalCode passes `ui/templates/mistral5.jinja`, which the Ministral 3
  parser handles ([THINK], [TOOL_CALLS]name[ARGS]json).

Checked against an independent numpy forward of the same architecture on
synthetic 7-block GGUFs (all four block kinds, DSA top-k forced at 4): F32 logits
match to cos 1.000000 (max abs 7e-4) batched, token by token and split; MXFP4
experts with all experts routed match to cos 0.99989 (CPU) and 1.000000 (Metal). The
per-sequence kv-rows mask is turned off for mistral5 (`src/llama-context.cpp`): the
indexer scores the whole cache against the dense mask. Live on the community
MXFP4-Q8_0 GGUF: every layer and expert on Metal (only the 816 MiB embedding
table is CPU-mapped, as on every model), 56 tok/s decode and 635 tok/s pp512,
tool calls and an 11K-token needle answered correctly, and Qwen 3.8
and Gemma 4 12B give byte-identical greedy output to the unpatched server. The tokenizer matches a
pure-Python rank BPE on the real 262144-entry vocab on 8/8 test texts. **Delete
it** once the catalog points at a `nemochonk` GGUF (upstream supports the
architecture under that name since PR 35028, in the pin since the 2026-12-18 bump).

### `0049-server-fit-params-subcommand.patch` - `llama-server fit-params` measures a model's memory

Links upstream's `llama-fit-params` tool into the one shipped binary: `llama-server fit-params -m <model>
-c <ctx> -fitp on` prints the memory each device needs (model, context and compute, MiB) without loading
the weights. LocalCode probes at 4K and 128K, fits `mem(ctx) = a + b * ctx` and caches it per model file
(`src/localcode/mem_profile.py`), the method of ggml-org's Llama macOS app. Two files: `tools/server/main.cpp`
dispatches `argv[1] == "fit-params"`, `tools/server/CMakeLists.txt` links `llama-fit-params-impl`. Adds
about 16 KB. Drop it if upstream ships a `llama` multi-tool that LocalCode bundles instead.

The same change adds `vendor/wuffs/*.c` to the tree: the 2026-12-18 bump left them out (the repo's
`.gitignore` ignores `*.c`), so `vendor-wuffs` had no sources and the TurboQuant CI build failed.

### `0050-muse-glimmer-1.5-vision.patch` - the Muse Glimmer 1.5 image encoder

Upstream PR 35153 (`b4db4ebf8`), unchanged. Adds the `muse-glimmer-1.5` projector type (image position
encoding and two-frame video patches) and its converter. The text model needs nothing new. Drop it when
the pin moves past that commit.

### `0051-server-checkpoint-before-effort.patch` - a new thinking level keeps the cached prompt

`tools/server/server-context.cpp`. Muse Glimmer 1.5's template writes the reasoning level about 250
tokens before the end of the instructions, after the tools. The checkpoint kept at capacity (0037) is at
the first user message, after that line, so once older checkpoints were evicted a new level re-read the
whole prompt. When the template reads `reasoning_effort` (from its capabilities, not a model name) and at
least 4 checkpoints are allowed, one more is taken a micro-batch before the first user message and is
never thinned or evicted. Glimmer 1.5 on the CPU, 997-token prompt, 5 checkpoints, level changed in the
5th message: 997 tokens read before, 324 after.

### `0052-server-thinking-options.patch` - thinking options as the template has them

`common/jinja/caps.{h,cpp}`, `common/chat.cpp`, `common/parsers/ministral3.cpp`. `/props`
`chat_template_caps` gains `supports_thinking_off`: the prompt changes with `enable_thinking`, or effort
"none" is a level of its own. Before, the app guessed, and offered "off" for NemoChonk, which has none.
Two fixes to the effort levels: the level a template falls back to is listed when it honors others
(Kolibri's "high" was missing), and levels sharing a render take the name the template uses most
(DeepSeek V4.1's "high" was listed as "xhigh"). The Ministral 3 parser, which also serves NemoChonk, now
names its user and tool messages, so checkpoints are taken at them and 0051 works: without them a new
thinking level re-read the whole chat.

### `0053-ptq1s.patch` - PTQ1_S, the Pack of Pups expert format

`GGML_TYPE_PTQ1_S = 146`: a PTQ1_0 block (128 ternary weights, one fp16 scale) plus a 2-bit step per 4
weights, 36 bytes. Type, reference decode, generic CPU product and the test quantizer come from the patch
published with `DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF` (MIT). Ours: the NEON product and the Metal kernels
(mat-vec, mat-mat and their expert forms, with and without the tensor API). The file's `explicit-post`
rotation is 0022; its PTQ1_0 n-gram table is looked up on the CPU.

`scripts/check_ptq1s_metal.cpp` compares CPU and Metal with the decoded weights: random, peaked and masked
data, 1 to 128 rows, with and without `GGML_METAL_TENSOR_DISABLE=1`. Drop this if upstream adds the type.

## Retired at the 2026-12-18 bump

**Do not resurrect these.** `0018` (upstream #33778), `0027` (upstream #33695,
`dflash.target_feature_tap`), `0048` (upstream #35028 + #35052) and the old `0025` disk tier
(upstream #32303, see the new 0025). Their notes as they stood:

> ### `0018-qwen4exp-mtp-hnorm.patch` - Qwen4 MTP drafts accepted more often
>
> `src/models/qwen4exp.cpp`. A backport of upstream `0a069810e6` (#33778), which
> landed two days after the pinned commit. The MTP head's hidden-input norm was
> applied per hyper-connection stream; the reference (vLLM, SGLang) applies one
> RMSNorm over the whole `hc*n_embd` residual and splits afterwards. The target's
> output is unchanged (MTP drafts are always verified); only draft acceptance
> changes. **Delete it** at the next upstream bump: it is in upstream master.
>
> ### `0027-qwen4-dflash2-mixed-attention.patch` - Qwen 4 DFlash drafters that read the mixed stream
>
> `common/speculative.cpp`, `include/llama.h`, `src/llama-context.*`,
> `src/llama-cparams.h`, `src/llama-graph.h`, `src/models/qwen4exp.cpp`. Qwen 4
> keeps several hyper-connection streams per layer. The stock DFlash feature
> capture hands the drafter the mean of those streams; a DFlash/DFlash2 drafter
> trained on the attention input after the hyper-connection mix needs that tensor
> instead. This patch adds `llama_set_embeddings_hc_mixed()` (a context flag that
> forces a graph re-reserve and is part of the graph-reuse key) and, in
> `qwen4exp.cpp`, captures a contiguous copy of the mixed attention input for the
> requested layers when the flag is on. The DFlash setup turns the flag on only
> when the drafter GGUF says `dflash.target_feature = "hc_mixed"`; every other
> drafter and model is unchanged (the flag defaults to off and no other
> architecture reads it). No catalog drafter uses it yet: a Qwen 4 DFlash2 drafter
> on this path won a small single-turn code set over the MTP sidecar but lost an
> end-to-end LocalCode agent run (same 8/8 pass rate, 231 s vs 177 s), so Qwen 4
> keeps MTP. Fork-local; **delete it** if no catalog drafter has adopted it by the
> next bump, or when upstream grows an equivalent feature selector.
>
> ### `0048-nemochonk.patch` - NemoChonk in the upstream `nemochonk` layout
>
> `src/models/nemochonk.cpp` (new), `src/models/models.h`, `src/llama-arch.*`,
> `src/llama-model.*`, `src/llama-hparams.*`, `src/llama-graph.*`,
> `src/llama-context.cpp`, `tools/mtmd/mtmd-{image,impl,model}*`. Upstream merged
> NemoChonk Nano and Flash as `nemochonk` (PR 35028, `80ca635e1`, 2026-12-17),
> 475 commits after our pin; most public NemoChonk GGUFs use that layout (40
> blocks, one per mixer, KV heads 0 on the GDP blocks, standard Tekken BPE with
> merges, chat template in the file). This patch is the C++ half of that PR as
> merged, plus the loader half of open PR 35052 (`nextn_flags`), so a GGUF with the
> MTP head in the same file drafts with `--spec-type draft-mtp` and no `-md`. A
> separate MTP GGUF (`mtp-*.gguf`, PR 35028's default export) loads with `-md`.
> What upstream has that 0047 had as well: DSA top-k indexer through
> `llama_memory_hybrid_idx` (upstream verified retrieval to 128K), MTP, the wide
> residual, latent MoE. What upstream adds: the vision projector (mtmd resize; our
> catalog does not pass an mmproj yet) and the Flash configuration.
>
> Resolutions against the pin and 0047: `llama_arch_supports_save` has no `CLEF2`
> here; the kv-rows opt-out (`auto_fkvr`) is a separate `if` after the fkvr block
> (our pin has no k-pool term); `create_memory` keeps 0047's `needs_mem_idx` line
> and ORs `LLM_ARCH_NEMOCHONK` in at its three uses; `build_attn` takes the
> optional indexer mask. None of the shared changes alter other models:
> `relu_clamp` defaults to 0 (plain ReLU) and `router_bias_on_logits` to false. Each
> of 0047 and 0048 reverses alone (`tests/test_nemochonk.py`).
> Not taken: PR 35025 (recurrent replay in the GDP layers, open). It touches
> `llm_build_delta_net_base` and `llama-memory-recurrent.cpp`, shared with Qwen 3.5
> to 3.8, for +5% at one draft token; take it with the bump if it merges.
>
> Live (static Metal build, APEX I-Mini quant, 39.5 GB, LocalCode's launch flags,
> no MTP file on disk): 41/41 layers on Metal, only the 432 MiB embedding table
> CPU-mapped; 52-55 tok/s on fresh code and 51-53 on a file rewrite (greedy, 3
> runs each), 604-640 tok/s prefill at 1-8K, needles correct at 11K and 33K
> tokens, a tool call parsed from the GGUF's template. The `mistral5` file on the
> same build: byte-identical greedy output to a build without 0048. Qwen 3.8 27B
> and Gemma 4 12B (no drafting): byte-identical greedy output to the same tree
> built without 0048. (Gemma 4 12B also differs from the older committed binary on
> one prompt, with or without 0048: a build difference, not this patch.) MTP on a
> `nemochonk` file is not measured here: no separate or single-file MTP quant fit
> on the test disk. LocalCode drafts 1 token for `nemochonk` (upstream measured 1
> faster than 3 without PR 35025).
> **Delete it** at the bump that reaches `80ca635e1`; move the catalog to a
> `nemochonk` GGUF first, then 0047 can go too.
>
> ### `0025-server-prompt-cache-disk-tier.patch` - chat states go to disk instead of being dropped
>
> The host prompt cache (`--cache-ram`, `server-slot-sched.cpp`) lives in RAM, evicts the oldest
> state first and silently skips any state larger than its limit. Measured on a 16 GB Mac with Qwen
> 3.8 27B IQ2_XXS (q8_0 KV, 16 attention layers): ~34 KB per token plus ~150 MiB per checkpoint, so a
> 20K-token chat is ~1.4 GB, more than any RAM limit that does not make that Mac swap; every switch
> to another chat or window, every model switch and every restart re-read it (~6 min at 57 t/s).
>
> New flags `--cache-disk PATH`, `--cache-disk-mib N`, `--cache-disk-keep-free-mib N`
> (`common/arg.cpp`, `common/common.h`). With them:
>
> - `server_prompt_cache` gets a `server_prompt_disk_cache` (`server-slot-sched.{h,cpp}`): an index of
>   state files (tokens read from each file head at start, oldest first by mtime), LRU eviction under
>   the MiB limit, and a free-space check (`std::filesystem::space`) before every write so the volume
>   never goes below the floor. `--cache-ram 0` with a disk tier means disk only (`ram_off`).
> - A state too big for RAM, a state evicted from RAM (`on_evict`), and the idle slots when the server
>   stops (`server_context::start_loop`) or sleeps are written as slot save files (llama state + the
>   upstream checkpoint and draft appendices) to `<name>.state.tmp`, owner-only, sealed with a 12-byte
>   `LCPC` + size footer, then renamed. A file without the footer (a cut write) is never read: the
>   llama state reader `GGML_ASSERT`s on a truncated payload. An entry whose tokens are a prefix of a
>   new one is deleted (the chat grew).
> - `update_prompt_cache` restores the disk entry with the longest common prefix when it beats the slot
>   and every RAM state, is at least 25% reused, and (once both are measured) reading it is faster than
>   processing the extra tokens (read bytes/s from restores, prompt tokens/s from finished tasks).
>   `has_better` consults the disk tier too, so a slot that already holds a prefix (the warm-up state)
>   still gets the longer chat back. A file that does not load is deleted.
>
> Measured on CPU (this patch's tests do not need a GPU): 30B dense, q8_0 KV, 3,000 tokens: save 144.7 MiB
> in 312 ms, restore in 26 ms (page cache), against 128 s to re-read; stop with a slot to persist took
> 0.5 s. At the default batch sizes a continuation after a disk restore is identical (tokens and top
> logprob ids) to one after a RAM-cache restore and to one continued in the slot; all three differ
> from a cold run of the full prompt, which takes other batch shapes. `tools/server/tests/unit/test_prompt_cache_disk.py` (8 tests, hybrid qwen35 and plain llama
> test models, `n_ubatch 1`): restored continuations are token- and logprob-identical to cold runs,
> after another chat and after a restart; LRU eviction; floor; cut and garbage files deleted; RAM
> evictions spill to disk. Drop or rebase if upstream adds a persistent tier to the prompt cache.

## Retired at the 2026-10-27 bump

**Do not resurrect these.**

- **`0003-hunyuan-ocr-mtmd.patch`**: a dead file. `tools/mtmd/models/hunyuanocr.cpp`
  was referenced by nothing; upstream builds HunyuanOCR through `hunyuanvl.cpp`
  (`PROJECTOR_TYPE_HUNYUANVL`).
- **`0006-kolibri1.patch`**: upstream ships `kolibri1` (#30673, #30865). The
  community GGUF needs two metadata aliases, carried as `0011` above.
- **`0009-flint-pr30928.patch`**: upstream merged Flint (#30928, `a37cc4610`)
  together with `build_amax_src1_f16` (#30861), the Jinja hex escapes (#30929)
  and the namespace attribute fix (#30941). Upstream now also applies the amax
  rescale to Mistral 4, Mellum and Laguna, replacing the `GGML_PREC_F32` hint.
