"""Central per-model × per-Mac configuration — the single source of truth.

The per-model and per-RAM-tier numbers that govern context windows, KV-cache
sizing, generation caps, compaction tiering, thermal
back-off, and the per-chip bandwidth table USED to be scattered across
runtime.py, compaction.py, thermal.py, performance.py,
and models_catalog.py. They were tuned carefully (OOM / KV / context / tok-s),
so this module collects them in ONE place to edit and test.

DESIGN CONTRACT
  * Pure data + small pure helpers ONLY. This module imports NOTHING from
    runtime / loop / app — it is a leaf so any module can import it without a
    cycle (verified by tests/test_architecture.py rule 1).
  * The scattered helpers (runtime._ram_ctx_ceiling, compaction tiers, …) now
    DELEGATE here; their function names / signatures / return values are
    unchanged, so call sites and the existing tests are untouched. This module
    only relocates the numbers and the small math that derives from them.
  * Behaviour-preserving: every value here is byte-identical to what it
    replaced. Changing a number here is a deliberate retune, not a refactor.
"""
from __future__ import annotations


# ─────────────────────────────────────────────────────────────────────
# RAM-tier context ceilings (runtime.py)
# ─────────────────────────────────────────────────────────────────────
#
# The per-RAM context-window ceiling for the TurboQuant (compressed-KV)
# path. The CAP here is the RAM/KV budget; the model's trained length is a
# separate cap applied via `_model_max_ctx`. Monotonic + gap-free across all
# real Mac sizes. Tiers are (min_ram_gb, ctx) checked high→low; the first
# tier whose min_ram_gb is satisfied wins, else DEFAULT.
#
# Only 16 GB→64K and 64 GB→128K are hardware-measured; 24/32/36 hold at 64K
# pending real-hardware OOM measurement. 96 GB+ stays at 128K: at 256K the
# Qwen checkpoint path is disabled due a measured Metal SIGKILL, forcing a
# full prompt prefill every round. 128K keeps four checkpoints and is faster
# for long agentic tasks; launcher overrides stay within these ceilings.
# Dedicated tier for every Apple Silicon RAM variant (MBA/MBP/Studio/Mini).
# The VALIDATED anchors are 16→64K, 48→96K, 64→128K; every other tier is
# INTERPOLATED strictly between its validated neighbours (or below the 16 GB
# floor), so no tier ever exceeds a value that's already been validated on real
# hardware — a 32 GB machine at 80K uses less KV than the 48 GB-validated 96K
# and more than the 16 GB-validated 64K. Sizes are multiples of 8192 (clean
# batch alignment). Overrides cannot exceed the machine ceiling
# (its checkpoint path SIGKILLs on Metal — see runtime.py).
RAM_CTX_CEILING_TIERS: tuple[tuple[int, int], ...] = (
    (192, 131072),  # 192-512 GB (Studio/Pro) — 128K ceiling
    (128, 131072),  # 128 GB — 128K
    (96,  131072),  # 96 GB  — 128K
    (64,  131072),  # 64 GB  — 128K (validated)
    (48,  98304),   # 48 GB  — 96K  (validated)
    (36,  90112),   # 36 GB  — 88K  (interp 64K@16 → 96K@48)
    (32,  81920),   # 32 GB  — 80K  (was lumped at 64K — the gap, now dedicated)
    (24,  73728),   # 24 GB  — 72K  (interp)
    (18,  65536),   # 18 GB  — 64K
    (16,  65536),   # 16 GB  — 64K  (validated floor)
)
# <16 GB is below LocalCode's supported floor; keep the validated 64K rather
# than a lower value, since _target_num_ctx floors there anyway (a smaller
# ceiling would just contradict it). 16 GB is the smallest supported Mac.
RAM_CTX_CEILING_DEFAULT = 65536


def ram_ctx_ceiling(ram_gb: int) -> int:
    """Per-RAM context ceiling for the TurboQuant (compressed-KV) path."""
    for min_ram, ctx in RAM_CTX_CEILING_TIERS:
        if ram_gb >= min_ram:
            return ctx
    return RAM_CTX_CEILING_DEFAULT


# Conservative per-RAM context ceiling for the cohere2moe (North-Mini-Code)
# model, which runs on the STOCK PR-#24260 server with UNCOMPRESSED f16 KV
# (~4x heavier per token, no -fit guard). Much tighter than the turbo ladder
# so a long unconditional-reasoning turn can't grow the KV cache until OOM.
# Monotonic; same (min_ram_gb, ctx) high→low form.
# Dedicated per-variant tier for the cohere2moe model too. Validated anchors:
# 16→16K, 32→32K, 48→48K, 128→64K; intermediates interpolated between them.
# Uncompressed f16 KV (~4x heavier than turbo), so every value is much tighter
# than the turbo ladder above.
COHERE_CTX_CEILING_TIERS: tuple[tuple[int, int], ...] = (
    (192, 65536),   # 64K
    (128, 65536),   # 64K (validated)
    (96,  65536),   # 64K
    (64,  57344),   # 56K (interp 48K@48 → 64K@96)
    (48,  49152),   # 48K (validated)
    (36,  40960),   # 40K (interp 32K@32 → 48K@48)
    (32,  32768),   # 32K (validated)
    (24,  24576),   # 24K (interp 16K@16 → 32K@32)
    (16,  16384),   # 16K (validated)
)
COHERE_CTX_CEILING_DEFAULT = 16384  # <16 GB: 16K (32 GB+ is the recommended floor)


def cohere_ctx_ceiling(ram_gb: int) -> int:
    """Conservative per-RAM context ceiling for the cohere2moe model."""
    for min_ram, ctx in COHERE_CTX_CEILING_TIERS:
        if ram_gb >= min_ram:
            return ctx
    return COHERE_CTX_CEILING_DEFAULT


# Per-turn generation cap for the unconditionally-reasoning cohere model:
# min(COHERE_GEN_CAP_CEILING, max(COHERE_GEN_CAP_FLOOR, ctx // 2)). Only
# TIGHTENS an otherwise-unlimited/oversized budget.
COHERE_GEN_CAP_CEILING = 8192
COHERE_GEN_CAP_FLOOR = 2048


def cohere_generation_cap(target_num_ctx: int) -> int:
    """Bounded per-turn generation budget for the cohere model."""
    return min(COHERE_GEN_CAP_CEILING, max(COHERE_GEN_CAP_FLOOR, target_num_ctx // 2))


# Sentinel returned by ctx helpers that mean "don't clamp" (unreadable GGUF,
# unknown/compressed KV dtype). Large enough that min() never picks it.
CTX_NO_CLAMP_SENTINEL = 1_000_000

# Lift the balanced/default path to the RAM ceiling on every supported Mac. On
# 16-24 GB the ceiling (64K / 72K) was checked against measured footprints: the
# models that fit there use 9.2-14.5 GB at 64K, inside their GPU budget.
BALANCED_RAM_LIFT_MIN_GB = 16
# On Macs up to this size keep at most SMALL_MAC_MAX_CHECKPOINTS context
# checkpoints: on sliding-window and hybrid models each one is a copy of that
# state, and 16 of them cost Gemma 4 12B 0.7 GB more than 4 at 16 GB.
SMALL_MAC_MAX_RAM_GB = 36
SMALL_MAC_MAX_CHECKPOINTS = 4
# Idle unload (ui/server_cmd.idle_unload_seconds): on Macs up to this size the model's memory is
# freed after IDLE_UNLOAD_SECONDS with no request, and loaded again on the next one. A model there
# takes 60-75% of the memory (it is sized to the GPU's working set), so a browser or an IDE opened
# while LocalCode waits otherwise pushes the Mac into swap. 15 minutes keeps it loaded through a
# normal pause (reading a diff, a meeting reply); the reload costs the load time once (the weights
# usually come back from the page cache). Larger Macs keep the model loaded.
IDLE_UNLOAD_MAX_RAM_GB = SMALL_MAC_MAX_RAM_GB
IDLE_UNLOAD_SECONDS = 900


# ─────────────────────────────────────────────────────────────────────
# KV-cache dtype byte sizes (runtime.py)
# ─────────────────────────────────────────────────────────────────────
#
# Bytes per KV element by quant type. A MISSING key is deliberate: an unknown
# type means "don't clamp — defer to the validated ceilings",
# never "guess and risk a wrong cap".
KV_DTYPE_BYTES: dict[str, float] = {
    "f32": 4.0, "f16": 2.0, "bf16": 2.0,
    "q8_0": 1.0625, "q8_1": 1.125,
    "q5_1": 24 / 32, "q5_0": 22 / 32,
    "q4_1": 0.625, "q4_0": 0.5625,
    # Actual block storage from ggml-common.h, including scale/norm fields.
    "turbo2": 34 / 128, "turbo3": 50 / 128, "turbo4": 68 / 128,
}

# RAM-aware KV-fit ceiling reserve + rounding (runtime._kv_aware_ctx_ceiling).
# Reserve the larger of KV_FIT_RESERVE_GB or KV_FIT_RESERVE_FRACTION of RAM for
# OS + app + activations. Round ctx down to a KV_FIT_CTX_MULTIPLE multiple,
# never below KV_FIT_MIN_CTX.
KV_FIT_RESERVE_GB = 3
KV_FIT_RESERVE_FRACTION = 0.15
KV_FIT_CTX_MULTIPLE = 2048
KV_FIT_MIN_CTX = 2048
# Below this the system prompt, tools and one task do not fit: refuse the load
# and point at a smaller quant instead of starting an unusable session.
MIN_USABLE_CTX = 16384


# ─────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────
# Compaction tiers (compaction.py)
# ─────────────────────────────────────────────────────────────────────
#
# Below this much system RAM we do NOT spend an LLM generation on the summary
# (small machine = mid-task stall + weak model + tight window); use the
# instant deterministic summary instead. >=32 GB spends the generation.
LLM_SUMMARY_MIN_RAM_GB = 32

# Keep-recent-tokens FLOOR + CAP, and the window→keep scaling divisor.
# keep = clamp(context_window // KEEP_RECENT_WINDOW_DIVISOR,
#              KEEP_RECENT_TOKENS_DEFAULT, KEEP_RECENT_TOKENS_MAX).
KEEP_RECENT_TOKENS_DEFAULT = 6144
KEEP_RECENT_TOKENS_MAX = 49152
KEEP_RECENT_WINDOW_DIVISOR = 5


def keep_recent_for_window(context_window: int) -> int:
    """How many recent tokens to keep verbatim, scaled to the window."""
    if not context_window or context_window <= 0:
        return KEEP_RECENT_TOKENS_DEFAULT
    scaled = context_window // KEEP_RECENT_WINDOW_DIVISOR
    return max(KEEP_RECENT_TOKENS_DEFAULT, min(KEEP_RECENT_TOKENS_MAX, scaled))


# ── Progress-ledger budget (per-window, i.e. per-Mac-RAM) ───────────────
# The always-injected "what I've already done" ledger (Codex-style tool-state
# awareness) must be COMPACT on a 16 GB Mac (64K window — the window is
# precious, the ledger is the model's primary surviving memory) and can be
# RICHER on a 128 GB Mac (128K default window; it is still a safety net).
# A single ladder keyed on the launched window covers every RAM tier
# (8/16/24/32/36/48/64/96/128/192 GB → 64K…128K by default).
def progress_ledger_budget_chars(context_window_tokens: int) -> int:
    """Max chars for the per-round progress ledger, scaled to the window."""
    w = context_window_tokens or 0
    if w >= 262144:   # explicit experimental 256K override
        return 3500
    if w >= 131072:   # 64 GB+ → 128K
        return 2200
    if w >= 98304:    # 48 GB → 96K
        return 1600
    return 1200       # 16–47 GB → 64K: tight but essential


# Compaction thresholds.
CHARS_PER_TOKEN = 4
RESERVE_TOKENS_DEFAULT = 4096
COMPACT_THRESHOLD_FRACTION = 0.70


# ─────────────────────────────────────────────────────────────────────
# Per-chip memory bandwidth and GPU size (localcode.chip)
# ─────────────────────────────────────────────────────────────────────
#
# Peak unified-memory bandwidth (GB/s) keyed on (generation, tier), the
# full-chip figure. Decode speed on Apple Silicon is bandwidth-bound, so this
# is the primary speed lever. Every figure is Apple's published spec, checked
# 2026-12-15 against:
#   M1/M2/M3/M4 tiers: Apple newsroom launch posts and support.apple.com tech
#     specs (e.g. support.apple.com/117736 for the M3 Pro/Max MacBook Pro);
#   M5/M5 Pro/M5 Max: apple.com/macbook-pro/specs and the Mar 2026 newsroom;
#   M5 Ultra and M6: apple.com/mac-studio/specs and the Aug 2026 newsroom
#     ("1.2TB/s"; 2 x 614.4 = 1228), MacRumors 2026-10-27 for the M6 split;
#   cross-check: llama.cpp discussion #4167 (per-chip bandwidth + llama-bench).
# The M3 Pro is a known regression vs M2 Pro (150 vs 200 GB/s): explicit
# values avoid a base x multiplier table silently overstating it.
BANDWIDTH_FALLBACK_GBPS = 150.0  # non-Apple / unparseable brand strings
APPLE_GENERATIONS: tuple[str, ...] = ("m1", "m2", "m3", "m4", "m5", "m6")
APPLE_SILICON_BANDWIDTH_GBPS: dict[tuple[str, str], float] = {
    ("m1", "base"):    68.0,   # 68.25 GB/s, LPDDR4X
    ("m1", "pro"):    200.0,
    ("m1", "max"):    400.0,   # 24- and 32-core GPU alike
    ("m1", "ultra"):  800.0,
    ("m2", "base"):   100.0,
    ("m2", "pro"):    200.0,
    ("m2", "max"):    400.0,   # 30- and 38-core GPU alike
    ("m2", "ultra"):  800.0,
    ("m3", "base"):   100.0,
    ("m3", "pro"):    150.0,   # down from M2 Pro's 200
    ("m3", "max"):    400.0,   # 40-core GPU; the 30-core bin is 300 (below)
    ("m3", "ultra"):  819.0,
    ("m4", "base"):   120.0,
    ("m4", "pro"):    273.0,
    ("m4", "max"):    546.0,   # 40-core GPU; the 32-core bin is 410 (below)
    # No M4 Ultra was made: chip.py uses 2 x M4 Max if one is ever reported.
    ("m5", "base"):   153.0,
    ("m5", "pro"):    307.0,   # 16- and 20-core GPU alike
    ("m5", "max"):    614.0,   # 40-core GPU; the 32-core bin is 460 (below)
    ("m5", "ultra"): 1228.0,   # Apple: "1.2TB/s", 64- and 80-core GPU alike
    ("m6", "base"):   170.0,   # 24/32 GB models; 16 GB models are 153 (below)
}
# Binned chips with a narrower memory bus: (gen, tier) -> (largest GPU core
# count of the bin, its bandwidth). When the GPU core count cannot be read,
# chip.py assumes the bin, so a speed estimate errs low, never high.
APPLE_SILICON_BINNED_GBPS: dict[tuple[str, str], tuple[int, float]] = {
    ("m3", "max"): (30, 300.0),   # 14-core CPU / 30-core GPU
    ("m4", "max"): (32, 410.0),   # 14-core CPU / 32-core GPU
    ("m5", "max"): (32, 460.0),   # 18-core CPU / 32-core GPU
}
# Chips whose bandwidth depends on the memory fitted: (gen, tier) ->
# (RAM GB at or below which, bandwidth).
APPLE_SILICON_SMALL_RAM_GBPS: dict[tuple[str, str], tuple[int, float]] = {
    ("m6", "base"): (16, 153.0),
}
# Smallest GPU core count sold per (gen, tier). Used only when the real count
# cannot be read (or a chip is emulated), so the prompt-speed estimate errs low.
APPLE_SILICON_MIN_GPU_CORES: dict[tuple[str, str], int] = {
    ("m1", "base"): 7,  ("m1", "pro"): 14, ("m1", "max"): 24, ("m1", "ultra"): 48,
    ("m2", "base"): 8,  ("m2", "pro"): 16, ("m2", "max"): 30, ("m2", "ultra"): 60,
    ("m3", "base"): 8,  ("m3", "pro"): 14, ("m3", "max"): 30, ("m3", "ultra"): 60,
    ("m4", "base"): 8,  ("m4", "pro"): 16, ("m4", "max"): 32,
    ("m5", "base"): 8,  ("m5", "pro"): 16, ("m5", "max"): 32, ("m5", "ultra"): 64,
    ("m6", "base"): 8,
}


# ─────────────────────────────────────────────────────────────────────
# tok/s estimate inputs (models_catalog.estimate_decode_tok_s)
# ─────────────────────────────────────────────────────────────────────
#
#   seconds per token = bytes read per token / (peak GB/s x fraction) + overhead
#
# Fitted on llama.cpp discussion #4167 (Llama 7B at F16, Q8_0 and Q4_0 on 34
# Apple chip configurations, M1 to M6): fraction 0.88 and 4 ms give an RMS
# error of 8% on the non-Ultra chips and 4% (max 9%) on chips at or below
# 200 GB/s. M1-M3 Ultras run 10-40% slower than this (the die-to-die link);
# M5 Pro/Max/Ultra 15-25% faster (newer llama.cpp in that table). On this
# M5 Max (40-core) llama-bench runs the fit is within 5% for the dense
# Qwen 3.8 27B Q4 (28.5 measured) and Gemma 4 12B Q4 (59 measured).
DECODE_REALIZED_BW_FRACTION = 0.88
# MoE routing and expert dispatch cost ~8 ms a token on top of the reads
# (M5 Max: Qwen 3.6 Q4 95-100 and Q8 77-87 tok/s, Gemma 26B IQ3_S 81-83,
# Qwen 3.6 IQ2_M 77-84; M2 Ultra: Qwen3 30B-A3B
# Q8 79, gpt-oss 120B 86, from llama.cpp's benches/mac-m2-ultra). is_moe := active/total < 0.5.
DECODE_MOE_ACTIVE_FRAC_THRESHOLD = 0.5
DECODE_COMPUTE_OVERHEAD_MOE_S = 0.008
DECODE_COMPUTE_OVERHEAD_DENSE_S = 0.004
# Prompt reading is compute-bound: tok/s = K[gen] x GPU cores / B params,
# K from #4167's pp512 (Llama 7B Q4_0, tok/s x 6.74 B / GPU cores): M1 ~105,
# M2 ~118, M3 ~126, M4 ~148, M5 ~520 (the GPU neural accelerators), M6 ~555.
# For a MoE, B params = sqrt(total x active): fitted on the M5 Max, where
# Qwen 3.6 35B-A3B reads 2036 (Q4, pp4096) and 2106 (Q8, pp8192) tok/s.
PREFILL_TOKS_PER_CORE_B: dict[str, float] = {
    "m1": 105.0, "m2": 118.0, "m3": 126.0, "m4": 148.0, "m5": 520.0, "m6": 555.0,
}


# ─────────────────────────────────────────────────────────────────────
# Thermal caps (thermal.py)
# ─────────────────────────────────────────────────────────────────────
#
# Advisory back-off per heat level. Each entry:
#   throttle, thread_scale_laptop, thread_scale_other, batch_scale,
#   cooldown_seconds, reason
# (a single thread_scale where laptop/other are equal). "nominal" = no change.
THERMAL_CAPS: dict[str, dict[str, object]] = {
    "nominal": {
        "throttle": False,
        "thread_scale_laptop": 1.0, "thread_scale_other": 1.0,
        "batch_scale": 1.0, "cooldown_seconds": 0,
        "reason": "No thermal pressure; run at full configured speed.",
    },
    "fair": {
        "throttle": True,
        "thread_scale_laptop": 0.75, "thread_scale_other": 0.85,
        "batch_scale": 0.75, "cooldown_seconds": 1,
        "reason": "Mild thermal pressure; trim parallelism slightly.",
    },
    "serious": {
        "throttle": True,
        "thread_scale_laptop": 0.5, "thread_scale_other": 0.5,
        "batch_scale": 0.5, "cooldown_seconds": 3,
        "reason": "Notable thermal pressure; halve parallelism and pause between requests.",
    },
    "critical": {
        "throttle": True,
        "thread_scale_laptop": 0.25, "thread_scale_other": 0.35,
        "batch_scale": 0.25, "cooldown_seconds": 8,
        "reason": "Critical thermal pressure; minimise load and cool down between requests.",
    },
}
