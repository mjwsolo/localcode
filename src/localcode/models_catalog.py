"""Model catalog — single source of truth for available models.

Every entry must be transparent: name, source, exact filename, size, license,
where it'll be downloaded, and any caveats. The picker UI reads from this list
so users see exactly what they're choosing.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path


DEFAULT_MODEL_DIR = Path.home() / ".local" / "share" / "localcode" / "models"


def model_dir() -> Path:
    """Resolve where GGUFs should live. Honors `runtime.model_dir` in config
    when set (expanded + normalized); otherwise falls back to the default
    under `~/.local/share/localcode/models`.
    """
    try:
        from .config import load_config
        raw = (load_config().runtime.model_dir or "").strip()
        if raw:
            return Path(raw).expanduser().resolve()
    except Exception:
        pass
    return DEFAULT_MODEL_DIR


# Backwards-compat name for code that imports the constant. Lookups on this
# object still resolve through `model_dir()`, not the module-load snapshot.
# Most callers should use `model_dir()` or `ModelChoice.local_path` directly.
CANONICAL_MODEL_DIR = DEFAULT_MODEL_DIR


@dataclass(frozen=True)
class Drafter:
    """A vendor-trained speculative drafter for ONE target model (MTP head or
    DFlash block drafter). It ships with the model: the download that installs
    the model installs the drafter too, and the launcher passes it as
    `--model-draft` with its `--spec-type`. Every drafted token is verified by
    the target, so the output is the target's own; measured 1.5x to 2.3x decode
    on Apple Silicon. Only drafters trained for the exact model are listed:
    a generic small model as drafter is what failed in the past.
    """
    filename: str          # local name (unique across families)
    hf_repo: str           # repo that ships it (may differ from the model's)
    hf_filename: str       # path inside that repo
    spec_type: str         # llama-server --spec-type: "draft-mtp" | "draft-dflash" | "draft-dflash2" | "draft-dspark"
    size_gb: float
    size_bytes: int        # exact, from the HF API (download completeness)
    sha256: str            # verified after download
    revision: str = "main"
    n_max: int = 0         # measured draft length for this pairing; 0 = the kind's usual one

    @property
    def local_path(self) -> Path:
        return model_dir() / self.filename


def installed_drafter_path(drafter: Drafter | None) -> Path | None:
    """Only complete sidecars take up launch memory and enable speculation."""
    if drafter is None:
        return None
    try:
        path = drafter.local_path
        if path.is_file() and path.stat().st_size == drafter.size_bytes:
            return path
    except OSError:
        pass
    return None


# Verified live 2026-10-09 (greedy, same coding prompt, bundled v0.6.0 server):
# gemma-4-12b Q4_K_XL 55 -> 120-139 tok/s; Qwen3.6-35B IQ2_M 129 -> 224 (DFlash);
# Muse Glimmer Q4_K_XL 30 -> 45 (DFlash). Qwen 3.8 27B carries its head inside
# the GGUF (`nextn_predict_layers`) and needs no file.
DRAFTER_GEMMA_12B = Drafter(
    filename="mtp-gemma-4-12b-it-Q8_0.gguf", hf_repo="unsloth/gemma-4-12b-it-GGUF",
    hf_filename="MTP/mtp-gemma-4-12b-it-Q8_0.gguf", spec_type="draft-mtp",
    size_gb=0.47, size_bytes=465109248,
    sha256="145db9094bc0f85f1701e255a2ed216dcc9800fc8bc8631ad00905b456bd451b",
    revision="fc034cfff751157913579611efad8462ac1be606",
)
DRAFTER_GEMMA_26B = Drafter(
    filename="mtp-gemma-4-26B-A4B-it-Q8_0.gguf", hf_repo="unsloth/gemma-4-26B-A4B-it-GGUF",
    hf_filename="MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf", spec_type="draft-mtp",
    size_gb=0.46, size_bytes=461766816,
    sha256="6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b",
    revision="c099eb48e663fd284577b04978a94ffccb261841",
)
DRAFTER_QWEN36 = Drafter(
    filename="dflash-Qwen3.6-35B-A3B-Q8_0.gguf", hf_repo="ggml-org/Qwen3.6-35B-A3B-GGUF",
    hf_filename="dflash-Qwen3.6-35B-A3B-Q8_0.gguf", spec_type="draft-dflash",
    size_gb=0.42, size_bytes=421060800,
    sha256="339030c9dad4f410c7ef2d6cbd6e38251a84fabb59c44db992538c2451a0efee",
    revision="baec3ebee244827cda0f4557eafa8b28f7545fa6",
)
# DFlash 2 from the DFlash authors (z-lab mirror of incoai). Measured against
# ggml-org's DFlash v1 on the same Q4_K_XL Muse, greedy, 600 tokens: accept
# rate 0.74 vs 0.60, decode +12%, identical output, vision unaffected.
DRAFTER_MUSE = Drafter(
    filename="dflash2-Muse-Glimmer-30B-Q4_K_M.gguf", hf_repo="z-lab/Muse-Glimmer-30B-DFlash2-GGUF",
    hf_filename="Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf", spec_type="draft-dflash",
    size_gb=1.65, size_bytes=1645657280,
    sha256="93dbfb6f88e4645dec1347cf93f9d6fc80b90d413038722385b2a8e53565c949",
    revision="880882627431093d99d3b2368efb4a6fcf12d4cb",
)
# Meta's own DFlash 2 drafter for 1.5, converted by Unsloth. A 1.0 drafter does not fit 1.5.
DRAFTER_MUSE_15 = Drafter(
    filename="dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
    hf_filename="dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", spec_type="draft-dflash",
    size_gb=1.88, size_bytes=1883987232,
    sha256="06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9",
    revision="29b3d2c34632b7d5f2df1a915c00cba1657d00b2",
)
# NemoChonk Nano's MTP layer, which Unsloth ships beside the weights instead of inside them.
DRAFTER_NEMOCHONK = Drafter(
    filename="mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", hf_repo="unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
    hf_filename="mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", spec_type="draft-mtp",
    size_gb=3.53, size_bytes=3530492736,
    sha256="634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce",
    revision="25d0e9572ce7fec24a70273d1b1e745f5f052290",
)
# Qwen4's quants carry an MTP layer, but Unsloth retrained it on 2026-12-07 and ships the new head
# as a separate file (their B200 test: mean accepted length 2.51 -> 3.07; 1.31x -> 1.63x decode).
# The file beats the layer inside the quants we pin, and it saves re-downloading a 25 GB shard.
# Needs upstream #33778 (in the pinned llama.cpp) for the head's input norm. Measured on Apple Silicon,
# UD-Q4_K_XL, greedy, fresh server per prompt (code / file edit / long-context answer):
# no drafter 69 / 72 / 71 tok/s; in-GGUF layer at 4 tokens 95 / 73 / 74 (34-52% accepted);
# this file at 4 tokens 105 / 78 / 86 (49-78% accepted). 3 tokens was ~4% faster, within
# noise of the shared default, so it keeps llama_cpp_mtp_draft. Output differs from no-drafter
# only at near-tie tokens, the same places the in-GGUF layer already differs.
# A DFlash2 block drafter for Qwen4 (reads the attention input after the hyper-connection mix,
# upstream `dflash.target_feature_tap`, formerly patch 0027) won a small single-turn codegen set but lost a LocalCode agent run (same 8/8
# pass rate, 231 s vs 177 s), so the MTP file stays the default.
DRAFTER_QWEN4 = Drafter(
    filename="mtp-Qwen4-35B-A3B-Q8_0.gguf", hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
    hf_filename="MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", spec_type="draft-mtp",
    size_gb=2.01, size_bytes=2006805984,
    sha256="09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6",
    revision="252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c",
)
# Unsloth's DSpark block drafter, shipped in the same repo as the Inkling GGUFs we use.
DRAFTER_INKLING = Drafter(
    filename="dspark-Inkling-2-Mini-Q8_0.gguf", hf_repo="unsloth/Inkling-2-Mini-GGUF",
    hf_filename="dspark-Inkling-2-Mini-Q8_0.gguf", spec_type="draft-dspark",
    size_gb=0.50, size_bytes=503889952,
    sha256="3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0",
    revision="8078d149286eec7193795413b9e0643da6d11fa1",
)
# Community models another model's drafter was measured on, by the base model their card names.
# Only tested pairings: a fine-tune can drift far enough that a drafter slows it down.
# Pack of Pups (ternary Qwen4 35B, no head of its own), code / prose tok/s: 77 / 78 without,
# 112 / 90 at length 2, 126 / 75 at Qwen4's length 4.
DERIVED_DRAFTERS: dict[str, Drafter] = {"loyalai/pack-of-pups": replace(DRAFTER_QWEN4, n_max=2)}
DRAFTERS: list[Drafter] = [DRAFTER_GEMMA_12B, DRAFTER_GEMMA_26B, DRAFTER_QWEN36, DRAFTER_MUSE, DRAFTER_MUSE_15, DRAFTER_QWEN4,
                          DRAFTER_INKLING, DRAFTER_NEMOCHONK]
# Sidecar files earlier releases downloaded on the user's behalf (the user never
# picked them) that a newer Drafter record has replaced. The supervisor deletes
# them from the models directory; nothing else ever references these names.
RETIRED_SIDECARS: tuple[str, ...] = (
    "dflash-Muse-Glimmer-30B-Q4_0.gguf",   # DFlash v1, replaced by DFlash 2 in 0.5.9
)


@dataclass(frozen=True)
class ModelChoice:
    key: str               # short id used in config (e.g. "gemma", "qwen")
    name: str              # display name
    hf_repo: str           # HuggingFace repo (e.g. "unsloth/gemma-4-26B-A4B-it-GGUF")
    filename: str          # exact GGUF filename in the repo
    size_gb: float         # download size
    active_params: str     # active parameter count (for MoE)
    architecture: str      # architecture identifier (matches llama.cpp arch enum)
    license: str           # license tag
    # HumanEval pass@1 measured ON THIS STACK (quantized weights + our
    # TurboQuant KV cache + llama-server path). NOT the paper/upstream
    # number. None when we haven't measured. The earlier field
    # `swe_bench_verified` was the paper number of the full-precision
    # upstream model — removed because quoting it next to our config
    # was misleading.
    humaneval_pass_at_1: float | None
    notes: str             # honest caveats / fit info
    # Optional vision sidecar. When set, llama-server can be launched
    # with `--mmproj <path>` to enable image input. The mmproj is a
    # separate file from the text-decoder GGUF; it lives in the same
    # HF repo and the same model_dir on disk. Identical for all quants
    # of the same model family (the projector quality is independent
    # of the text-decoder quant).
    #
    # `mmproj_filename` is the LOCAL filename — must be unique across
    # model families so Gemma's mmproj and Qwen's mmproj don't overwrite
    # each other on download. `mmproj_hf_filename` is what HF calls it
    # in the repo (commonly just `mmproj-F16.gguf` for both families,
    # which is why we need the separate local name).
    mmproj_filename: str | None = None
    mmproj_size_gb: float = 0.0  # download size of the mmproj sidecar
    mmproj_hf_filename: str | None = None  # HF-side filename; defaults to mmproj_filename
    # Projectors an earlier release downloaded for this model: still used when present, so an existing install keeps
    # image support without downloading the current file again.
    mmproj_previous: tuple[str, ...] = ()
    # sha256 of the projector when Hugging Face's listing gave one (community repos).
    mmproj_sha256: str | None = None
    # Integrity pinning (both optional, default = unpinned = current behavior).
    # `revision` pins the download to a specific git revision (commit SHA or
    # tag) instead of the mutable `main` branch tip — upstream silently swaps
    # weights under the same filename (see the Gemma notes), and a pinned
    # revision makes a swap visible. `sha256` is the expected hex digest of the
    # GGUF; when set, the download is verified after completion and DELETED +
    # rejected on mismatch. Populate these as hashes/revisions are captured;
    # any entry left unpinned downloads exactly as before.
    revision: str = "main"
    sha256: str | None = None
    # Exact byte size from the HF API. The old completeness check allowed a
    # 3% tolerance, which cannot distinguish a good file from a stale one:
    # upstream re-published gemma-4-26B-A4B UD-Q8_K_XL with the same name and
    # a 1,984-byte difference, and the stale copy was silently kept for months
    # while emitting <unused17> garbage instead of text. An exact size catches
    # that for free; sha256 above catches a same-size swap.
    size_bytes: int | None = None
    # How hidden reasoning is controlled for this model. ONE switch, applied by
    # the server command (server_cmd / runtime), never by per-wire request hints:
    #   "server"        llama-server --reasoning off --reasoning-budget 0 silences it
    #                   (gemma 4, Qwen 3.x: verified 4 tokens, empty reasoning channel)
    #   "always"        the model always reasons and ships no off switch (Muse
    #                   Glimmer: only "Reasoning strength: low|medium|high|xhigh" in the
    #                   system prompt; Meta recommends high/xhigh for agentic work)
    #   "none"          no reasoning channel at all (diffusion)
    #   "reasoning_effort" the template's own effort kwarg, "none" when off (Inkling 2)
    #   "chat_template" legacy name for "server" (kept for old configs)
    reasoning_control: str = "chat_template"
    reasoning_budget_tokens: int = 8192
    preserves_reasoning: bool = True
    supports_parallel_tools: bool = False
    supports_systemone: bool = False
    # Vendor-trained speculative drafter shipped with the model (see Drafter).
    drafter: Drafter | None = None
    # Split (sharded) GGUF: ((repo_path, bytes), ...) in shard order. Empty for
    # a single file. `filename` is then the first shard; all shards are stored
    # flat beside it and size_gb is their sum.
    shards: tuple[tuple[str, int], ...] = ()

    @property
    def hf_url(self) -> str:
        return f"https://huggingface.co/{self.hf_repo}/blob/{self.revision}/{self.filename}"

    @property
    def local_path(self) -> Path:
        return model_dir() / self.filename

    @property
    def mmproj_path(self) -> Path | None:
        """Where the vision projector lives on disk (None if model has no
        vision sidecar)."""
        if not self.mmproj_filename:
            return None
        return model_dir() / self.mmproj_filename

    # ------------------------------------------------------------------
    # Declarative capability surface.
    #
    # These properties make a model's intended modalities EXPLICIT so the
    # picker/runtime can reason about them and a misconfigured future entry
    # can't silently lose a capability. They describe the model's INTENT,
    # not whether the host can currently exercise it — the actual gates are:
    #   * vision: requires an mmproj sidecar AND the launch path passing
    #     `--mmproj` to llama-server (see runtime.py / mmproj_path below).
    #   * audio in/out: hardware-gated only (macOS mic/speakers, handled in
    #     voice.py). It is model-AGNOSTIC today — every text model can be
    #     spoken to / read aloud because audio is transcribed to / synthesized
    #     from text at the voice layer, not inside the model. So we default
    #     both audio flags True for all entries and let voice.py do the real
    #     hardware gating.
    # ------------------------------------------------------------------

    @property
    def supports_vision(self) -> bool:
        """True iff the model ships a vision projector (mmproj) sidecar.

        Derived from `mmproj_filename` — this is the single, obvious place
        that defines vision capability. Unchanged in behavior from the
        original inference (`mmproj_filename is not None`); now documented
        as the declarative source of truth. Note the runtime must still pass
        `--mmproj` at launch for image input to actually work.
        """
        return self.mmproj_filename is not None

    @property
    def supports_thinking(self) -> bool:
        """True iff the model has a toggleable hidden-reasoning channel.

        Gate for the `/thinking` policy. Block-diffusion models (`diffusion_*`)
        generate spans in parallel, not token-by-token, so they have no
        hidden-reasoning stream to toggle (the status bar shows `n/a`); every
        other catalog arch supports it. Derived from the architecture.
        """
        return self.reasoning_control != "none"

    @property
    def supports_audio_in(self) -> bool:
        """True if the model may be addressed by voice (speech -> text).

        Model-agnostic today: speech is transcribed to text before it reaches
        the model, so every entry supports it. The real gate is microphone
        hardware availability (macOS), enforced in voice.py.
        """
        return True

    @property
    def supports_audio_out(self) -> bool:
        """True if the model's replies may be spoken (text -> speech).

        Model-agnostic today: replies are synthesized from text after the
        model produces them, so every entry supports it. The real gate is
        speaker/TTS hardware availability (macOS), enforced in voice.py.
        """
        return True

    @property
    def capabilities(self) -> frozenset[str]:
        """The set of capability tags this model declares.

        A convenience rollup of the individual `supports_*` properties for
        callers that prefer set membership (e.g. `"vision" in choice.capabilities`).
        Always derived from the properties above so the two views can't drift.
        """
        caps = set()
        if self.supports_vision:
            caps.add("vision")
        if self.supports_thinking:
            caps.add("thinking")
        if self.supports_audio_in:
            caps.add("audio_in")
        if self.supports_audio_out:
            caps.add("audio_out")
        return frozenset(caps)


# DeepSeek V4 Flash ships only as split quants of 82 GB and more, so it is a
# 128 GB Mac model. Vision-Exp is DeepSeek's V4 Flash with image input; it
# scores above the text-only 0731 release on DeepSeek's agent benchmarks.
DEEPSEEK_V4_FLASH_REVISION = "87ce15810931a270f165e5e50439cd446f6b4ba5"
DEEPSEEK_V4_FLASH_NOTES = (
    "DeepSeek V4 Flash: 284B total, about 13B active per token (6 of 256 "
    "experts plus one shared), compressed sparse attention, 1M-token trained "
    "context. This is DeepSeek's Vision-Exp release (Sept 2026): V4 Flash "
    "0731 with image input added, scoring higher than 0731 on DeepSeek's "
    "agent benchmarks. Every quant is a multi-part download of 82 GB or "
    "more: 128 GB Macs only. Pair with the F16 projector for image input."
)

# DeepSeek V4.1 Flash 1214 (Dec 2026). Its 1-bit quant is 233 GB, but 111 GB of
# that is the Engram table (the last shard), which llama-server reads from disk
# row by row (--lazy-mode on), and the MoE experts are memory-mapped, so a Mac
# with less RAM than the file pages experts in from the SSD.
DEEPSEEK_V41_FLASH_REVISION = "d84dcdef7b153330554f89c54070152486b12b8f"
DEEPSEEK_V41_FLASH_NOTES = (
    "DeepSeek V4.1 Flash 1214 (Dec 2026): DeepSeek's newest open model, a large "
    "MoE with an Engram memory table, 1M-token trained context and image input. "
    "The 1-bit quant is a 233 GB download; 111 GB of it is the Engram table, "
    "which stays on disk and is read as needed."
)

# Inkling 2 Mini (Thinking Machines, Nov 2026): a looped MoE with image input.
# Unsloth's root GGUFs use its own looped layout, which mainline llama.cpp cannot
# read; the same tensors in the mainline `inkling2_loop` layout sit in
# `Mainline_Support/` as `.gguf_file` (see hf_quants.MAINLINE_FOLDERS). They need
# llama.cpp after upstream #32694 plus #32704 (patch 0013) for the NVFP4 scales.
INKLING2_MINI_REVISION = "ea0c79b2ecd73669e774c8519b79bfabfddbc027"
INKLING2_MINI_NOTES = (
    "Thinking Machines Inkling 2 Mini: looped MoE, 26B total, about 5B "
    "effective active per token (the middle 12 of 24 layers run three times), "
    "128 experts with 8 active, image input, 1M trained context. Apache 2.0."
)


# Flint 1.1 (Recursive, 2026-12-02): same base model, architecture, tokenizer and
# chat template as Flint, newly post-trained. Pinned like every Unsloth upload.
FLINT_1_1_REVISION = "3a53d35c54c9cc25c24d535df4d262e10ab04b33"
FLINT_1_1_NOTES = (
    "Recursive's coding-agent MoE, updated Dec 2026: 39.8B total, ~2.5B active "
    "per token, sliding-window / full attention interleave, 256K context. Same "
    "base as Flint, re-post-trained for agentic coding and tool use (Recursive "
    "reports Terminal-Bench 2.1 64.5% vs 54.9%, and far fewer malformed tool "
    "calls). Text-only. It reasons on every step and cannot be told not to, "
    "so it is not the default pick."
)

# Qwen4 35B-A3B (Alibaba, 2026-12-03): new qwen4exp architecture (hybrid attention + SSM,
# hyper-connections, a sparse-attention indexer, per-layer n-gram embeddings). Unsloth ships every
# quant as two files; the second is the same 11.5 GB per-layer embedding table for every quant.
# Pinned at Unsloth's Dynamic v3.5 upload of 2026-12-28.
QWEN4_REVISION = "61e125a455b30ec3f2c024c3dc241c12587fad19"
QWEN4_NOTES = (
    "Alibaba's Qwen4, Dec 2026: a 35B MoE with about 3B active per token "
    "(top-8 of 256 experts + 1 shared), hybrid attention and SSM layers, a "
    "sparse-attention indexer and 1M native context. Image input with the "
    "F16 mmproj. Every quant includes an 11.5 GB per-layer embedding table, "
    "so even the smallest is a 22 GB download. Apache 2.0."
)
# Unsloth replaced the first part of these quants under the same names: on 2026-12-07 ("Official Qwen4
# MTP update": the retrained built-in MTP layer, same sizes) and on 2026-12-28 (Dynamic v3.5). A Mac
# that has an older one keeps using it, and /models offers the new one (bootstrap.is_previous_upload).
# Per file: the part's bytes before v3.5, and the sha256 of the 2026-12-03 and 2026-12-07 uploads. The second
# part never changed, so an update fetches the first only.
# UD-IQ2_M has no v3.5 version: UD-Q2_K_XL replaces it as the smaller pick (same Macs, 1.1 GB more).
QWEN4_SECOND_PART_BYTES = 11520258240
PREVIOUS_FIRST_PARTS: dict[str, tuple[int, tuple[str, ...]]] = {
    "Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf": (10825818208, (
        "0e9808d380980e82a8bee74e3c5df7d009b0c2534d9649f277a6cb22d1e3a7bf",
        "0853d8fb30bf39283ae641ace1a882db3525618c7a3e08c0dd56c9d4655810fe")),
    "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf": (9752076384, (
        "83f6df72874c45d9340bb44a4de493a20484422035cb1c9b25cbf36d807a9a96",
        "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee")),
    "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf": (12954108000, (
        "cce1a248ac223b741c02c8acb73d50686ce45b9fd2f6ee803a97900217272569",
        "790e2aa968be66f52fd0a0c0d34d41f7f4c1695e63bdb6e72212027076a2b155")),
    "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf": (11876524128, (
        "514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295",
        "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b")),
    "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf": (18288935008, (
        "63ad2e3c3a7c34cc35d68f94e57a9de3b809831f869510fc2a31663874f21f74",
        "f90fbe8b2910dab37fb5302320f68282c760370834011f3b914f07641f02380b")),
    "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf": (17214963808, (
        "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb",
        "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30")),
    "Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf": (16161538144, (
        "3f2281d1735242bfc7d44d28f151e54a3b3d963c2796b320a2621eca7ef0f75a",
        "f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406")),
    "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf": (19360743520, (
        "3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967",
        "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810")),
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf": (24719106144, (
        "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8",
        "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6")),
    "Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf": (29186981984, (
        "51a62faf719e54096d462a20aa7cb8061213bc5a875c6ba59697461ad3cf52f4",
        "7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a")),
    "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf": (40530169952, (
        "fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7",
        "30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8")),
}
# The BF16 projector an earlier release downloaded with Qwen 4 (0.6.0's ISTA-DASLab quants): the same
# vision encoder, so a Mac that has it keeps image input without downloading the F16 one.
QWEN4_MMPROJ_PREVIOUS = ("mmproj-Qwen4-35B-A3B-BF16.gguf",)

MUSE_GLIMMER_15_REVISION = "29b3d2c34632b7d5f2df1a915c00cba1657d00b2"
MUSE_GLIMMER_15_NOTES = (
    "Meta's Muse Glimmer 1.5 30B (Dec 2026): a dense vision model for coding and "
    "running agents locally, the same size as 1.0 with a 1M native context. It "
    "always reasons; its levels are low, medium, high and xhigh (its default). "
    "Unsloth's quant of Meta's weights, with Meta's DFlash 2 drafter and an "
    "image encoder."
)

# NemoChonk Nano (Mistral 5 Nano, Mistral, 2026-12-16 preview): 95B MoE with about 7B active per token.
# 40 blocks, 32 of them Gated DeltaProduct mixers (recurrent) and 8 NoPE attention layers with a sparse
# top-k indexer, and 512 latent experts (10 used, MXFP4 in the original weights). Unsloth's files, which
# carry Mistral's recommended sampling (temperature 1.0, top_p 1.0, min_p 0.005) for the server to use.
# The MTP layer is a separate file (DRAFTER_NEMOCHONK) and the BF16 projector adds image input.
NEMOCHONK_NANO_REPO = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"
NEMOCHONK_NANO_REVISION = "25d0e9572ce7fec24a70273d1b1e745f5f052290"
NEMOCHONK_NANO_MMPROJ = "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
NEMOCHONK_NANO_MMPROJ_HF = "mmproj-BF16.gguf"
NEMOCHONK_NANO_MMPROJ_GB = 3.38
NEMOCHONK_NANO_NOTES = (
    "Mistral's NemoChonk Nano preview (Mistral 5 Nano): 95B total, about 7B "
    "active per token (10 of 512 experts plus one shared), mostly recurrent "
    "layers with 8 sparse-attention layers, so its cache stays small at long "
    "context. 1M native context. Reasoning levels low, high and max (no off "
    "level: thinking off asks for low). Unsloth's files, with Mistral's "
    "MTP head as a separate drafter for faster decoding. Image input with the "
    "BF16 mmproj. Mistral 5 Ecosystem Open-Weight License: free "
    "to use and redistribute with its notice; a separate license is needed to "
    "sell it as a hosted model API or above $1B yearly revenue."
)

# Older verified installations can stay in place. Fresh transfers must always
# match the active revision. Index by current digest so sidecars cannot inherit it.
QWEN38_Q4_SHA256 = "2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211"
PREVIOUS_INSTALLS = {
    (QWEN38_Q4_SHA256, 17559178144): "3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e",
}


CHOICES: list[ModelChoice] = [
    ModelChoice(
        key="gemma",
        sha256="878be93f9c238ea853b3fd1eb602637ce3cf1cddea56dc345d9a7bf2d6093e29",
        size_bytes=11289671136,
        name="Gemma 4 26B-A4B (Q3)",
        hf_repo="unsloth/gemma-4-26B-A4B-it-GGUF",
        filename="gemma-4-26B-A4B-it-UD-IQ3_S.gguf",
        size_gb=11.29,
        active_params="3.8B (top-8 of 128 experts)",
        architecture="gemma4-iswa",
        license="Gemma (Google) — research + commercial w/ attribution",
        humaneval_pass_at_1=0.951,  # 156/164 measured on this stack 2026-04-22
        notes="Comfortable fit on 16 GB Mac. Has Apr-11 chat template + Apr-8 tokenizer fixes. Tool calling via Gemma 4 native format. Measured 95.1% HumanEval pass@1 at IQ3_S + TurboQuant KV on our harness. Upstream silently refreshed these weights 2026-07-16 (tool-calling + vision fixes, same filenames) — copies downloaded before then are stale; delete and re-download to pick up the fixes.",
        mmproj_filename="mmproj-gemma-4-26B-A4B-F16.gguf",
        mmproj_size_gb=1.2,
        mmproj_hf_filename="mmproj-F16.gguf",
        drafter=DRAFTER_GEMMA_26B,
    ),
    ModelChoice(
        key="gemma-q2",
        revision="c099eb48e663fd284577b04978a94ffccb261841",
        sha256="3fe245f4436ab44c103291222e81c514e53ca382871b555df24fea11e36b3c3a",
        size_bytes=10014755296,
        name="Gemma 4 26B-A4B (Q2)",
        hf_repo="unsloth/gemma-4-26B-A4B-it-GGUF",
        filename="gemma-4-26B-A4B-it-UD-IQ2_M.gguf",
        size_gb=10.01,
        active_params="3.8B (top-8 of 128 experts)",
        architecture="gemma4-iswa",
        license="Gemma (Google) — research + commercial w/ attribution",
        humaneval_pass_at_1=None,
        notes=(
            "The 16 GB pick of the 26B MoE. On a 16 GB M4 it ran the 14-task regression set 28/28 in "
            "7.6-8.6 min (31 tok/s replies) against 27 min for Qwen 3.8 27B IQ2_XXS (2026-12-16). With "
            "its drafter it fits the GPU only with the image projector on the CPU (placement.plan)."
        ),
        mmproj_filename="mmproj-gemma-4-26B-A4B-F16.gguf",
        mmproj_size_gb=1.2,
        mmproj_hf_filename="mmproj-F16.gguf",
        drafter=DRAFTER_GEMMA_26B,
    ),
    ModelChoice(
        key="gemma-12b",
        sha256="90fd944d227e9d9b68e7e2c7d5b57b79d4c66ed521b0919fbbd932cf834f6f8e",
        size_bytes=7366423360,
        name="Gemma 4 12B (Q4)",
        hf_repo="unsloth/gemma-4-12b-it-GGUF",
        filename="gemma-4-12b-it-UD-Q4_K_XL.gguf",
        size_gb=7.37,
        active_params="12B (dense)",
        architecture="gemma4-iswa",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=(
            "Mid-sized dense Gemma 4 — sits between E4B and the 26B MoE. "
            "UD-Q4_K_XL fits 16 GB unified memory (~7.4 GB weights + KV + mmproj). "
            "Native multimodal (vision + audio). Apache 2.0. Upstream silently "
            "refreshed these weights 2026-07-16 (tool-calling + vision fixes, same "
            "filenames) — copies downloaded before then are stale; delete and "
            "re-download to pick up the fixes."
        ),
        mmproj_filename="mmproj-gemma-4-12b-F16.gguf",
        mmproj_size_gb=0.18,  # 175 MB on HF as of 2026-09 (repo re-exported the projector)
        mmproj_hf_filename="mmproj-F16.gguf",
        drafter=DRAFTER_GEMMA_12B,
    ),
    ModelChoice(
        key="gemma-12b-bf16",
        sha256="5a5eefea73350705c6753105b725a51301d653e8d6646173db29a7e8da8e6efd",
        size_bytes=23832066656,
        name="Gemma 4 12B (BF16, full)",
        hf_repo="unsloth/gemma-4-12b-it-GGUF",
        filename="gemma-4-12b-it-BF16.gguf",
        size_gb=23.8,
        active_params="12B (dense)",
        architecture="gemma4-iswa",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=(
            "Full-precision BF16 — reference quality, zero quantization loss (this is the 100% "
            "baseline every quant's '% of BF16' is measured against). ~24 GB weights → needs "
            "≥48 GB unified memory (sweet spot 64-128 GB Apple Silicon). 16/24 GB Macs CANNOT run "
            "this — use the [gemma-12b] Q4 entry instead. Same dense 12B as the Q4 entry, just "
            "unquantized. Output quality untested on this stack, but the BF16 GGUF is verified to "
            "exist as a SINGLE file (not sharded) and the mmproj filename is confirmed against the "
            "repo (2026-06-12), so the download resolves."
        ),
        mmproj_filename="mmproj-gemma-4-12b-F16.gguf",
        mmproj_size_gb=0.18,  # 175 MB on HF as of 2026-09
        mmproj_hf_filename="mmproj-F16.gguf",
        drafter=DRAFTER_GEMMA_12B,
    ),
    ModelChoice(
        key="qwen",
        sha256="2be7ef1ed7e1af8b10d3829102cf9a6c2bd5ddb64d675b4ece23a60799403d43",
        size_bytes=11522702304,
        name="Qwen 3.6 35B-A3B (Q2)",
        hf_repo="unsloth/Qwen3.6-35B-A3B-GGUF",
        filename="Qwen3.6-35B-A3B-UD-IQ2_M.gguf",
        size_gb=11.52,
        active_params="3.0B (top-8 + 1 shared of 256 experts)",
        architecture="qwen35moe",
        license="Apache 2.0",
        humaneval_pass_at_1=0.947,  # 126/133 measured on this stack 2026-04-22 (stopped early at 81%)
        notes="Full GPU offload on 16 GB M4. Hybrid attn + Mamba-2 SSM. Native 262K context. Requires the multi-region mmap patch (llama-cpp-turboquant commit 3d66675b8).",
        mmproj_filename="mmproj-Qwen3.6-35B-A3B-F16.gguf",
        mmproj_size_gb=0.9,
        mmproj_hf_filename="mmproj-F16.gguf",
        drafter=DRAFTER_QWEN36,
    ),
    ModelChoice(
        key="diffusiongemma",
        sha256="24523b6c833c9ce9f5f34f9b333ab1517d73d6f1e76a103645353114c8028bc5",
        size_bytes=16806810208,
        name="Gemma 4 Diffusion 26B-A4B (Q4)",
        hf_repo="unsloth/diffusiongemma-26B-A4B-it-GGUF",
        filename="diffusiongemma-26B-A4B-it-Q4_K_M.gguf",
        size_gb=16.81,
        active_params="4B (adaptive diffusion MoE)",
        architecture="diffusion_gemma",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=(
            "Google DiffusionGemma 26B-A4B instruction model — experimental diffusion/denoising "
            "text generation that can generate blocks in parallel instead of strictly token-by-token. "
            "Apache 2.0. GGUF Q4_K_M is ~15.7 GiB, so treat as a 32 GB+ unified-memory pick until "
            "this stack has measured load/runtime behavior. No LocalCode HumanEval number yet."
        ),
        reasoning_control="chat_template",
        reasoning_budget_tokens=0,
    ),
    ModelChoice(
        key="north-mini-code",
        sha256="d59f4cb3abec1bd3e5e185b99cdd811e3be3402cbc2bab8223081a460d5724bf",
        size_bytes=19203186784,
        name="North Mini Code 30B-A3B (Q4)",
        hf_repo="unsloth/North-Mini-Code-1.0-GGUF",
        filename="North-Mini-Code-1.0-UD-Q4_K_M.gguf",
        size_gb=19.2,
        active_params="3B active (30B total MoE)",
        architecture="cohere2_moe",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=(
            "Cohere North Mini Code 1.0 — agentic coding model; 30B total / ~3B "
            "active. Its cohere2moe arch isn't in the TurboQuant server, so "
            "LocalCode builds a dedicated llama-server from llama.cpp PR #24260 "
            "on first use (one-time, ~5-12 min) and serves it with stock flags. "
            "Apache 2.0. ~17.9 GiB; recommend 32 GB+ unified memory."
        ),
        reasoning_budget_tokens=0,
    ),
    ModelChoice(
        key="inkling-2-mini",
        # Pinned: a re-upload must be a visible change here.
        revision=INKLING2_MINI_REVISION,
        sha256="e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3",
        size_bytes=17629760736,
        name="Inkling 2 Mini 26B-A5B (Q4)",
        hf_repo="unsloth/Inkling-2-Mini-GGUF",
        filename="Inkling-2-Mini-UD-Q4_K_XL.gguf",
        shards=(("Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file", 17629760736),),
        size_gb=17.6,
        active_params="about 5B effective active (26B total looped MoE, 128 experts, 8 active)",
        architecture="inkling2_loop",
        drafter=DRAFTER_INKLING,
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=INKLING2_MINI_NOTES + " UD-Q4_K_XL: for 36 GB Macs and up.",
        mmproj_filename="mmproj-Inkling-2-Mini-F16.gguf",
        mmproj_size_gb=0.64,
        mmproj_hf_filename="mmproj-F16.gguf",
        reasoning_control="reasoning_effort",
        reasoning_budget_tokens=0,
    ),
    ModelChoice(
        key="inkling-2-mini-q8",
        revision=INKLING2_MINI_REVISION,
        sha256="2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68",
        size_bytes=22867452896,
        name="Inkling 2 Mini 26B-A5B (Q8)",
        hf_repo="unsloth/Inkling-2-Mini-GGUF",
        filename="Inkling-2-Mini-UD-Q8_K_XL.gguf",
        shards=(("Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file", 22867452896),),
        size_gb=22.9,
        active_params="about 5B effective active (26B total looped MoE, 128 experts, 8 active)",
        architecture="inkling2_loop",
        drafter=DRAFTER_INKLING,
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=INKLING2_MINI_NOTES + " UD-Q8_K_XL: near-lossless, for 48 GB Macs and up.",
        mmproj_filename="mmproj-Inkling-2-Mini-F16.gguf",
        mmproj_size_gb=0.64,
        mmproj_hf_filename="mmproj-F16.gguf",
        reasoning_control="reasoning_effort",
        reasoning_budget_tokens=0,
    ),
    ModelChoice(
        key="muse-glimmer-1.5",
        # Pinned: more quants are still being uploaded to this repo.
        revision=MUSE_GLIMMER_15_REVISION,
        sha256="638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa",
        size_bytes=15686273120,
        name="Muse Glimmer 1.5 30B (Q4)",
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        filename="Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
        size_gb=15.7,
        active_params="30B dense (+ perception encoder for vision)",
        architecture="muse_glimmer",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=MUSE_GLIMMER_15_NOTES,
        mmproj_filename="mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        mmproj_size_gb=2.06,
        mmproj_hf_filename="mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        reasoning_control="always",
        reasoning_budget_tokens=0,
        drafter=DRAFTER_MUSE_15,
    ),
    ModelChoice(
        key="muse-glimmer-1.5-q8",
        # Pinned: more quants are still being uploaded to this repo.
        revision=MUSE_GLIMMER_15_REVISION,
        sha256="3ecb6a111c87cd1ebf51898b2f5472d2d4faeb639ca9dfa058d34fac19a3e77f",
        size_bytes=29612982336,
        name="Muse Glimmer 1.5 30B (Q8)",
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        filename="Muse-Glimmer-1.5-30B-Q8_0.gguf",
        size_gb=29.6,
        active_params="30B dense (+ perception encoder for vision)",
        architecture="muse_glimmer",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=MUSE_GLIMMER_15_NOTES,
        mmproj_filename="mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        mmproj_size_gb=2.06,
        mmproj_hf_filename="mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        reasoning_control="always",
        reasoning_budget_tokens=0,
        drafter=DRAFTER_MUSE_15,
    ),
    ModelChoice(
        key="muse-glimmer",
        sha256="82bece304887a313ece08400bc030f6066c7bff5b906b0cd40308ec8a409fd38",
        size_bytes=15878222368,
        name="Muse Glimmer 30B (Q4)",
        hf_repo="unsloth/Muse-Glimmer-30B-GGUF",
        filename="Muse-Glimmer-30B-UD-Q4_K_XL.gguf",
        size_gb=15.9,
        active_params="30B dense (+ perception encoder for vision)",
        architecture="muse_glimmer",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=(
            "Meta's Muse Glimmer 30B (Meta Superintelligence Lab, Aug 2026) — a "
            "multimodal agentic model purpose-built for local deployment: multi-step "
            "reasoning, tool use, failure recovery, and vision in one model. Unsloth "
            "Dynamic UD-Q4_K_XL quant. Its muse_glimmer arch isn't in the TurboQuant "
            "server, so LocalCode builds a dedicated stock llama-server from current "
            "llama.cpp (PR #26841) on first use (one-time, ~5-12 min) and serves it "
            "with stock flags + --jinja (required by its chat template). Pair with the "
            "BF16 perception encoder for image input. ~15.9 GiB; recommend 32 GB+ "
            "unified memory."
        ),
        # Q8_0 projector: half the BF16 one (2.05 vs 3.85 GB on disk and in memory) with the same answers on screenshot
        # questions (table value, URL, option labels; temperature 0). An existing BF16 projector is still used.
        mmproj_filename="mmproj-Muse-Glimmer-30B-Q8_0.gguf",
        mmproj_size_gb=2.05,
        mmproj_hf_filename="mmproj-Muse-Glimmer-30B-Q8_0.gguf",
        mmproj_previous=("mmproj-Muse-Glimmer-30B-BF16.gguf",),
        reasoning_control="always",
        reasoning_budget_tokens=0,
        drafter=DRAFTER_MUSE,
    ),
    ModelChoice(
        key="gemma-q8",
        sha256="d4bf9791d727d7b88aeea89aba309c68086a4d51cf337047c4e51dde7e243058",
        size_bytes=27636232928,
        name="Gemma 4 26B-A4B (Q8)",
        hf_repo="unsloth/gemma-4-26B-A4B-it-GGUF",
        filename="gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf",
        size_gb=27.64,
        active_params="3.8B (top-8 of 128 experts)",
        architecture="gemma4-iswa",
        license="Gemma (Google) — research + commercial w/ attribution",
        humaneval_pass_at_1=None,
        notes="High-RAM workstation pick — same MoE architecture as the small Gemma entry, just near-lossless Q8 quant instead of IQ3_S. 3.8B active params = same decode speed class as the IQ3 version (~95 tok/s on a 614 GB/s Mac) at ~99% of BF16 quality vs ~80% on IQ3. Native multimodal — pair with the F16 mmproj for image input. Requires ≥48 GB unified memory; sweet spot on 128 GB Apple Silicon. Upstream silently refreshed these weights 2026-07-16 (tool-calling + vision fixes, same filenames) — copies downloaded before then are stale; delete and re-download.",
        mmproj_filename="mmproj-gemma-4-26B-A4B-F16.gguf",
        mmproj_size_gb=1.2,
        mmproj_hf_filename="mmproj-F16.gguf",
        drafter=DRAFTER_GEMMA_26B,
    ),
    ModelChoice(
        key="qwen-q8",
        sha256="b762215c5f507f4865df4ac3d1afa803828afa41e05ecac3fac431a67bbd88e8",
        size_bytes=38451182560,
        name="Qwen 3.6 35B-A3B (Q8)",
        hf_repo="unsloth/Qwen3.6-35B-A3B-GGUF",
        filename="Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf",
        size_gb=38.5,
        active_params="3.0B (top-8 + 1 shared of 256 experts)",
        architecture="qwen35moe",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes="High-RAM workstation pick (≥64 GB unified memory; sweet spot on 128 GB Apple Silicon). UD-Q8_K_XL keeps attention/router/embedding layers above 8-bit while bulk experts stay at Q8 → ~99.3% of BF16 quality vs ~75-80% on IQ2_M. Same 3B active params → same decode speed class as the IQ2 entry. Native 262K context. Requires the multi-region mmap patch (llama-cpp-turboquant commit 3d66675b8).",
        mmproj_filename="mmproj-Qwen3.6-35B-A3B-F16.gguf",
        mmproj_size_gb=0.9,
        mmproj_hf_filename="mmproj-F16.gguf",
        drafter=DRAFTER_QWEN36,
    ),
    ModelChoice(
        key="qwen4",
        revision=QWEN4_REVISION,
        # sha256 is the first shard (the header llama-server reads); every shard is size-checked.
        sha256="a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce",
        size_bytes=36616810784,
        name="Qwen 4 35B-A3B (Q4)",
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        filename="Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        size_gb=36.6,
        active_params="3B active (35B total MoE, top-8 of 256 experts + 1 shared)",
        architecture="qwen4exp",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=QWEN4_NOTES + " UD-Q4_K_XL: Unsloth's recommended quant.",
        mmproj_filename="mmproj-Qwen4-35B-A3B-F16.gguf",
        mmproj_size_gb=0.9,
        mmproj_hf_filename="mmproj-F16.gguf",
        mmproj_previous=QWEN4_MMPROJ_PREVIOUS,
        shards=(
            ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 25096552544),
            ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240),
        ),
        # The server's --reasoning off sets enable_thinking=false, which the template maps to effort "off".
        drafter=DRAFTER_QWEN4,
    ),
    ModelChoice(
        key="qwen4-q2",
        revision=QWEN4_REVISION,
        sha256="ba1ed0ef5fb65487e798b3cda07960e525329a6de4f99370507962f0cf124e70",
        size_bytes=27681796384,
        name="Qwen 4 35B-A3B (Q2)",
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        filename="Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
        size_gb=27.7,
        active_params="3B active (35B total MoE, top-8 of 256 experts + 1 shared)",
        architecture="qwen4exp",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=QWEN4_NOTES + " UD-Q2_K_XL: the smaller pick.",
        mmproj_filename="mmproj-Qwen4-35B-A3B-F16.gguf",
        mmproj_size_gb=0.9,
        mmproj_hf_filename="mmproj-F16.gguf",
        mmproj_previous=QWEN4_MMPROJ_PREVIOUS,
        shards=(
            ("UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf", 16161538144),
            ("UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf", 11520258240),
        ),
        drafter=DRAFTER_QWEN4,
    ),
    ModelChoice(
        key="qwen4-iq2xs",
        revision=QWEN4_REVISION,
        sha256="b8c795d710b3c5c52a2546948237c2816d2b968ac1555ff6e357e85b265fbbad",
        size_bytes=24520077600,
        name="Qwen 4 35B-A3B (IQ2_XS)",
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        filename="Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        size_gb=24.5,
        active_params="3B active (35B total MoE, top-8 of 256 experts + 1 shared)",
        architecture="qwen4exp",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=QWEN4_NOTES + " UD-IQ2_XS: the size for 16 and 24 GB Macs.",
        mmproj_filename="mmproj-Qwen4-35B-A3B-F16.gguf",
        mmproj_size_gb=0.9,
        mmproj_hf_filename="mmproj-F16.gguf",
        mmproj_previous=QWEN4_MMPROJ_PREVIOUS,
        shards=(
            ("UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf", 12999819360),
            ("UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf", 11520258240),
        ),
        # No separate drafter: since 2026-12-07 Unsloth's retrained MTP head is inside the quant, and
        # the 2 GB file added nothing over it (measured 2026-12-17 on the bundled server, 3 prompts,
        # greedy, 4 draft tokens: 223/298 drafts accepted with the built-in head vs 226/286 with the
        # file; all on the GPU 110/119/75 vs 137/108/70 tok/s for code/edit/prose, 64/57/63 without
        # drafting). On 16 and 24 GB Macs that is 2 GB less to download and to fit.
        drafter=None,
    ),
    ModelChoice(
        key="qwen38",
        revision="4af51b3542f775b0a8e4b310bfb3f17e01c306c9",
        sha256=QWEN38_Q4_SHA256,
        size_bytes=17659407264,
        name="Qwen 3.8 27B (Q4)",
        hf_repo="unsloth/Qwen3.8-27B-GGUF",
        filename="Qwen3.8-27B-UD-Q4_K_XL.gguf",
        size_gb=17.66,
        active_params="27B dense (hybrid attention + Mamba-2 SSM, 1 MTP layer)",
        architecture="qwen35",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes="Dense 27B — every parameter active each token (no MoE routing), so it's heavier per token than the 35B-A3B MoE but denser in capability. Hybrid attention + Mamba-2 SSM with a multi-token-prediction (MTP) layer; LocalCode uses its built-in MTP head when memory allows. UD-Q4_K_XL keeps attention/embedding above 4-bit. Needs ~32 GB unified memory to fit with context; comfortable on 48-64 GB Apple Silicon. Pair with the F16 mmproj for image input.",
        mmproj_filename="mmproj-Qwen3.8-27B-F16.gguf",
        mmproj_size_gb=0.9,
        mmproj_hf_filename="mmproj-F16.gguf",
    ),
    ModelChoice(
        key="qwen38-q8",
        sha256="af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377",
        size_bytes=31457991680,
        name="Qwen 3.8 27B (Q8)",
        hf_repo="unsloth/Qwen3.8-27B-GGUF",
        filename="Qwen3.8-27B-UD-Q8_K_XL.gguf",
        size_gb=31.5,
        active_params="27B dense (hybrid attention + Mamba-2 SSM, 1 MTP layer)",
        architecture="qwen35",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes="Same dense 27B as the Q4 entry, at much higher fidelity: UD-Q8_K_XL keeps attention/embedding above 8-bit while the bulk stays Q8, ~99% of BF16 quality. Same 27B dense compute per token, so decode speed is in the same class as the Q4 while quality is far higher. The high-RAM pick for this model — fits ~96 GB unified memory with context, comfortable on 128 GB Apple Silicon. Pair with the F16 mmproj for image input.",
        mmproj_filename="mmproj-Qwen3.8-27B-F16.gguf",
        mmproj_size_gb=0.9,
        mmproj_hf_filename="mmproj-F16.gguf",
    ),
    ModelChoice(
        key="nemochonk-nano",
        # Pinned: a re-upload under the same filename must be a visible change here.
        revision=NEMOCHONK_NANO_REVISION,
        # sha256 is the first shard (the header llama-server reads); every shard is size-checked.
        sha256="acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d",
        size_bytes=53382844864,
        name="NemoChonk Nano 95B-A7B (Q4)",
        hf_repo=NEMOCHONK_NANO_REPO,
        filename="NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
        size_gb=53.4,
        active_params="about 7B active (95B total MoE, top-10 of 512 experts + 1 shared)",
        architecture="nemochonk",
        reasoning_control="always",
        reasoning_budget_tokens=0,
        license="Mistral 5 Ecosystem Open-Weight License",
        humaneval_pass_at_1=None,
        notes=NEMOCHONK_NANO_NOTES + " UD-Q4_K_XL: Unsloth's Dynamic 4-bit quant.",
        mmproj_filename=NEMOCHONK_NANO_MMPROJ,
        mmproj_size_gb=NEMOCHONK_NANO_MMPROJ_GB,
        mmproj_hf_filename=NEMOCHONK_NANO_MMPROJ_HF,
        shards=(
            ("UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", 49524185280),
            ("UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf", 3858659584),
        ),
        drafter=DRAFTER_NEMOCHONK,
    ),
    ModelChoice(
        key="nemochonk-nano-q8",
        # Pinned: a re-upload under the same filename must be a visible change here.
        revision=NEMOCHONK_NANO_REVISION,
        # sha256 is the first shard (the header llama-server reads); every shard is size-checked.
        sha256="6ec65a7884ab65aa334d30bdfd8f918a779ee9d35745221f1950abf883701392",
        size_bytes=58024759744,
        name="NemoChonk Nano 95B-A7B (Q8)",
        hf_repo=NEMOCHONK_NANO_REPO,
        filename="NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf",
        size_gb=58.0,
        active_params="about 7B active (95B total MoE, top-10 of 512 experts + 1 shared)",
        architecture="nemochonk",
        reasoning_control="always",
        reasoning_budget_tokens=0,
        license="Mistral 5 Ecosystem Open-Weight License",
        humaneval_pass_at_1=None,
        notes=NEMOCHONK_NANO_NOTES + " UD-Q8_K_XL: Unsloth's largest quant.",
        mmproj_filename=NEMOCHONK_NANO_MMPROJ,
        mmproj_size_gb=NEMOCHONK_NANO_MMPROJ_GB,
        mmproj_hf_filename=NEMOCHONK_NANO_MMPROJ_HF,
        shards=(
            ("UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf", 49963182176),
            ("UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf", 8061577568),
        ),
        drafter=DRAFTER_NEMOCHONK,
    ),
    ModelChoice(
        key="kolibri",
        # Pinned: a community quant under a mutable `main`. A re-upload must be
        # a visible change here, never a silent swap under the same filename.
        revision="b08405e141706457126fa75b9f2f9e0729b30d0a",
        sha256="c2ac1301424441ef210b6de50ce25e8ccf69f86494df53d6ba52ed558456062e",
        size_bytes=47454113472,
        name="Kolibri 1 78B-A3B (Q4)",
        hf_repo="Hob-forge/Kolibri-1-GGUF",
        filename="Kolibri-1-Q4_K_M.gguf",
        size_gb=47.5,
        active_params="3.5B active (78B total MoE)",
        architecture="kolibri1",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=(
            "Aleph Alpha's open-weight English/German MoE — 78B total, ~3.5B "
            "active per token (top-6 of 384 experts plus one shared expert), "
            "sliding-window / full attention interleave, 256K native context. "
            "Upstream llama.cpp supports the kolibri1 architecture; this GGUF is a "
            "community quant, not an Aleph Alpha release, and loads through a "
            "small metadata-compatibility patch in the bundled server. Verified on every release: "
            "load, generation, tool calling, reasoning on/off, and exact recall "
            "at 60K tokens. Not benchmarked for coding quality. ~47.5 GB weights: "
            "needs 64 GB unified memory at minimum, comfortable on 96-128 GB. "
            "Text-only. Never auto-recommended."
        ),
        # Qwen-style template: <think> reasoning, Hermes <tool_call> JSON, and
        # the standard server switch silences reasoning (measured: 2 completion
        # tokens, empty reasoning channel). That is the default policy
        # ("chat_template"), the same one the Gemma 4 and Qwen entries use.
    ),
    ModelChoice(
        key="openjev",
        supports_systemone=True,
        # Pinned to the revision and digest that were verified live.
        revision="10840f375658dea7afc5ff4711127bca8218b560",
        sha256="38b512277edaeec6cd251d146bff6d97bc328fa9db19755401d6e9ab1ccbcba5",
        size_bytes=18973872288,
        name="OpenJev 27B (Q4, decision model)",
        hf_repo="ggml-org/OpenJev-GGUF",
        filename="OpenJev-Q4_K_M.gguf",
        size_gb=19.0,
        active_params="27B dense (Qwen 3.5 base, tuned for typed decisions)",
        architecture="qwen35",
        license="CC BY-NC 4.0 (non-commercial use only)",
        humaneval_pass_at_1=None,
        notes=(
            "A DECISION model, not a coding model. It answers typed questions "
            "about a state (text, JSON, a web page, a screenshot) with a choice, "
            "a yes/no probability or a score, in one forward pass per question, "
            "through the bundled server's /v1/systemone endpoint; `localcode api` "
            "prints the endpoint and key. It also answers on the chat endpoint, "
            "but it was tuned for decisions and is not benchmarked for coding. "
            "The weights are CC BY-NC 4.0: research and non-commercial use only. "
            "Needs ~32 GB unified memory. Pair with the mmproj for screenshot "
            "input. Never auto-recommended."
        ),
        mmproj_filename="mmproj-OpenJev-Q8_0.gguf",
        mmproj_size_gb=0.6,
        mmproj_hf_filename="mmproj-OpenJev-Q8_0.gguf",
    ),
    ModelChoice(
        key="flint-1.1",
        revision=FLINT_1_1_REVISION,
        sha256="22053cd4ac82aeb5b2cef4254e0d729635e0e9741796633788fbb9a06e577d59",
        size_bytes=25105479424,
        name="Flint 1.1 40B-A2.5B (Q4)",
        hf_repo="unsloth/flint-v1.1-GGUF",
        filename="flint-v1.1-UD-Q4_K_XL.gguf",
        size_gb=25.1,
        active_params="2.5B active (40B total MoE, top-6 of 256 experts + 1 shared)",
        architecture="flint",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=FLINT_1_1_NOTES + (
            " UD-Q4_K_XL keeps sensitive layers above 4-bit. ~25 GB weights: "
            "needs 48 GB unified memory, comfortable on 64 GB."
        ),
        # Same template as Flint: it reasons on every turn and has no off switch.
        reasoning_control="always",
        reasoning_budget_tokens=0,
    ),
    ModelChoice(
        key="flint-1.1-q8",
        revision=FLINT_1_1_REVISION,
        sha256="32f914d5bc3c8762f4fa4b4c3565042350365db79d51e9e523b6fb509ae6684b",
        size_bytes=42350360320,
        name="Flint 1.1 40B-A2.5B (Q8)",
        hf_repo="unsloth/flint-v1.1-GGUF",
        filename="flint-v1.1-Q8_0.gguf",
        size_gb=42.4,
        active_params="2.5B active (40B total MoE, top-6 of 256 experts + 1 shared)",
        architecture="flint",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=FLINT_1_1_NOTES + (
            " Near-lossless Q8_0, same decode-speed class as the Q4. ~42 GB "
            "weights: fits 64 GB Macs, comfortable on 96 GB and up."
        ),
        reasoning_control="always",
        reasoning_budget_tokens=0,
    ),
    ModelChoice(
        key="flint",
        revision="20468edfc38ab43d6914cc88b08cbecb05d0fc62",
        sha256="63c2ecc461ca545134b670c660e76fa20f47240f8d39b6510bfd21c4dd6e072f",
        size_bytes=25054688704,
        name="Flint 40B-A2.5B (Q4)",
        hf_repo="unsloth/flint-GGUF",
        filename="flint-UD-Q4_K_XL.gguf",
        size_gb=25.1,
        active_params="2.5B active (40B total MoE, top-6 of 256 experts + 1 shared)",
        architecture="flint",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=(
            "Recursive's coding-agent MoE (Oct 2026): 39.8B total, ~2.5B active "
            "per token, sliding-window / full attention interleave, 256K context. "
            "Trained for investigating codebases, fixing bugs and tool use. "
            "UD-Q4_K_XL keeps sensitive layers above 4-bit. ~25 GB weights: "
            "needs 48 GB unified memory, comfortable on 64 GB. Text-only. "
            "It reasons on every step and cannot be told not to, so agent "
            "tasks run slower than on Qwen 3.6, so it is not the default pick."
        ),
        # Flint reasons on every turn and has no off switch: with the server's
        # reasoning flags it still opens <think>, and the thought leaked into the
        # reply. "always" leaves the parser on so it lands in reasoning_content.
        reasoning_control="always",
        reasoning_budget_tokens=0,
    ),
    ModelChoice(
        key="flint-q8",
        revision="20468edfc38ab43d6914cc88b08cbecb05d0fc62",
        sha256="5df42b56859c7b5142228005d7d63c327ec9e34c99c72548016d805309a0d284",
        size_bytes=42301076928,
        name="Flint 40B-A2.5B (Q8)",
        hf_repo="unsloth/flint-GGUF",
        filename="flint-Q8_0.gguf",
        size_gb=42.3,
        active_params="2.5B active (40B total MoE, top-6 of 256 experts + 1 shared)",
        architecture="flint",
        license="Apache 2.0",
        humaneval_pass_at_1=None,
        notes=(
            "Same Flint MoE as the Q4 entry at near-lossless Q8_0. Same 2.5B "
            "active parameters, so decode speed stays in the same class. "
            "~42 GB weights: fits 64 GB Macs, comfortable on 96 GB and up. "
            "Text-only."
        ),
        reasoning_control="always",
        reasoning_budget_tokens=0,
    ),
    ModelChoice(
        key="deepseek-v4-flash",
        # Pinned: the Vision-Exp quants are re-exported now and then; a new
        # upload must be a visible change here. sha256 is the first shard
        # (the header llama-server reads); every shard is size-checked, and
        # size_bytes is the sum of the shards.
        revision=DEEPSEEK_V4_FLASH_REVISION,
        sha256="9b6a9671fc7edfca95cdf54b121f82c878c6bb75825c9f283beaa0ba1eacb6b6",
        size_bytes=96832555936,
        name="DeepSeek V4 Flash 284B-A13B (Q2)",
        hf_repo="unsloth/DeepSeek-V4-Flash-Vision-Exp-GGUF",
        filename="DeepSeek-V4-Flash-Vision-Exp-UD-Q2_K_XL-00001-of-00003.gguf",
        size_gb=96.8,
        active_params="13B active (284B total MoE, top-6 of 256 experts + 1 shared)",
        architecture="deepseek4",
        license="MIT",
        humaneval_pass_at_1=None,
        notes=DEEPSEEK_V4_FLASH_NOTES,
        mmproj_filename="mmproj-DeepSeek-V4-Flash-Vision-Exp-F16.gguf",
        mmproj_size_gb=0.93,
        mmproj_hf_filename="mmproj-F16.gguf",
        shards=(
            ("UD-Q2_K_XL/DeepSeek-V4-Flash-Vision-Exp-UD-Q2_K_XL-00001-of-00003.gguf", 5305248),
            ("UD-Q2_K_XL/DeepSeek-V4-Flash-Vision-Exp-UD-Q2_K_XL-00002-of-00003.gguf", 49437013568),
            ("UD-Q2_K_XL/DeepSeek-V4-Flash-Vision-Exp-UD-Q2_K_XL-00003-of-00003.gguf", 47390237120),
        ),
    ),
    ModelChoice(
        key="deepseek-v4.1-flash",
        # Pinned like V4 Flash: sha256 is the first shard; every shard is size-checked.
        revision=DEEPSEEK_V41_FLASH_REVISION,
        sha256="db57d7c49eae10aeb69c8b15ebfe103716b22e8bebe247de19456f3396f8c6e8",
        size_bytes=232979612925,
        name="DeepSeek V4.1 Flash 1214 (Q1)",
        hf_repo="unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
        filename="DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf",
        size_gb=233.0,
        active_params="MoE with a 196B-parameter Engram table",
        architecture="deepseek41",
        license="MIT",
        humaneval_pass_at_1=None,
        notes=DEEPSEEK_V41_FLASH_NOTES,
        mmproj_filename="mmproj-DeepSeek-V4.1-Flash-1214-F16.gguf",
        mmproj_size_gb=0.97,
        mmproj_hf_filename="mmproj-F16.gguf",
        shards=(
            ("UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf", 5782365),
            ("UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00002-of-00005.gguf", 49120285760),
            ("UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00003-of-00005.gguf", 48899707968),
            ("UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00004-of-00005.gguf", 24358546240),
            ("UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00005-of-00005.gguf", 110595290592),
        ),
    ),
]


def _forced_ram_gb() -> int | None:
    import os
    raw = os.environ.get("LOCALCODE_RAM_GB", "").strip()
    if not raw:
        return None
    try:
        return max(1, int(raw))
    except ValueError:
        return None


def _system_ram_gb() -> int:
    """Standalone RAM probe — mirrors LocalCodeRuntimeGateway._system_ram_gb so
    the picker doesn't need a runtime instance. Falls back to 16 on any failure
    (conservative — favors the lightweight model).

    LOCALCODE_RAM_GB makes the probe report that figure instead, so the evals
    can run the choices a 16 or 24 GB Mac would make on a larger machine. It
    is an eval knob, not a setting: every RAM-derived choice (quant fit,
    context ceiling, slots) follows it, so set it only on a machine that can
    actually hold what the smaller tier would pick."""
    forced = _forced_ram_gb()
    if forced is not None:
        return forced
    try:
        import platform, subprocess
        if platform.system() == "Darwin":
            mem_bytes = int(subprocess.run(
                ["/usr/sbin/sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=2,
            ).stdout.strip())
            return max(1, mem_bytes // (1024 ** 3))
        # Linux / others: read /proc/meminfo
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return max(1, kb // (1024 * 1024))
    except Exception:
        pass
    return 16


# Architectures we never AUTO-recommend (users can still pick them explicitly
# in the model picker). Every catalog architecture now loads on the bundled
# binaries with no runtime build or download, so cohere2_moe (North-Mini-Code)
# and muse_glimmer (Muse Glimmer) are recommendable like any other model.
#
# diffusion_gemma stays excluded on PRODUCT grounds, not technical ones: it is
# a research block-denoising model. It is served by the same bundled
# llama-server as everything else, but output arrives one 256-token block at a
# time (not token by token) and it reasons visibly every turn. It works, but
# it is not the coding-agent experience a first-run user should land on by
# default. Owner can override by emptying this set.
_NO_AUTO_RECOMMEND_ARCHS = {"diffusion_gemma", "kolibri1"}
# Entries excluded by key, for models that share an architecture with a
# recommended one: OpenJev is a qwen35 like Qwen 3.8, but it is a decision
# model and must never be a first-run coding default. Flint reasons on every
# step (no off switch) and timed out where Qwen 3.6 finished on the 48 GB tier.
# Qwen4, NemoChonk Nano and Muse Glimmer 1.5 are new: they become defaults only after the release eval measures them.
# DeepSeek V4 Flash is a 97 GB first download that leaves a 128 GB Mac about
# 30 GB for everything else, so it is a choice the user makes, never a default.
_NO_AUTO_RECOMMEND_KEYS = {"openjev", "flint", "flint-q8", "flint-1.1", "flint-1.1-q8",
                           "deepseek-v4-flash", "deepseek-v4.1-flash",
                           "inkling-2-mini", "inkling-2-mini-q8",
                           "qwen4", "qwen4-q2", "qwen4-iq2xs",
                           "nemochonk-nano", "nemochonk-nano-q8",
                           "muse-glimmer-1.5", "muse-glimmer-1.5-q8"}


def _auto_recommendable(c: "ModelChoice") -> bool:
    return c.architecture not in _NO_AUTO_RECOMMEND_ARCHS and c.key not in _NO_AUTO_RECOMMEND_KEYS

# Capability order for auto-recommend, best → worst for coding-agent use. This
# is deliberately NOT raw file size: the big MoEs measure ~95% HumanEval here
# (even at low bit) and must outrank the 12B dense, and a higher-bit quant of a
# family wins. A 12B-BF16 must never be recommended over a 26B/35B MoE just
# because its file happens to be larger.
_RECOMMEND_ORDER = [
    "qwen-q8",         # 35B-A3B MoE, near-lossless Q8
    "gemma-q8",        # 26B-A4B MoE, near-lossless Q8
    "qwen",            # 35B-A3B MoE Q2 — 94.7% HumanEval
    "gemma",           # 26B-A4B MoE Q3 — 95.1% HumanEval
    "gemma-q2",        # 26B-A4B MoE Q2 — 28/28 regression tasks on a 16 GB M4, 3x Qwen 3.8's speed
    "gemma-12b-bf16",  # 12B dense, full precision
    "gemma-12b",       # 12B dense Q4
]


def _capability_rank(choice) -> int:
    """Lower = more capable. Curated models first; any other production model
    sorts after them — so a newly-added quant is still recommendable, but never
    outranks a curated MoE."""
    order = {k: i for i, k in enumerate(_RECOMMEND_ORDER)}
    return order.get(choice.key, len(_RECOMMEND_ORDER) + 1)


def footprint_gb(weights_gb: float, spec) -> float:
    """Files loaded for one quant: weights plus the model's vendor drafter and
    vision projector. ``spec`` is a ModelChoice or ModelGroup. The picker's fit
    badge and every recommendation use this one number so they always agree."""
    draft = float(getattr(getattr(spec, "drafter", None), "size_gb", 0.0) or 0.0)
    vision = float(getattr(spec, "mmproj_size_gb", 0.0) or 0.0) if getattr(spec, "mmproj_filename", None) else 0.0
    return weights_gb + draft + vision


def _saved_repo_path(group, filename: str) -> str:
    """Where a quant sits in its repo when no listing says: what its download recorded, else the top."""
    if getattr(group, "community", False):
        from .hf_community import repo_path_for_file
        return repo_path_for_file(group.hf_repo, filename) or filename
    return filename


def drafter_for(group, filename: str, repo_path: str | None = None) -> "Drafter | None":
    """The vendor drafter that comes with this quant of ``group``: the curated entry's own when the
    catalog lists this exact file (None there means the quant drafts with the head inside it),
    for a community repo the draft head it ships beside that quant (``repo_path``, default the
    file name, is where the quant sits in the repo), otherwise the group's."""
    canonical = next((c for c in CHOICES if c.filename == filename and c.hf_repo == getattr(group, "hf_repo", None)), None)
    if canonical is None and getattr(group, "community", False) and getattr(group, "sidecars", ()):
        from .hf_community import draft_head_for
        return draft_head_for(group, repo_path or _saved_repo_path(group, filename)) or getattr(group, "drafter", None)
    return canonical.drafter if canonical is not None else getattr(group, "drafter", None)


# Speed a recommended model must reach on THIS chip (estimated plain decode,
# no drafter). Evidence: eval tasks decode 1159 tokens on average (p90 2408,
# p90 per step 202); at 15 tok/s that is ~80 s a task and ~13 s a long step.
# Sustained decode settles ~40% below a cool start (Qwen 3.8: 28 bench, ~15
# after minutes), so 15 estimated is ~9-10 in a long session, the usual
# floor for interactive use. Qwen 3.8 at 12-17 tok/s was judged too slow, and
# MoE expert-split models (17-50 tok/s) are never starred.
MIN_USABLE_DECODE_TOK_S = 15.0
# A long agent step (p90 of 350 eval tasks: ~4000 new prompt tokens, ~200
# output tokens). Used only to order models when none reaches the floor.
_STEP_PROMPT_TOKENS = 4000
_STEP_OUTPUT_TOKENS = 200


def _step_seconds(c: "ModelChoice", chip) -> float:
    """Estimated time for a long agent step: read the new prompt, then write."""
    dec = decode_tok_s(c.size_gb, c.name, chip.bandwidth_gbps) or 1e-9
    pre = prefill_tok_s(c.name, chip)
    return (_STEP_PROMPT_TOKENS / pre if pre else 0.0) + _STEP_OUTPUT_TOKENS / dec


# Unified-memory sizes Apple sells (GB), smallest first.
_APPLE_RAM_SIZES = (8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)


def _launch_fits(c: "ModelChoice", ram_gb: float) -> bool:
    """The launch LocalCode would make (localcode.placement.plan) keeps the model and its drafter
    whole on the GPU with room to spare. The image projector may run on the CPU: images still work."""
    from .placement import estimate_layout, plan
    draft = float(getattr(getattr(c, "drafter", None), "size_gb", 0.0) or 0.0)
    vision = float(c.mmproj_size_gb or 0.0) if c.mmproj_filename else 0.0
    p = plan(estimate_layout(c.filename, int(round(c.size_gb * 1e9))), ram_gb, c.filename,
             extras_gb=vision, drafter_gb=draft)
    return p.where == "gpu" and p.fit == "fits" and p.drafter


def best_fitting(choices, ram_gb: int | None = None, chip=None) -> ModelChoice | None:
    """Steps 1-3 of ``recommend`` over ``choices`` (for example only the models
    already on disk); None when none of them fits this Mac."""
    if ram_gb is None:
        ram_gb = _system_ram_gb()
    from .fit import comfortable
    fitting = [c for c in choices if _auto_recommendable(c) and _launch_fits(c, ram_gb)]
    # Prefer models that leave max(8 GB, 20% of RAM) free; fall back to any that fit.
    candidates = [c for c in fitting if comfortable(footprint_gb(c.size_gb, c), ram_gb, c.filename)] or fitting
    if not candidates:
        return None
    # Most capable first; tie-break toward the larger (better-quant) file.
    ranked = sorted(candidates, key=lambda c: (_capability_rank(c), -c.size_gb))
    if chip is None:
        from .chip import detect_chip
        chip = detect_chip(ram_gb)
    if not chip.generation:
        return ranked[0]
    for c in ranked:
        if (decode_tok_s(c.size_gb, c.name, chip.bandwidth_gbps) or 0) >= MIN_USABLE_DECODE_TOK_S:
            return c
    return min(ranked, key=lambda c: _step_seconds(c, chip))


def recommend(ram_gb: int | None = None, chip=None) -> ModelChoice:
    """Pick the best model for THIS Mac: capability-ranked, fast enough on
    its chip, never the research diffusion architecture, never a hardcoded
    default.

    1. RAM: the files plus the model's measured run-time memory must fit the
       GPU's working set (localcode.fit), preferring ones that leave room.
    2. Speed: among those, the most capable (``_RECOMMEND_ORDER``) whose
       estimated decode on this chip reaches MIN_USABLE_DECODE_TOK_S.
    3. If none does, the fastest of them for a long agent step (prompt
       reading plus writing), so a slow chip is not steered to a model that
       crawls. ``chip`` is a localcode.chip.Chip (default: this Mac's); a
       non-Apple machine skips step 2 and 3, the estimates are Apple-only.
    """
    best = best_fitting(CHOICES, ram_gb, chip)
    if best is not None:
        if ram_gb is None:
            ram_gb = _system_ram_gb()
        # More memory never means a less capable pick. The headroom preference can choose a smaller
        # model on a larger Mac (an 18 GB Mac has room to leave free around Gemma 4 12B, a 16 GB Mac
        # has none either way and gets the 26B); the smaller Mac's pick wins when it fits here too.
        smaller = [r for r in _APPLE_RAM_SIZES if r < ram_gb]
        if smaller:
            lower = recommend(smaller[-1], chip)
            if _capability_rank(lower) < _capability_rank(best) and _launch_fits(lower, ram_gb):
                return lower
        return best
    # Nothing fits the budget — smallest production-ready model so the user still
    # gets something runnable rather than an impossible recommendation.
    prod = [c for c in CHOICES if _auto_recommendable(c)]
    return min(prod or CHOICES, key=lambda c: c.size_gb)


def by_key(key: str) -> ModelChoice | None:
    for c in CHOICES:
        if c.key == key:
            return c
    return None


# A key whose file was replaced by another quant: the file an older install has under that key.
# `localcode --model qwen4-q2` still opens it when the new one is not on this Mac.
REPLACED_FILES: dict[str, str] = {"qwen4-q2": "Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf"}


def by_filename(filename: str) -> ModelChoice | None:
    # An explicit source outranks a filename guess, even after a cached
    # catalog lookup before download. Never inherit a base model's sidecars.
    community = _registered_group(filename)
    if community is not None:
        return _choice_with_cached_size(community, filename)
    for c in CHOICES:
        if c.filename == filename:
            return c
    return _minted_for_filename(filename)


@lru_cache(maxsize=64)
def _minted_for_filename(filename: str) -> ModelChoice | None:
    g = _catalog_group_for_filename(filename)
    if g is None:
        return None
    return _choice_with_cached_size(g, filename)


def _choice_with_cached_size(g, filename: str) -> ModelChoice:
    # Fill the real size from the picker's 24h quant-listing cache when
    # available (cache-only — by_filename runs on the status bar's 2 s
    # tick, so NO network here). With a real size, completeness checks
    # treat partial downloads correctly.
    size_gb = 0.0
    shards: tuple = ()
    sha256 = ""
    try:
        from .hf_quants import _read_cache
        cached = _read_cache(g.hf_repo)
        if cached:
            for q in cached[0]:
                if q.filename == filename and not q.is_mmproj:
                    size_gb = q.size_gb
                    shards = q.shards
                    sha256 = q.sha256
                    break
    except Exception:
        size_gb = 0.0
    return choice_for_quant(g, filename, size_gb, shards, sha256 or None)


_LEGACY_STEMS = {"qwen4-35b-a3b-gsq-rco": "Qwen4-35B-A3B"}


def _catalog_group_for_filename(filename: str) -> ModelGroup | None:
    # A file copied between profiles may lack the original registry entry.
    # Require the complete model stem before the quant, never a shared prefix.
    from .hf_quants import _parse_label, display_alias
    label = _parse_label(filename)
    if not label:
        return None
    # A curated file whose name does not spell its repo belongs to that repo.
    curated = next((c for c in CHOICES if c.filename == filename), None)
    if curated is not None:
        group = next((g for g in MODEL_GROUPS if g.hf_repo == curated.hf_repo), None)
        if group is not None:
            return group
    base = display_alias(filename)
    stem = base.removesuffix("-" + label)
    if stem == base:
        return None
    # 0.6.0 shipped ISTA-DASLab's GSQ-RCO quants of Qwen 4; a Mac that downloaded one keeps a working
    # model under the Unsloth group (Unsloth quants only since then).
    stem = _LEGACY_STEMS.get(stem.casefold(), stem)
    return next((g for g in MODEL_GROUPS
                 if g.hf_repo.rsplit("/", 1)[-1].removesuffix("-GGUF").casefold() == stem.casefold()), None)


def group_for_filename(filename: str) -> ModelGroup | None:
    return _registered_group(filename) or _catalog_group_for_filename(filename)


def _registered_group(filename: str) -> ModelGroup | None:
    try:
        from .hf_community import group_for_filename as community_group
        return community_group(filename)
    except Exception:  # noqa: BLE001 - a broken registry must never break the catalog
        return None


def group_by_key(key: str) -> ModelGroup | None:
    """A catalog group by key, or a community repo (``hf:<owner>/<repo>``)."""
    g = next((g for g in MODEL_GROUPS if g.key == key), None)
    if g is not None or not key.startswith("hf:"):
        return g
    from .hf_community import group as community_group
    return community_group(key)


def current(config) -> ModelChoice | None:
    """Resolve the currently selected model from config."""
    model_path = (config.runtime.model or "").strip()
    if not model_path:
        return None
    name = Path(model_path).name
    return by_filename(name)


# ---------------------------------------------------------------------------
# Curated MODEL-GROUP layer (ADDITIVE — built on top of the catalog above).
#
# CHOICES is a hand-picked shortlist: one or two quants per model, chosen to
# fit common Macs. The browsing UI wants something richer — like HuggingFace's
# GGUF page, it lists EVERY quant a repo ships for a given model VERSION, each
# with its exact size and a fit badge for this Mac's unified memory.
#
# A ModelGroup describes one model VERSION (repo + family + arch + license +
# optional vision sidecar). The browser fetches the repo's quant list at
# runtime, then calls `choice_for_quant(group, filename, size_gb)` to mint a
# ModelChoice for whichever quant the user picks. That ModelChoice flows
# through the EXISTING download/runtime path unchanged — it carries the same
# hf_repo / architecture / license / mmproj fields the rest of the code reads.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelGroup:
    key: str               # short id for the group (e.g. "gemma-4-12b")
    display_name: str      # SPECIFIC version, e.g. "Gemma 4 12B" — never bare "gemma"
    maker: str             # Google / Alibaba / Cohere
    hf_repo: str           # HuggingFace repo that ships the quants
    family: str            # model family bucket (gemma4 / qwen / cohere)
    architecture: str      # llama.cpp arch enum, copied onto each ModelChoice
    license: str           # license tag, copied onto each ModelChoice
    notes: str             # honest caveats, copied onto each minted ModelChoice
    # Optional vision sidecar — mirrors ModelChoice's mmproj fields. None / 0
    # for text-only models. `mmproj_filename` is the unique LOCAL name (so two
    # families' mmprojs don't collide on disk); `mmproj_hf_filename` is what HF
    # calls it in the repo (commonly just "mmproj-F16.gguf").
    mmproj_filename: str | None = None
    mmproj_size_gb: float = 0.0
    mmproj_hf_filename: str | None = None
    mmproj_previous: tuple[str, ...] = ()
    mmproj_sha256: str | None = None   # from the repo listing (community repos)

    supports_systemone: bool = False
    # Vendor-trained speculative drafter, same file for every quant of the model.
    drafter: Drafter | None = None
    # Community repos (hf_community, Experimental features): downloads are pinned to the commit
    # seen when the repo was opened, and the picker labels the model as not verified.
    revision: str = "main"
    community: bool = False
    # Community repos only: every vision projector and draft head the repo ships, as
    # (repo path, bytes, sha256). Each quant takes its own (hf_community.mmproj_for_quant/draft_head_for).
    sidecars: tuple[tuple[str, int, str], ...] = ()
    # /models section: "official" (the maker's own release) or "community" (someone else's version
    # of it, verified here like any catalog model).
    section: str = "official"

    @property
    def supports_vision(self) -> bool:
        return self.mmproj_filename is not None


# Groups kept in the catalog (verified, loadable) but not offered in /models: the owner hid them for now. A hidden group
# still shows while it is the loaded model, so the picker never hides what is running.
# Flint is superseded by Flint 1.1 (same base and template, re-post-trained); an install that has it loaded keeps it.
HIDDEN_GROUP_KEYS: frozenset[str] = frozenset({"openjev", "flint"})

MODEL_GROUPS: list[ModelGroup] = [
    ModelGroup(
        key="gemma-4-26b-a4b",
        display_name="Gemma 4 26B-A4B",
        maker="Google",
        hf_repo="unsloth/gemma-4-26B-A4B-it-GGUF",
        family="gemma4",
        architecture="gemma4-iswa",
        license="Gemma (Google) — research + commercial w/ attribution",
        notes=(
            "Google's sparse MoE — ~3.8B active (top-8 of 128 experts). Native "
            "multimodal: pair any quant with the F16 mmproj for image input. "
            "Tool calling via Gemma 4 native format."
        ),
        mmproj_filename="mmproj-gemma-4-26B-A4B-F16.gguf",
        mmproj_size_gb=1.2,
        mmproj_hf_filename="mmproj-F16.gguf",
        drafter=DRAFTER_GEMMA_26B,
    ),
    ModelGroup(
        key="gemma-4-12b",
        display_name="Gemma 4 12B",
        maker="Google",
        hf_repo="unsloth/gemma-4-12b-it-GGUF",
        family="gemma4",
        architecture="gemma4-iswa",
        license="Apache 2.0",
        notes=(
            "Mid-sized dense Gemma 4 — sits between E4B and the 26B MoE. Native "
            "multimodal (vision + audio per Google's Gemma 4 announcement); pair "
            "any quant with the F16 mmproj for image input. Apache 2.0 licensed."
        ),
        mmproj_filename="mmproj-gemma-4-12b-F16.gguf",
        mmproj_size_gb=0.18,  # 175 MB on HF as of 2026-09 (repo re-exported the projector)
        mmproj_hf_filename="mmproj-F16.gguf",
        drafter=DRAFTER_GEMMA_12B,
    ),
    ModelGroup(
        key="diffusiongemma-26b-a4b",
        display_name="Gemma 4 Diffusion 26B-A4B",
        maker="Google",
        hf_repo="unsloth/diffusiongemma-26B-A4B-it-GGUF",
        family="gemma4",
        architecture="diffusion_gemma",
        license="Apache 2.0",
        notes=(
            "EXPERIMENTAL block-diffusion model — denoises whole 256-token "
            "blocks in parallel instead of decoding token-by-token. Served by "
            "the bundled llama-server like every other model (the fork hosts "
            "the denoiser from llama.cpp PR #24423 inside the server), so the "
            "model loads once and stays resident; output streams one block "
            "at a time rather than token by token. The repo ships "
            "plain quants only (Q4_K_M/Q5_K_M/Q6_K/Q8_0/BF16, no UD-* "
            "dynamic quants); Q4_K_M (~16.8 GB) is the recommended pick. "
            "Text-only."
        ),
        # Text-only: no vision sidecar.
    ),
    ModelGroup(
        key="qwen-4-35b-a3b",
        display_name="Qwen 4 35B-A3B",
        maker="Alibaba",
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        family="qwen",
        architecture="qwen4exp",
        license="Apache 2.0",
        notes=QWEN4_NOTES,
        mmproj_filename="mmproj-Qwen4-35B-A3B-F16.gguf",
        mmproj_size_gb=0.9,
        mmproj_hf_filename="mmproj-F16.gguf",
        mmproj_previous=QWEN4_MMPROJ_PREVIOUS,
        drafter=DRAFTER_QWEN4,
    ),
    ModelGroup(
        key="qwen-3.6-35b-a3b",
        display_name="Qwen 3.6 35B-A3B",
        maker="Alibaba",
        hf_repo="unsloth/Qwen3.6-35B-A3B-GGUF",
        family="qwen",
        architecture="qwen35moe",
        license="Apache 2.0",
        notes=(
            "Alibaba's sparse MoE — ~3.0B active (top-8 + 1 shared of 256 experts). "
            "Hybrid attn + Mamba-2 SSM, native 262K context. Native multimodal: "
            "pair any quant with the F16 mmproj for image input. Requires the "
            "multi-region mmap patch (llama-cpp-turboquant commit 3d66675b8)."
        ),
        mmproj_filename="mmproj-Qwen3.6-35B-A3B-F16.gguf",
        mmproj_size_gb=0.9,
        mmproj_hf_filename="mmproj-F16.gguf",
        drafter=DRAFTER_QWEN36,
    ),
    ModelGroup(
        key="qwen-3.8-27b",
        display_name="Qwen 3.8 27B",
        maker="Alibaba",
        hf_repo="unsloth/Qwen3.8-27B-GGUF",
        family="qwen",
        architecture="qwen35",
        license="Apache 2.0",
        notes=(
            "Alibaba's dense 27B — all params active per token (no MoE routing). "
            "Hybrid attention + Mamba-2 SSM. LocalCode uses the built-in MTP head "
            "when available and memory permits. Native multimodal: pair any quant with the F16 mmproj for "
            "image input. Tool calling via Qwen/Hermes format."
        ),
        mmproj_filename="mmproj-Qwen3.8-27B-F16.gguf",
        mmproj_size_gb=0.9,
        mmproj_hf_filename="mmproj-F16.gguf",
    ),
    ModelGroup(
        key="north-mini-code-1.0",
        display_name="North Mini Code 30B-A3B",
        maker="Cohere",
        hf_repo="unsloth/North-Mini-Code-1.0-GGUF",
        family="cohere",
        architecture="cohere2_moe",
        license="Apache 2.0",
        notes=(
            "Cohere Labs' code-specialized sparse MoE — 30B total / ~3B active. "
            "Its cohere2moe arch isn't in the TurboQuant server, so LocalCode "
            "builds a dedicated llama-server from llama.cpp PR #24260 on first "
            "use and serves it with stock flags. 256K context. Text-only."
        ),
    ),
    ModelGroup(
        key="inkling-2-mini",
        display_name="Inkling 2 Mini 26B-A5B",
        maker="Thinking Machines",
        hf_repo="unsloth/Inkling-2-Mini-GGUF",
        family="inkling",
        architecture="inkling2_loop",
        drafter=DRAFTER_INKLING,
        license="Apache 2.0",
        notes=INKLING2_MINI_NOTES,
        mmproj_filename="mmproj-Inkling-2-Mini-F16.gguf",
        mmproj_size_gb=0.64,
        mmproj_hf_filename="mmproj-F16.gguf",
    ),
    ModelGroup(
        key="muse-glimmer-1.5-30b",
        display_name="Muse Glimmer 1.5 30B",
        maker="Meta",
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        family="muse",
        architecture="muse_glimmer",
        license="Apache 2.0",
        notes=MUSE_GLIMMER_15_NOTES,
        mmproj_filename="mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        mmproj_size_gb=2.06,
        mmproj_hf_filename="mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        revision=MUSE_GLIMMER_15_REVISION,
        drafter=DRAFTER_MUSE_15,
    ),
    ModelGroup(
        key="muse-glimmer-30b",
        display_name="Muse Glimmer 30B",
        maker="Meta",
        hf_repo="unsloth/Muse-Glimmer-30B-GGUF",
        family="muse",
        architecture="muse_glimmer",
        license="Apache 2.0",
        notes=(
            "Meta's multimodal agentic model for local deployment (Meta "
            "Superintelligence Lab, Aug 2026): multi-step reasoning, tool use, "
            "failure recovery, native vision. Unsloth Dynamic quants. Its "
            "muse_glimmer arch isn't in the TurboQuant server — LocalCode builds a "
            "dedicated stock llama-server from llama.cpp PR #26841 on first use and "
            "serves it with stock flags + --jinja. Pair with the BF16 perception "
            "encoder for image input."
        ),
        # Q8_0 projector: half the BF16 one (2.05 vs 3.85 GB on disk and in memory) with the same answers on screenshot
        # questions (table value, URL, option labels; temperature 0). An existing BF16 projector is still used.
        mmproj_filename="mmproj-Muse-Glimmer-30B-Q8_0.gguf",
        mmproj_size_gb=2.05,
        mmproj_hf_filename="mmproj-Muse-Glimmer-30B-Q8_0.gguf",
        mmproj_previous=("mmproj-Muse-Glimmer-30B-BF16.gguf",),
        drafter=DRAFTER_MUSE,
    ),
    ModelGroup(
        key="nemochonk-nano",
        display_name="NemoChonk Nano 95B-A7B",
        maker="Mistral",
        hf_repo=NEMOCHONK_NANO_REPO,
        family="mistral",
        architecture="nemochonk",
        license="Mistral 5 Ecosystem Open-Weight License",
        notes=NEMOCHONK_NANO_NOTES,
        mmproj_filename=NEMOCHONK_NANO_MMPROJ,
        mmproj_size_gb=NEMOCHONK_NANO_MMPROJ_GB,
        mmproj_hf_filename=NEMOCHONK_NANO_MMPROJ_HF,
        revision=NEMOCHONK_NANO_REVISION,
        drafter=DRAFTER_NEMOCHONK,
    ),
    ModelGroup(
        key="kolibri-1",
        display_name="Kolibri 1 78B-A3B",
        maker="Aleph Alpha",
        hf_repo="Hob-forge/Kolibri-1-GGUF",
        family="kolibri",
        architecture="kolibri1",
        license="Apache 2.0",
        notes=(
            "Aleph Alpha's open-weight English/German sparse MoE — 78B total, "
            "~3.5B active. Runs on a patch carried by the bundled server, from a "
            "community quant. Qwen-style reasoning tags and Hermes tool calls. "
            "Text-only."
        ),
    ),
    # Before the Flint group: group_for_filename matches by repo-name prefix, and
    # "flint-v1.1-..." also starts with "flint".
    ModelGroup(
        key="flint-1.1",
        display_name="Flint 1.1 40B-A2.5B",
        maker="Recursive",
        hf_repo="unsloth/flint-v1.1-GGUF",
        family="flint",
        architecture="flint",
        license="Apache 2.0",
        notes=(
            "Recursive's coding-agent sparse MoE, Dec 2026 update: 40B total, "
            "~2.5B active. Same base as Flint, re-post-trained for agentic "
            "coding and tool use. 256K context, always reasons. Unsloth Dynamic "
            "quants. Text-only."
        ),
    ),
    ModelGroup(
        key="flint",
        display_name="Flint 40B-A2.5B",
        maker="Recursive",
        hf_repo="unsloth/flint-GGUF",
        family="flint",
        architecture="flint",
        license="Apache 2.0",
        notes=(
            "Recursive's coding-agent sparse MoE — 40B total, ~2.5B active. "
            "Sliding-window / full attention interleave, 256K context, "
            "reasoning and multi-turn tool use. Unsloth Dynamic quants. "
            "Text-only."
        ),
    ),
    ModelGroup(
        key="deepseek-v4-flash",
        display_name="DeepSeek V4 Flash 284B-A13B",
        maker="DeepSeek",
        hf_repo="unsloth/DeepSeek-V4-Flash-Vision-Exp-GGUF",
        family="deepseek",
        architecture="deepseek4",
        license="MIT",
        notes=DEEPSEEK_V4_FLASH_NOTES,
        mmproj_filename="mmproj-DeepSeek-V4-Flash-Vision-Exp-F16.gguf",
        mmproj_size_gb=0.93,
        mmproj_hf_filename="mmproj-F16.gguf",
    ),
    ModelGroup(
        key="deepseek-v4.1-flash",
        display_name="DeepSeek V4.1 Flash 1214",
        maker="DeepSeek",
        hf_repo="unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
        family="deepseek",
        architecture="deepseek41",
        license="MIT",
        notes=DEEPSEEK_V41_FLASH_NOTES,
        mmproj_filename="mmproj-DeepSeek-V4.1-Flash-1214-F16.gguf",
        mmproj_size_gb=0.97,
        mmproj_hf_filename="mmproj-F16.gguf",
    ),
    ModelGroup(
        key="openjev",
        supports_systemone=True,
        display_name="OpenJev 27B (decision model)",
        maker="OpenJev",
        hf_repo="ggml-org/OpenJev-GGUF",
        family="qwen",
        architecture="qwen35",
        license="CC BY-NC 4.0 (non-commercial use only)",
        notes=(
            "Decision model, not a coding model: typed choice / yes-no / score "
            "answers about text, web pages and screenshots through /v1/systemone. "
            "Q4_K_M, Q8_0 and BF16 quants. Non-commercial licence."
        ),
        mmproj_filename="mmproj-OpenJev-Q8_0.gguf",
        mmproj_size_gb=0.6,
        mmproj_hf_filename="mmproj-OpenJev-Q8_0.gguf",
    ),
]


def _quant_label(filename: str) -> str:
    """Derive a readable quant label from a GGUF filename.

    Strips the repo/model prefix and the `.gguf` suffix, leaving the quant
    descriptor, e.g.:
        "gemma-4-12b-it-UD-Q4_K_XL.gguf" -> "UD-Q4_K_XL"
        "Qwen3.6-35B-A3B-UD-IQ2_M.gguf"  -> "UD-IQ2_M"
        "gemma-4-12b-it-BF16.gguf"       -> "BF16"
    Falls back to the bare stem if no quant token is recognizable.
    """
    import re
    from .split_gguf import display_alias
    stem = display_alias(filename) if filename.lower().endswith(".gguf") else filename
    # Match a trailing quant descriptor: optional UD-/IQ/Q tier with K/_ parts,
    # or a plain precision tag like BF16 / F16 / F32.
    m = re.search(
        r"(?:^|[-_.])((?:UD-)?(?:I?Q\d+[A-Z0-9_]*(?:-mix)?|(?:MX|NV)FP4(?:_MOE)?|BF16|F16|F32))$",
        stem,
    )
    if m:
        return m.group(1)
    # Fallback: take the last hyphen-delimited chunk that looks quant-ish.
    tail = stem.rsplit("-", 1)[-1]
    return tail or stem


def _listed_revision(group: ModelGroup) -> str:
    """The commit a quant listing of ``group`` describes: a community repo's pinned commit, else the
    commit of `main` the listing was taken at ("main" when that was not recorded)."""
    if getattr(group, "community", False):
        return group.revision
    from .hf_quants import _cached_sha
    return _cached_sha(group.hf_repo) or "main"


def choice_for_quant(group: ModelGroup, filename: str, size_gb: float,
                     shards: tuple[tuple[str, int], ...] | list = (), sha256: str | None = None) -> ModelChoice:
    """Mint a ModelChoice for a specific quant of `group` so the EXISTING
    download/runtime path (download_model / get_model_path / launch) just
    works. Copies repo / arch / license / mmproj from the group; the quant's
    filename + size come from the (live-fetched) repo listing. ``sha256`` is the digest that
    listing records for the file: an unpinned download is checked against it.
    """
    label = _quant_label(filename)
    # Reasoning policy is a property of the MODEL, not the quant: copy it from
    # the group's canonical catalog entry so a browsed quant of Muse Glimmer is
    # still "always" and a browsed Qwen quant is still "server".
    canonical = next((c for c in CHOICES if c.hf_repo == group.hf_repo), None)
    # Pins (revision, sha256, exact size, shard list) belong to one FILE: take them from the curated
    # entry for this exact quant, whichever entry of the repo that is (gemma-12b-bf16, qwen-q8, ...).
    exact = next((c for c in CHOICES if c.hf_repo == group.hf_repo and c.filename == filename), None)
    if exact is not None and exact.shards:
        # The pinned shard sizes match the pinned revision; a `main` listing may have moved on.
        shards = exact.shards
    if exact is not None:
        # The pinned file's own size, not a listing of `main` (or the 0.0 callers pass when unknown).
        size_gb = round(exact.size_bytes / 1e9, 3) if exact.size_bytes else (size_gb or exact.size_gb)
        canonical = exact
    repo_path = str(shards[0][0]) if shards else _saved_repo_path(group, filename)
    mmproj = (group.mmproj_filename, group.mmproj_size_gb, group.mmproj_hf_filename, group.mmproj_previous,
              getattr(group, "mmproj_sha256", None))
    if getattr(group, "community", False) and getattr(group, "sidecars", ()):
        # The projector beside this quant, nearest in bits (llama.cpp's -hf rule); any other one of
        # the repo's projectors already on disk still serves.
        from .hf_community import mmproj_for_quant, other_mmprojs
        picked = mmproj_for_quant(group, repo_path)
        mmproj = ((picked[0], picked[2], picked[1], other_mmprojs(group, picked[0]), picked[3] or None) if picked
                  else (None, 0.0, None, (), None))
    return ModelChoice(
        key=f"{group.key}:{label}",
        # A size only the listing knows downloads from the commit that listing was taken at: a
        # community repo's pinned commit, else the commit of `main` the picker listed. The curated
        # pin is older than sizes uploaded since, which then could not be found (404).
        revision=exact.revision if exact else _listed_revision(group),
        # The listing's digest describes the revision that was listed.
        sha256=exact.sha256 if exact else (sha256 or None),
        size_bytes=exact.size_bytes if exact else None,
        name=f"{group.display_name} ({label})",
        hf_repo=group.hf_repo,
        filename=filename,
        size_gb=size_gb,
        active_params="",  # not known per-quant from the listing; group-level
        architecture=group.architecture,
        license=group.license,
        humaneval_pass_at_1=None,  # browsed quants are unmeasured on this stack
        notes=group.notes,
        mmproj_filename=mmproj[0],
        mmproj_size_gb=mmproj[1],
        mmproj_hf_filename=mmproj[2],
        mmproj_previous=mmproj[3],
        mmproj_sha256=mmproj[4],
        supports_systemone=group.supports_systemone,
        drafter=drafter_for(group, filename, repo_path),
        reasoning_control=canonical.reasoning_control if canonical else "chat_template",
        reasoning_budget_tokens=canonical.reasoning_budget_tokens if canonical else 8192,
        preserves_reasoning=canonical.preserves_reasoning if canonical else True,
        shards=tuple(shards),
    )


def _parse_total_active_b(name: str) -> tuple[float, float]:
    """(total_params_B, active_params_B) parsed from a model name.

    "Gemma 4 26B-A4B" -> (26, 4); "Qwen 3.6 35B-A3B" -> (35, 3);
    a dense "Gemma 4 12B" -> (12, 12). (0, 0) if no size is found.

    Handles optional decimal totals ("Qwen 3.6 35B-A3B" → total=35.0) and
    both hyphen and space separators between the total-B and A<n>B tokens.
    The active figure parsed here may differ slightly from the exact active
    count advertised per model (e.g. Gemma 26B-A4B has 3.8B actual active
    but the name encodes "4B"); callers rely on the ratio active/total for
    the bandwidth fraction, so small rounding in the name is acceptable.
    """
    import re
    # MoE pattern: "<total>B[-_ ]A<active>B" (e.g. "26B-A4B", "35B-A3B")
    m = re.search(r"(\d+(?:\.\d+)?)\s*B\s*[-_ ]?A(\d+(?:\.\d+)?)", name, re.I)
    if m:
        return float(m.group(1)), float(m.group(2))
    # Dense pattern: single "<n>B" (active == total)
    m = re.search(r"(\d+(?:\.\d+)?)\s*B", name, re.I)
    if m:
        v = float(m.group(1))
        return v, v
    return 0.0, 0.0


def decode_tok_s(size_gb: float, name: str, bandwidth_gbps: float) -> float | None:
    """Estimated plain decode speed (tokens/sec, no drafter) for a quant:

        seconds per token = bytes read per token / (bandwidth x fraction) + overhead

    Bytes read per token are the file size times active/total parameters (a
    MoE reads only its routed experts). The overhead is MoE routing and
    dispatch (~8 ms) or the dense compute floor (~4 ms). Constants and their
    calibration (34 Apple chip configurations plus this project's own runs)
    are in model_config. Ignores context length (long contexts read more KV)
    and drafting, whose gain depends on the text (1x on new prose, 3-4x on
    file rewrites), so this is the speed the user can count on.
    """
    if size_gb <= 0 or bandwidth_gbps <= 0:
        return None
    total, active = _parse_total_active_b(name)
    frac = (active / total) if (total > 0 and active > 0) else 1.0
    from .model_config import (
        DECODE_COMPUTE_OVERHEAD_DENSE_S,
        DECODE_COMPUTE_OVERHEAD_MOE_S,
        DECODE_MOE_ACTIVE_FRAC_THRESHOLD,
        DECODE_REALIZED_BW_FRACTION,
    )
    overhead = (DECODE_COMPUTE_OVERHEAD_MOE_S if frac < DECODE_MOE_ACTIVE_FRAC_THRESHOLD
                else DECODE_COMPUTE_OVERHEAD_DENSE_S)
    return 1.0 / (size_gb * frac / (bandwidth_gbps * DECODE_REALIZED_BW_FRACTION) + overhead)


def estimate_decode_tok_s(size_gb: float, name: str, bandwidth_gbps: float) -> int | None:
    """decode_tok_s rounded for display (to 10 above 100, to 5 above 20)."""
    tok_s = decode_tok_s(size_gb, name, bandwidth_gbps)
    if tok_s is None:
        return None
    if tok_s >= 100:
        return int(round(tok_s / 10) * 10)
    if tok_s >= 20:
        return int(round(tok_s / 5) * 5)
    return max(1, int(round(tok_s)))


def prefill_tok_s(name: str, chip) -> float | None:
    """Estimated prompt-reading speed (tokens/sec) on ``chip`` (a
    localcode.chip.Chip). Compute-bound, so it follows GPU cores and the
    generation's per-core rate, not bandwidth (see model_config). None when
    the chip or the model size is unknown."""
    import math
    from .chip import gpu_cores_or_min
    from .model_config import PREFILL_TOKS_PER_CORE_B
    total, active = _parse_total_active_b(name)
    cores = gpu_cores_or_min(chip)
    per_core = PREFILL_TOKS_PER_CORE_B.get(chip.generation)
    if not (total > 0 and active > 0 and cores and per_core):
        return None
    params_b = math.sqrt(total * active) if active < total else total
    return per_core * cores / params_b


def by_group(key: str) -> ModelGroup | None:
    for g in MODEL_GROUPS:
        if g.key == key:
            return g
    return None
