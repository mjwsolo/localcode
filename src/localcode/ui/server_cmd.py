"""Print the llama-server command localcode itself would launch on THIS machine
for a given GGUF: context size from the RAM tier ladder, KV-cache compression,
flash-attn, batch sizes, checkpoints. Nothing hardcoded in the front ends.

    server_cmd.py <gguf> <port> [alias]   -> one argument per line
    server_cmd.py --ctx <gguf>             -> just the context size
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from localcode.config import load_config
from localcode.runtime import LocalCodeRuntimeGateway


def server_command(gguf: str, port: int, alias: str | None = None) -> list[str]:
    cfg = load_config()
    g = LocalCodeRuntimeGateway(cfg.runtime)
    validate_model_memory(gguf, g._system_ram_gb())
    cmd = g.llama_server_command(gguf, port)
    validate_kv_cache_settings(cmd)
    # Validate AFTER stored tuning and environment overrides have rewritten flags.
    ram_gb = g._system_ram_gb()
    ceiling = min(g._ram_ctx_ceiling(ram_gb), g._kv_aware_ctx_ceiling(gguf, ram_gb), g._model_max_ctx(gguf))
    if g._is_cohere_gguf(gguf):
        ceiling = min(ceiling, g._cohere_ctx_ceiling(ram_gb))
    try:
        requested_ctx = int(cmd[cmd.index("--ctx-size") + 1])
    except (ValueError, IndexError) as exc:
        raise ValueError("Invalid model context setting; choose a smaller context or clear the tuning override.") from exc
    if requested_ctx <= 0:
        raise ValueError("Model context must be a positive token count.")
    # Old presets/tuning should recover automatically on the current machine.
    # Weight-fit validation still refuses models that cannot leave OS headroom.
    cmd[cmd.index("--ctx-size") + 1] = str(min(requested_ctx, ceiling))
    # A setting below the usable minimum (an old config value, the "smallest" preset, a saved tuning
    # profile, an override) is not a choice anyone can work with: the instructions and tools alone
    # overflow it. Use this Mac's own sizing instead; the memory fit below still caps it.
    from localcode.model_config import MIN_USABLE_CTX
    if requested_ctx < MIN_USABLE_CTX <= ceiling:
        cmd[cmd.index("--ctx-size") + 1] = str(ceiling)
    cmd[1:1] = ["--host", "127.0.0.1"]
    # Any web page can reach a localhost port; the key makes the model and its
    # /slots (which can hold prompt text) unusable without the session secret.
    from localcode.ui.auth import server_key
    if server_key():
        cmd += ["--api-key", server_key()]
    if alias:
        cmd += ["--alias", alias]
    # Hidden thinking is a SERVER property, one switch for every front end and
    # every model. Per-wire hacks (chat_template_kwargs, reasoning effort
    # "none", --chat-template-kwargs) silently failed on Muse Glimmer; the
    # server flags worked on every wire. localcode's default is off.
    # Per-model policy from the catalog (models_catalog.ModelChoice.reasoning_control):
    #   "server" / "chat_template" -> the flags below silence it (gemma 4, Qwen 3.x)
    #   "always"                    -> no off switch exists (Muse Glimmer); don't send flags
    #   "reasoning_effort"          -> the template's own effort switch (Inkling 2)
    #   "none"                      -> no reasoning channel at all
    control = "server"
    try:
        from localcode.models_catalog import by_filename
        choice = by_filename(Path(gguf).name)
        if choice is not None:
            control = choice.reasoning_control or "server"
        # The capability registry has the last word. DiffusionGemma's catalog
        # entry carries the default policy, but the model has no thinking
        # toggle: with --reasoning off it ends generation at canvas position 0,
        # so short answers come back empty and long ones lose their first
        # words (found by the launcher-driven model gate, 2026-10-04).
        from localcode.reasoning_capabilities import ReasoningControl, reasoning_capabilities
        capabilities = reasoning_capabilities(Path(gguf).name)
        if capabilities.control is ReasoningControl.NONE:
            control = "none"
        if capabilities.family == "diffusion":
            # The model always opens a `<|channel>thought` block itself and
            # cannot be told not to (see above). With the parser off that
            # block leaked into every reply as literal `<|channel>thought ...`
            # text; with it on, the thought goes to reasoning_content and the
            # answer after `<channel|>` is the content, like every other model.
            # A reply cut off by max_tokens before `<channel|>` has no content
            # either way: the model had not answered yet.
            cmd += ["--reasoning-format", "auto"]
    except Exception:  # noqa: BLE001, S110
        pass
    mode = os.environ.get("LOCALCODE_INTERNAL_THINKING_MODE") or cfg.runtime.internal_thinking_mode or "off"
    if control in ("server", "chat_template") and str(mode).strip().lower() != "on":
        cmd += ["--reasoning", "off", "--reasoning-budget", "0"]
    if control == "reasoning_effort":
        # The template reads its own `reasoning_effort` (Inkling 2: "none" to
        # "max", default "high") and ignores enable_thinking, so `--reasoning
        # off` left it thinking at high effort with the thought printed as the
        # reply. Off = effort "none" as the server default. The parser stays on,
        # so a thought the model still opens goes to reasoning_content.
        # Effort "none" alone still let it think at length (a coding prompt
        # spent 850 tokens, sometimes the whole budget, before answering).
        # Its template has no generation prompt: the model writes the turn
        # header and picks thought, text or a tool itself. The packaged copy
        # of that template (identical to the GGUF's, plus one block) opens the
        # turn with an empty thought when effort is "none", so the model goes
        # straight to the answer or the tool call. Measured fixes that failed:
        # --reasoning-budget 0 looped on images, a logit ban on the thought
        # token broke tool calls.
        if str(mode).strip().lower() != "on":
            cmd += ["--chat-template-kwargs", '{"reasoning_effort":"none"}']
            cmd += ["--chat-template-file", str(Path(__file__).parent / "templates" / "inkling2-thinking-off.jinja")]
            # The model still opened a second thought after that empty one (about 700
            # characters on a math prompt, as much as at "max"). Each part of its reply
            # is its own message that starts by naming its kind, so banning the thought
            # marker leaves text and tool calls alone (measured 2026-12-13: no thought,
            # tool calls intact; a thinking budget of 0 instead looped until cut off).
            # A thinking level lifts the ban: its request sends logit_bias [], which
            # replaces this default.
            from localcode.gguf_header import token_id
            marker = token_id(gguf, "<|content_thinking|>")
            if marker is not None:
                cmd += ["--logit-bias", f"{marker}-inf"]
        cmd += ["--reasoning-format", "auto"]
    # Vision: same rule as classic localcode (runtime.py) — pass --mmproj when the
    # catalog says this model ships a projector and the sidecar is on disk.
    mm = mmproj_for(gguf)
    if mm is not None and "--mmproj" not in cmd:
        cmd += ["--mmproj", str(mm)]
    # Budget every weight file actually passed to the server, including an
    # explicit user drafter. A 2048-token floor must not override lack of RAM.
    loaded_paths = {Path(gguf)}
    for flag in ("--mmproj", "--model-draft"):
        if flag in cmd:
            loaded_paths.add(Path(cmd[cmd.index(flag) + 1]))
    loaded_weights = sum(p.stat().st_size for p in loaded_paths if p.is_file())
    bpt = g._kv_bytes_per_token(gguf)
    draft = cmd[cmd.index("--model-draft") + 1] if "--model-draft" in cmd else None
    spec = cmd[cmd.index("--spec-type") + 1].split(",")[0] if "--spec-type" in cmd else ""
    if draft or spec == "draft-mtp":
        draft_path = draft or gguf
        draft_meta = g._gguf_kv_meta(draft_path)
        if not draft_meta:
            raise ValueError("Cannot estimate draft-model memory from its GGUF header; disable drafting or select a supported drafter.")
        # Gemma assistant borrows target KV; ordinary/DFlash contexts own KV.
        if draft_meta.get("architecture") != "gemma4-assistant":
            draft_bpt = g._kv_bytes_per_token(draft_path, dtypes=("f16", "f16"))
            if spec == "draft-mtp":
                nextn = draft_meta.get("n_mtp_layers", 0)
                if nextn:
                    draft_bpt *= nextn / draft_meta["n_layers"]
                elif not draft:
                    draft_bpt = 0
            bpt = (bpt or 0) + (draft_bpt or 0)
    if bpt:
        total = ram_gb * 1024**3
        reserve = max(3 * 1024**3, int(total * 0.15))
        fit = int((total - loaded_weights - reserve - g._kv_fixed_bytes(gguf)) / bpt) // 2048 * 2048
        from localcode.model_config import MIN_USABLE_CTX
        # Below MIN_USABLE_CTX the system prompt, tools and one task do not fit,
        # so refuse and point at a smaller quant rather than start a session that
        # cannot work (an 18 GB Mac with a 14 GB quant got 2048 tokens).
        if fit < MIN_USABLE_CTX:
            raise ValueError("Insufficient RAM for model weights and minimum context; choose a smaller quantization in /models.")
        ctx_index = cmd.index("--ctx-size") + 1
        cmd[ctx_index] = str(min(int(cmd[ctx_index]), fit))
    # Prompt warm-up (ui/warmup.py) reads the first turn's token ids back out
    # of a slot save; the flag only enables the endpoint, nothing is written
    # until the supervisor asks.
    try:
        from localcode.ui import warmup
        if warmup.enabled():
            d = warmup.slot_save_dir()
            d.mkdir(parents=True, exist_ok=True)
            cmd += ["--slot-save-path", str(d)]
    except Exception:  # noqa: BLE001, S110
        pass
    # Last word on every launch, whatever set the size (presets, a saved tuning profile, the memory
    # fit, the RAM tier): below MIN_USABLE_CTX LocalCode's own instructions and tools do not fit, so
    # every message would compact and fail. Refuse with a way out instead of starting that session.
    from localcode.model_config import MIN_USABLE_CTX
    if int(cmd[cmd.index("--ctx-size") + 1]) < MIN_USABLE_CTX:
        raise ValueError("Insufficient RAM for model weights and minimum context; choose a smaller quantization in /models.")
    return cmd


def catalog_choice(gguf: str):
    """ModelChoice for a gguf: a curated entry, else one minted for a browsed quant."""
    try:
        from localcode.models_catalog import by_filename, choice_for_quant, group_for_filename
        name = Path(gguf).name
        choice = by_filename(name)
        if choice is not None:
            return choice
        g = group_for_filename(name)
        if g is not None:
            return choice_for_quant(g, name, 0.0)
    except Exception:  # noqa: BLE001, S110
        pass
    return None


def mmproj_for(gguf: str) -> Path | None:
    choice = catalog_choice(gguf)
    if choice is None or not getattr(choice, "supports_vision", False):
        return None
    current = getattr(choice, "mmproj_path", None)
    names = [choice.mmproj_filename or "", *getattr(choice, "mmproj_previous", ())]
    dirs = [Path(current).parent] if current else []
    dirs.append(Path(gguf).parent)
    for directory in dirs:
        for name in names:
            cand = directory / name if name else None
            if cand and cand.is_file():
                return cand
    return None


def context_size(gguf: str) -> int:
    cmd = server_command(gguf, 0)
    return int(cmd[cmd.index("--ctx-size") + 1])


def validate_kv_cache_settings(cmd: list[str]) -> None:
    """Reject unsupported Metal mixed caches before a backend assertion."""
    if "--flash-attn" not in cmd or cmd[cmd.index("--flash-attn") + 1] != "on":
        return
    def value(flag: str) -> str:
        return cmd[cmd.index(flag) + 1].lower() if flag in cmd else "f16"
    key, val = value("--cache-type-k"), value("--cache-type-v")
    mixed = {"q8_0", "turbo2", "turbo3", "turbo4"}
    if key != val and not (key in mixed and val in mixed):
        raise ValueError(
            f"Unsupported mixed KV caches: {key} keys / {val} values. "
            "Use matching cache types, or q8_0 keys with q8_0/TurboQuant values."
        )


def validate_model_memory(gguf: str, ram_gb: float) -> None:
    """Reject definite over-capacity loads; passing is not a fit guarantee.

    Include installed projector/drafter weights and OS reserve. Actual KV and
    Metal workspace peaks are measured by the local hardware gate.
    """
    paths = {Path(gguf)}
    projector = mmproj_for(gguf)
    if projector:
        paths.add(projector)
    choice = catalog_choice(gguf)
    drafter = getattr(choice, "drafter", None)
    if drafter:
        paths.add(Path(drafter.local_path))
    from localcode.split_gguf import shard_paths
    weights = sum(q.stat().st_size for p in paths for q in shard_paths(p) if q.is_file())
    total = int(ram_gb * 1024 ** 3)
    if total <= 0:
        raise ValueError("Could not determine RAM; run `localcode doctor` before loading a model.")
    reserve = max(3 * 1024 ** 3, int(total * 0.15))
    if weights and weights + reserve >= total:
        raise ValueError(
            f"Insufficient RAM: model weights require {weights / 1024**3:.1f} GiB "
            f"on this {ram_gb:g} GiB Mac before KV cache and Metal workspace. "
            "Choose a smaller model or quantization in /models; close other apps."
        )


if __name__ == "__main__":
    if sys.argv[1] == "--ctx":
        print(context_size(sys.argv[2]))
    else:
        gguf, port = sys.argv[1], int(sys.argv[2])
        alias = sys.argv[3] if len(sys.argv) > 3 else None
        print("\n".join(server_command(gguf, port, alias)))
