"""Print the llama-server command localcode itself would launch on THIS machine
for a given GGUF: context size from the RAM tier ladder, KV-cache compression,
flash-attn, batch sizes, checkpoints. Nothing hardcoded in the front ends.

    server_cmd.py <gguf> <port> [alias]   -> one argument per line
    server_cmd.py --ctx <gguf>             -> just the context size
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from localcode.config import load_config
from localcode.runtime import NGRAM_LENGTH_FLAGS, NGRAM_SIMPLE_MATCH, LocalCodeRuntimeGateway


def _gguf_template(path: Path) -> str:
    """The GGUF's chat template, "" when the file has none or cannot be read."""
    from localcode.gguf_header import GGUFError, read_header
    try:
        with path.open("rb") as stream:
            def fetch(start, end):
                stream.seek(start)
                return stream.read(end - start)
            return read_header(fetch, path.stat().st_size).chat_template or ""
    except (GGUFError, OSError):
        return ""


def _lowest_effort_kwargs(template: str) -> dict:
    """Template arguments for the least thinking, when the template has no way to turn it off.

    A template with an effort level but no `enable_thinking` and no "none" level always thinks
    (NemoChonk / Mistral 5, Muse Glimmer). Left alone it uses its own default, often the highest:
    Muse Glimmer 1.5 thought at "xhigh" with thinking off in LocalCode.
    """
    if "enable_thinking" in template or re.search(r"""['"]none['"]""", template):
        return {}
    names = [n for n in ("reasoning_effort", "reasoning_strength") if re.search(rf"\b{n}\b", template)]
    return dict.fromkeys(names, "low")


def _community_template(path: Path, *, thinking: bool) -> str | None:
    """Close an unconditional generation prefix without rewriting chat history."""
    template = _gguf_template(path)
    if "\0" in template or len(template.encode()) > 65536:
        return None
    # Left trimming after the role token turns e.g. "assistant\nOK" into
    # "assistantOK". Keep the separator even for a tool-only prior turn.
    fixed = re.sub(
        r"(<\|im_start\|>assistant\r?\n){%-(?=\s*if\s+message\.get\(['\"]content['\"]\))",
        r"\1{%", template)
    if not thinking and "enable_thinking" not in fixed:
        suffix = re.search(
            r"{%-?\s*if\s+add_generation_prompt\s*-?%}\s*<\|im_start\|>assistant\s*"
            r"<think>(?=\s*{%-?\s*endif\s*-?%}\s*\Z)", fixed)
        if suffix:
            fixed = fixed[:suffix.end()] + "\n\n</think>\n\n" + fixed[suffix.end():]
    return fixed if fixed != template else None


def server_command(gguf: str, port: int, alias: str | None = None) -> list[str]:
    cfg = load_config()
    g = LocalCodeRuntimeGateway(cfg.runtime)
    placement = launch_plan(gguf, g._system_ram_gb())
    validate_model_memory(gguf, g._system_ram_gb(), placement)
    g._offloaded_bytes = placement.cpu_bytes  # size defaults before applying explicit overrides
    cmd = g.llama_server_command(gguf, port)
    if placement.where == "gpu" and not getattr(placement, "drafter", True):
        cmd = _without_drafter(cmd)  # the model fits on the GPU only without its drafter
    if placement.where == "split":
        from localcode.placement import pool_profile, split_ubatch
        cmd = split_experts(cmd, placement.n_cpu_moe, split_ubatch(Path(gguf).name), placement.stream_gib,
                            pool_mib=getattr(placement, "pool_mib", 0), profile=pool_profile(Path(gguf).name))
    if "-ub" in cmd:
        g._launch_ubatch = min(int(cmd[cmd.index(flag) + 1]) for flag in ("-ub", "-b") if flag in cmd)
    validate_kv_cache_settings(cmd)
    # Validate AFTER stored tuning and environment overrides have rewritten flags.
    ram_gb = g._system_ram_gb()
    ceiling = g._target_num_ctx(model_path=gguf)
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
    idle = idle_unload_seconds(ram_gb)
    if idle > 0:
        # The server frees the model after this long with no request and loads it again, from the
        # page cache, on the next one (upstream --sleep-idle-seconds). A request in flight, on any
        # slot, keeps it awake; the prompt cache's disk tier is written before it frees memory.
        cmd += ["--sleep-idle-seconds", str(idle)]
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
    choice = None
    try:
        from localcode.models_catalog import by_filename
        choice = by_filename(Path(gguf).name)
        inkling = g._is_inkling_gguf(gguf)
        if inkling:
            control = "reasoning_effort"
        elif choice is not None and choice.architecture != "inkling2_loop":
            control = choice.reasoning_control or "server"
        # The capability registry has the last word. DiffusionGemma's catalog
        # entry carries the default policy, but the model has no thinking
        # toggle: with --reasoning off it ends generation at canvas position 0,
        # so short answers come back empty and long ones lose their first
        # words (found by the launcher-driven model gate, 2026-10-04).
        from localcode.reasoning_capabilities import ReasoningControl, reasoning_capabilities
        capabilities = reasoning_capabilities(Path(gguf).name)
        if not inkling and capabilities.control is ReasoningControl.NONE:
            control = "none"
        if not inkling and capabilities.family == "diffusion":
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
    from localcode.thinking import thinking_mode_on
    lowest = _lowest_effort_kwargs(_gguf_template(Path(gguf))) if control not in ("none", "reasoning_effort") else {}
    if lowest:
        control = "effort_low"
    if control in ("server", "chat_template") and not thinking_mode_on(mode):
        cmd += ["--reasoning", "off", "--reasoning-budget", "0"]
    from localcode.hf_community import repo_for_file
    custom = choice is None or repo_for_file(Path(gguf).name)
    if custom and control in ("server", "chat_template") and not {"--chat-template", "--chat-template-file"}.intersection(cmd):
        template = _community_template(Path(gguf), thinking=thinking_mode_on(mode))
        if template:
            cmd += ["--chat-template", template]
    if control == "effort_low":
        # `--reasoning off --reasoning-budget 0` left NemoChonk at high effort with its thought cut at
        # zero tokens, so the thought leaked into the reply and looped ("written, authored, oriented,
        # ..."). Thinking off asks for "low"; the parser stays on so the short thought goes to
        # reasoning_content.
        if not thinking_mode_on(mode):
            cmd += ["--chat-template-kwargs", json.dumps(lowest, separators=(",", ":"))]
        cmd += ["--reasoning-format", "auto"]
    cmd += vendor_sampler_flags(g, gguf, control, thinking=thinking_mode_on(mode))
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
        if not thinking_mode_on(mode):
            cmd += ["--chat-template-kwargs", '{"reasoning_effort":"none"}']
            cmd += ["--chat-template-file", str(Path(__file__).parent / "templates" / "inkling2-thinking-off.jinja")]
            # Do not ban its thought marker to stop the short thought it may still open: Inkling
            # thinks a line before every tool call, and with the marker banned it announced the call
            # in text and stopped without making it (release gate, 2026-12-14).
        cmd += ["--reasoning-format", "auto"]
    # Vision: same rule as classic localcode (runtime.py) — pass --mmproj when the
    # catalog says this model ships a projector and the sidecar is on disk.
    mm = mmproj_for(gguf)
    if mm is not None and "--mmproj" not in cmd:
        cmd += ["--mmproj", str(mm)]
    if "--mmproj" in cmd and getattr(placement, "projector_cpu", False) and "--no-mmproj-offload" not in cmd:
        cmd.append("--no-mmproj-offload")   # the model and drafter fit the GPU only without it (placement.plan)
    if "--mmproj" in cmd:
        # The server switches both off for any launch with a projector (runtime.kv_shift_supported).
        if "--cache-reuse" in cmd:
            i = cmd.index("--cache-reuse")
            del cmd[i:i + 2]
        if "--context-shift" in cmd:
            cmd.remove("--context-shift")
    # Budget every weight file actually passed to the server, including an
    # explicit user drafter. A 2048-token floor must not override lack of RAM.
    loaded_paths = set()
    for flag in ("--mmproj", "--model-draft"):
        if flag in cmd:
            loaded_paths.add(Path(cmd[cmd.index(flag) + 1]))
    # Tables read from disk on demand never load, and experts left on the CPU page in from the file.
    from localcode.placement import layout_for_file
    model_layout = layout_for_file(Path(gguf))
    loaded_weights = _weight_bytes(loaded_paths)
    if model_layout is not None:
        loaded_weights += model_layout.resident
    elif Path(gguf).is_file():
        loaded_weights += _weight_bytes({Path(gguf)})
    loaded_weights -= placement.cpu_bytes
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
        if placement.where == "gpu" and getattr(placement, "drafter", True):
            from localcode import qwen38_head
            if Path(gguf).name == qwen38_head.TARGET:
                from localcode.fit import fit as weight_fit
                # The fit rule already budgets MTP KV. Check both its Metal limit
                # and the actual launch context before adding the head weights.
                files_gb = (loaded_weights + qwen38_head.HEAD_SIZE) / 1e9
                if weight_fit(files_gb, ram_gb, Path(gguf).name) == "fits":
                    spare = total - reserve - loaded_weights - g._kv_fixed_bytes(gguf) - int(bpt * int(cmd[ctx_index]))
                    qwen38_head.attach(cmd, Path(gguf), cfg.runtime, g._gguf_kv_meta(gguf) or {}, spare)
    if "--ctx-checkpoints" in cmd:
        g._apply_checkpoints(cmd, gguf)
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


def idle_unload_seconds(ram_gb: float) -> int:
    """Seconds without a request before the model's memory is freed, or 0 to keep it loaded.
    Only on small Macs (model_config.IDLE_UNLOAD_MAX_RAM_GB), where a loaded model holds most of
    the memory other apps need; a larger Mac keeps it loaded, so a reply never waits for a reload."""
    from localcode.model_config import IDLE_UNLOAD_MAX_RAM_GB, IDLE_UNLOAD_SECONDS
    return IDLE_UNLOAD_SECONDS if 0 < ram_gb <= IDLE_UNLOAD_MAX_RAM_GB else 0


def vendor_sampler_flags(g, gguf: str, control: str, *, thinking: bool) -> list[str]:
    """The vendor's sampler for the mode the server runs in, as server defaults.

    The UI sends no sampling fields, so llama-server falls back to the GGUF's
    general.sampling.* keys. Unsloth's Qwen files carry Qwen's THINKING values
    (temp 1.0, top_p 0.95), while thinking is off by default; Qwen's documented
    non-thinking sampler is temp 0.7, top_p 0.8, presence_penalty 1.5. The values
    come from the runtime's table, the one source of truth for both front ends.
    Only families whose table entry is the vendor's own are set; any other model
    keeps the defaults it ships with.
    """
    from localcode.model_families import ModelFamily, infer_family_from_profile
    name = Path(gguf).name.lower()
    family = infer_family_from_profile(name)
    # Name check too: other models (Muse Glimmer, Inkling, DiffusionGemma) map
    # to the Gemma family for their templates but are not Google's Gemma 4.
    if not ((family is ModelFamily.QWEN and name.startswith("qwen"))
            or (family is ModelFamily.GEMMA4 and name.startswith("gemma-4"))):
        return []
    # A model that cannot switch thinking off runs in its thinking mode.
    s = g._sampler_params(family, thinking=thinking or control not in ("server", "chat_template"))
    return ["--temp", str(s["temperature"]), "--top-p", str(s["top_p"]), "--top-k", str(s["top_k"]),
            "--min-p", str(s["min_p"]), "--presence-penalty", str(s["presence_penalty"]),
            "--repeat-penalty", str(s["repeat_penalty"])]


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
    if choice is None:
        # A model file found on this Mac (no catalog entry, no community download): the projector
        # that obviously belongs to it, beside it, gives it vision.
        try:
            from localcode.local_models import projector_for
            return projector_for(Path(gguf))
        except Exception:  # noqa: BLE001
            return None
    if not getattr(choice, "supports_vision", False):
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


def _drafter_file(gguf: str) -> Path | None:
    from localcode.models_catalog import installed_drafter_path
    return installed_drafter_path(getattr(catalog_choice(gguf), "drafter", None))


def _weight_bytes(paths) -> int:
    from localcode.split_gguf import shard_paths
    files = {q.resolve() for path in paths for q in shard_paths(path) if q.is_file()}
    return sum(q.stat().st_size for q in files)


def launch_plan(gguf: str, ram_gb: float):
    """Where this model's weights go on this Mac (localcode.placement): all on the GPU, or the
    experts of some layers on the CPU. Unreadable headers keep today's behaviour (all on the GPU)."""
    from localcode.placement import Plan, layout_for_file, plan
    layout = layout_for_file(Path(gguf))
    if layout is None:
        return Plan("gpu", fit="fits")
    projector = mmproj_for(gguf)
    drafter = _drafter_file(gguf)
    return plan(layout, ram_gb, Path(gguf).name,
                extras_gb=_weight_bytes({projector}) / 1e9 if projector else 0.0,
                drafter_gb=_weight_bytes({drafter}) / 1e9 if drafter else 0.0)


# Flags that turn on speculative drafting. With experts on the CPU every drafted token makes the CPU
# run more experts: the Qwen 4 MTP drafter took that setup from 51 to 26-33 tok/s (localcode.placement).
_DRAFT_FLAGS = ("--model-draft", "--spec-type", "--spec-draft-n-max", "--lookup-cache-dynamic",
                NGRAM_SIMPLE_MATCH, *NGRAM_LENGTH_FLAGS.values())


def _without_drafter(cmd: list[str]) -> list[str]:
    """``cmd`` with every drafting flag and its value removed."""
    out: list[str] = []
    skip = False
    for arg in cmd:
        if skip:
            skip = False
            continue
        if arg in _DRAFT_FLAGS:
            skip = True
            continue
        out.append(arg)
    return out


def split_experts(cmd: list[str], n_cpu_moe: int, ubatch: int | None = None, stream_gib: int = 0, *,
                  pool_mib: int = 0, profile: Path | None = None) -> list[str]:
    """Keep the experts of the first ``n_cpu_moe`` layers on the CPU, memory-mapped from the file
    (``--no-repack``: a repacked copy is ordinary memory macOS can only swap), and leave drafting out.
    ``ubatch``: the prompt batch for this family while split (localcode.placement.SPLIT_UBATCH).
    ``pool_mib`` with ``profile``: instead stream every expert into a permanent + dynamic GPU pool this
    size, the profile's most used experts loaded at start, read past the page cache (patch 0042).
    ``stream_gib``: instead stream every expert from the SSD into a GPU cache this size, read past
    the page cache (``--moe-stream-direct``: 79 vs 102 tok/s prompt on DeepSeek V4.1, 2026-12-15)."""
    out = _without_drafter(cmd)
    if ubatch:
        for flag in ("-b", "-ub"):
            if flag in out:
                i = out.index(flag)
                out[i + 1] = str(max(ubatch, int(out[i + 1])) if flag == "-b" else ubatch)
            else:
                out += [flag, str(ubatch)]
    if pool_mib and profile is not None:
        return out + ["--moe-stream-cache", f"{pool_mib}M", "--moe-stream-hot", str(profile), "--moe-stream-direct"]
    if stream_gib:
        return out + ["--moe-stream-cache", str(stream_gib), "--moe-stream-direct"]
    return out + ["--n-cpu-moe", str(n_cpu_moe), "--no-repack"]


def validate_model_memory(gguf: str, ram_gb: float, placement=None) -> None:
    """Reject definite over-capacity loads; passing is not a fit guarantee.

    Include installed projector/drafter weights and OS reserve. Actual KV and
    Metal workspace peaks are measured by the local hardware gate. Tables read
    from disk on demand are not counted; with experts on the CPU, neither are
    those experts nor the drafter (left out of that setup).
    """
    from localcode.placement import layout_for_file
    if placement is not None and placement.where == "too_big":
        raise ValueError(f"Insufficient RAM for this model on a {ram_gb:g} GiB Mac. "
                         "Choose a smaller quantization in /models.")
    paths = set()
    projector = mmproj_for(gguf)
    if projector:
        paths.add(projector)
    split = placement is not None and placement.where == "split"
    drafter = _drafter_file(gguf)
    if drafter and not split and getattr(placement, "drafter", True):
        paths.add(drafter)
    weights = _weight_bytes(paths)
    layout = layout_for_file(Path(gguf))
    if layout is not None:
        weights += layout.resident - (placement.cpu_bytes if split else 0)
    else:
        weights += _weight_bytes({Path(gguf)})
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
