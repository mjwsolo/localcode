from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from .paths import chmod_quiet, own_state_dir, write_private
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

# Serializes config writes. The setup worker thread and the model
# picker can both call save_config concurrently; without this two
# interleaved write_text calls could leave a half-written TOML.
_SAVE_LOCK = threading.Lock()


DEFAULT_CONFIG = """[runtime]
provider = "llama_cpp"
base_url = "http://localhost:8081"
profile = "gemma4-26b-laptop"
model = "gemma26b-iq3"
mode = "fast"
execution_engine = "unified"
planner_model = ""
draft_model = ""
planner_enabled = false
planner_hints_enabled = false
adaptive_execution = false
escalation_enabled = false
low_overhead_mode = true
internal_thinking_mode = "off"
quant_preset = "balanced"
cache_policy = "adaptive"
rolling_window_messages = 24
llama_cpp_binary = ""
vision_enabled = false
temperature = 1.0
max_context_chars = 200000
request_timeout_seconds = 600
max_retries = 3
max_rounds = 0
thinking_budget_tokens = 0

# [search], [browser] and [voice] sections removed during T0.9 purge.

[ui]
show_debug = false
thinking_mode = "full"

[safety]
confirm_destructive = true
confirm_installs = true
show_diff_before_apply = true
jail_to_project = true
max_fix_retries = 3
max_replan_attempts = 2
auto_approve_agent = false

[logging]
enabled = true
log_prompts = true
log_responses = true
max_days = 30

[telemetry]
enabled = false
"""


def _toml_str(value: object) -> str:
    """Render a value as a quoted, escaped TOML basic string.

    save_config used to interpolate raw values into `"{value}"` — an API key
    (or any config string) containing a double quote or backslash produced a
    file the next launch's `tomllib.loads` could not parse, or worse, one
    where the tail of a value escaped into the document as live TOML. JSON
    string escaping is a strict subset of TOML basic-string escaping, so
    json.dumps is a correct encoder here.
    """
    import json as _json
    return _json.dumps(str(value if value is not None else ""), ensure_ascii=False)


@dataclass
class RuntimeConfig:
    provider: str = "llama_cpp"
    base_url: str = "http://localhost:8081"
    profile: str = "gemma4-26b-laptop"
    model: str = "gemma26b-iq3"
    mode: str = "fast"
    execution_engine: str = "unified"
    planner_model: str = ""
    draft_model: str = ""
    planner_enabled: bool = False
    planner_hints_enabled: bool = False
    adaptive_execution: bool = False
    escalation_enabled: bool = False
    low_overhead_mode: bool = True
    max_rounds: int = 0  # 0 = unlimited interactive loop; positive for batch/eval
    thinking_budget_tokens: int = 0  # 0 = catalog default; negative disables
    laptop_26b_runtime_mode: str = "turbo"
    internal_thinking_mode: str = "off"
    quant_preset: str = "balanced"
    cache_policy: str = "adaptive"
    rolling_window_messages: int = 24
    # 999 = every layer on the GPU (Metal). 0 = CPU mode. A fresh install must
    # run on Metal: with 0 the server also drops flash attention, which the
    # quantized KV cache requires, and fails to create a context at all.
    llama_cpp_gpu_layers: int = 999
    llama_cpp_threads: int = -1   # -1 = auto-detect from CPU cores at startup
    llama_cpp_batch_size: int = -1  # -1 = auto-detect from platform at startup
    # Speed optimizations
    llama_cpp_spec_type: str = ""         # "ngram-mod", "ngram-simple" — speculative decoding (1.5-2x)
    llama_cpp_draft_max: int = 64         # max draft tokens for an explicit spec_type / draft model
    llama_cpp_mtp_draft: int = 4          # draft tokens from the model's vendor-trained drafter (catalog Drafter or in-GGUF MTP head); 0 = off
    llama_cpp_expert_offload: bool = False # offload MoE experts to CPU (-ot exps=CPU)
    llama_cpp_draft_model: str = ""       # path to draft GGUF for speculative decoding
    llama_cpp_lookup_cache: bool = False   # prompt lookup decoding (2-4x on code edits)
    kv_cache_type_k: str = "q8_0"          # K cache type: q8_0, q4_0, f16, turbo3, turbo4 (turbo2 is V-only; as K it runs as q8_0)
    kv_cache_type_v: str = "q8_0"          # V cache type: q8_0 default; q4_0, f16, turbo2, turbo3, turbo4 available
    llama_cpp_cache_reuse: int = 256       # --cache-reuse N: reuse KV chunks across partial prefix matches (0 = off). Recovers prefix-cache hits after mid-context edits/compaction shift the tail; the stable system-prompt prefix is already reused automatically per slot.
    llama_cpp_binary: str = ""             # custom llama-server path (e.g. TurboQuant fork)
    model_dir: str = ""                    # directory where GGUFs download to (blank → ~/.local/share/localcode/models)
    # Vision toggle. Tracks whether the multimodal projector should be
    # loaded (--mmproj) alongside the text decoder. Persisted so turning
    # vision OFF just relaunches WITHOUT --mmproj (frees RAM) while KEEPING
    # the projector file on disk — re-enabling is instant, no re-download.
    vision_enabled: bool = False
    temperature: float = 1.0  # Unsloth's official Gemma 4 recommendation — prevents IQ3_S mode-collapse loops
    max_context_chars: int = 200000
    request_timeout_seconds: int = 600
    max_retries: int = 3


# SearchConfig removed — the Google/Brave/SerpAPI web-search path was dead
# (the agent's web_search tool uses DuckDuckGo directly) and its config keys
# did nothing.


# BrowserConfig / VoiceConfig removed during T0.9 — no UI path fed the
# underlying modules, the MCP browser server was unreachable, and the
# voice stack (whisper.cpp / kokoro / piper) had no active consumer.


@dataclass
class UIConfig:
    show_debug: bool = False
    thinking_mode: str = "full"
    sounds_enabled: bool = False  # afplay on turn-done + approval-needed


@dataclass
class SafetyConfig:
    confirm_destructive: bool = True
    confirm_installs: bool = True
    show_diff_before_apply: bool = True
    jail_to_project: bool = True
    max_fix_retries: int = 3
    max_replan_attempts: int = 2
    auto_approve_agent: bool = False  # auto-approve all tools in agent mode


@dataclass
class LoggingConfig:
    enabled: bool = True
    log_prompts: bool = True
    log_responses: bool = True
    max_days: int = 30


@dataclass
class TelemetryConfig:
    # Local telemetry (events.jsonl / turn traces) is OPT-IN. Nothing is
    # ever uploaded either way — this controls whether the local trace
    # files are written at all.
    enabled: bool = False


@dataclass
class AppConfig:
    runtime: RuntimeConfig
    ui: UIConfig
    safety: SafetyConfig = None  # type: ignore[assignment]
    logging: LoggingConfig = None  # type: ignore[assignment]
    telemetry: TelemetryConfig = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.safety is None:
            self.safety = SafetyConfig()
        if self.logging is None:
            self.logging = LoggingConfig()
        if self.telemetry is None:
            self.telemetry = TelemetryConfig()


def get_home_dir() -> Path:
    override = os.environ.get("LOCALCODE_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".localcode"


def ensure_home_dirs() -> Path:
    """Create `~/.localcode/` and its children, owner-only (0700).

    This tree holds `config.toml`, `history.db` (every prompt and response),
    saved sessions and the lexical index. None of it should be readable by other accounts on
    the machine, so both the root and each child are created 0700 and
    the root's mode is re-asserted on every call (cheap, and it repairs
    a directory created 0755 by an older version).
    """
    home = get_home_dir()
    home.mkdir(parents=True, exist_ok=True)
    chmod_quiet(home, 0o700)
    for child in ("logs", "sessions", "jobs", "skills", "plugins"):
        d = home / child
        d.mkdir(parents=True, exist_ok=True)
        chmod_quiet(d, 0o700)
    return home


def get_config_path() -> Path:
    return get_home_dir() / "config.toml"


def init_config_file() -> Path:
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        write_private(path, DEFAULT_CONFIG)
    else:
        chmod_quiet(path, 0o600)
    return path


_SECTIONS = ("runtime", "ui", "safety", "logging", "telemetry")


def _flatten(config: AppConfig) -> dict[tuple[str, str], object]:
    from dataclasses import fields
    out: dict[tuple[str, str], object] = {}
    for section in _SECTIONS:
        part = getattr(config, section)
        for f in fields(part):
            out[(section, f.name)] = getattr(part, f.name)
    return out


def _remember_layers(config: AppConfig) -> None:
    """Note what load_config handed out, so save_config can tell the caller's changes from the layers."""
    config.__dict__["_loaded_values"] = _flatten(config)


def _global_layer_with_changes(config: AppConfig) -> AppConfig:
    """The global file as it is on disk now, plus whatever the caller changed since load_config.

    A value the caller did not touch keeps the global file's value, so a project file's or a
    variable's value is never written into ~/.localcode/config.toml.
    """
    loaded = config.__dict__.get("_loaded_values")
    if loaded is None:
        return config   # built by hand (presets, tests): every value is the caller's
    out = load_global_config()
    for (section, name), value in _flatten(config).items():
        if (section, name) not in loaded or loaded[(section, name)] != value:
            setattr(getattr(out, section), name, value)
    return out


def save_config(config: AppConfig) -> Path:
    """Write the global settings file.

    Only the global layer is written: for a config from load_config, the values the caller changed
    over the file's current contents; nothing a project file or a LOCALCODE_* variable supplied.
    """
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # One lock from the read to the rename: two savers must not write over each other's change.
    with _SAVE_LOCK:
        _keep_unreadable(path)
        _write_config(path, config)
    return path


def _keep_unreadable(path: Path) -> None:
    """Copy a settings file that does not parse to config.toml.bad before it is replaced: one typo
    must not cost the user every setting in it."""
    try:
        raw = path.read_bytes()
    except OSError:
        return
    try:
        tomllib.loads(raw.decode())
    except ValueError:  # bad TOML, or not UTF-8
        write_private(path.with_name(path.name + ".bad"), raw.decode(errors="replace"))


def _write_config(path: Path, caller: AppConfig) -> None:
    config = _global_layer_with_changes(caller)
    content = (
        "[runtime]\n"
        f'provider = {_toml_str(config.runtime.provider)}\n'
        f'base_url = {_toml_str(config.runtime.base_url)}\n'
        f'profile = {_toml_str(config.runtime.profile)}\n'
        f'model = {_toml_str(config.runtime.model)}\n'
        f'mode = {_toml_str(config.runtime.mode)}\n'
        f'execution_engine = {_toml_str(config.runtime.execution_engine)}\n'
        f'planner_model = {_toml_str(config.runtime.planner_model)}\n'
        f'draft_model = {_toml_str(config.runtime.draft_model)}\n'
        f"planner_enabled = {'true' if config.runtime.planner_enabled else 'false'}\n"
        f"planner_hints_enabled = {'true' if config.runtime.planner_hints_enabled else 'false'}\n"
        f"adaptive_execution = {'true' if config.runtime.adaptive_execution else 'false'}\n"
        f"escalation_enabled = {'true' if config.runtime.escalation_enabled else 'false'}\n"
        f"low_overhead_mode = {'true' if config.runtime.low_overhead_mode else 'false'}\n"
        f"max_rounds = {config.runtime.max_rounds}\n"
        f"thinking_budget_tokens = {config.runtime.thinking_budget_tokens}\n"
        f'internal_thinking_mode = {_toml_str(config.runtime.internal_thinking_mode)}\n'
        f'quant_preset = {_toml_str(config.runtime.quant_preset)}\n'
        f'cache_policy = {_toml_str(config.runtime.cache_policy)}\n'
        f"rolling_window_messages = {config.runtime.rolling_window_messages}\n"
        f'llama_cpp_binary = {_toml_str(config.runtime.llama_cpp_binary)}\n'
        f'model_dir = {_toml_str(config.runtime.model_dir)}\n'
        f"vision_enabled = {'true' if config.runtime.vision_enabled else 'false'}\n"
        f"temperature = {config.runtime.temperature}\n"
        f"max_context_chars = {config.runtime.max_context_chars}\n"
        f"request_timeout_seconds = {config.runtime.request_timeout_seconds}\n"
        f"max_retries = {config.runtime.max_retries}\n\n"
        # [search] / [browser] / [voice] sections removed during T0.9 purge.
        "[ui]\n"
        f"show_debug = {'true' if config.ui.show_debug else 'false'}\n"
        f'thinking_mode = {_toml_str(config.ui.thinking_mode)}\n'
        f"sounds_enabled = {'true' if config.ui.sounds_enabled else 'false'}\n\n"
        "[safety]\n"
        f"confirm_destructive = {'true' if config.safety.confirm_destructive else 'false'}\n"
        f"confirm_installs = {'true' if config.safety.confirm_installs else 'false'}\n"
        f"show_diff_before_apply = {'true' if config.safety.show_diff_before_apply else 'false'}\n"
        f"jail_to_project = {'true' if config.safety.jail_to_project else 'false'}\n"
        f"max_fix_retries = {config.safety.max_fix_retries}\n"
        f"max_replan_attempts = {config.safety.max_replan_attempts}\n"
        f"auto_approve_agent = {'true' if config.safety.auto_approve_agent else 'false'}\n\n"
        "[logging]\n"
        f"enabled = {'true' if config.logging.enabled else 'false'}\n"
        f"log_prompts = {'true' if config.logging.log_prompts else 'false'}\n"
        f"log_responses = {'true' if config.logging.log_responses else 'false'}\n"
        f"max_days = {config.logging.max_days}\n\n"
        "[telemetry]\n"
        f"enabled = {'true' if config.telemetry.enabled else 'false'}\n"
    )
    # Atomic write: a reader (or a crash) must never observe a
    # half-written config. Write to a temp file in the same directory,
    # then os.replace (atomic rename on the same filesystem). The
    # caller holds _SAVE_LOCK, so savers' temp files don't race on it.
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    # config.toml can hold sensitive settings. Write the temp file 0600
    # BEFORE the rename so the final file is never world-readable, not even
    # for the instant between rename and chmod.
    write_private(tmp, content)
    os.replace(tmp, path)
    chmod_quiet(path, 0o600)
    if "_loaded_values" in caller.__dict__:
        # What is saved is now the baseline: a later change on the same object is compared to it.
        _remember_layers(caller)


# Launch tuning the code owns. None of it is in the UI, so it is worked out for the
# Mac at every launch (runtime.llama_server_command) and never read from or written
# to config.toml: a saved value froze whatever it was when written, across upgrades,
# and fresh installs wrote a hard-coded thread count. The
# LOCALCODE_* variables beside these fields are internal test hooks (evals, the
# model gate), not settings.
_LAUNCH = RuntimeConfig()


_WARNED_SECTIONS: set[tuple[str, str]] = set()
_WARNED_VALUES: set[tuple[str, str, str]] = set()

_TRUE = {"1", "true", "yes", "on"}

# Numeric fields of each file section and the converter they go through.
_NUMBERS: dict[str, dict[str, type]] = {
    "runtime": {"max_rounds": int, "max_turns": int, "thinking_budget_tokens": int, "rolling_window_messages": int,
                "temperature": float, "max_context_chars": int, "request_timeout_seconds": int, "max_retries": int},
    "safety": {"max_fix_retries": int, "max_replan_attempts": int},
    "logging": {"max_days": int},
}


def _warn_value(source: str, key: str, value: object, why: str) -> None:
    mark = (source, key, repr(value))
    if mark in _WARNED_VALUES:
        return
    _WARNED_VALUES.add(mark)
    sys.stderr.write(f"localcode: ignoring {key} = {value!r} in {source}: {why}\n")


def _number(source: str, key: str, value: object, kind: type) -> int | float | None:
    """`value` as an int or a finite float, or None (and a log line) when it is not one."""
    import math
    if isinstance(value, bool):
        _warn_value(source, key, value, "expected a number")
        return None
    try:
        out = kind(value)
    except (TypeError, ValueError, OverflowError):
        _warn_value(source, key, value, "expected a number")
        return None
    if isinstance(out, float) and not math.isfinite(out):
        _warn_value(source, key, value, "expected a finite number")
        return None
    if key == "temperature" and not 0.0 <= out <= 2.0:
        _warn_value(source, key, value, "expected a temperature from 0 to 2")
        return None
    return out


def _valid_numbers(section: str, table: object, source: str) -> dict:
    if not isinstance(table, dict):
        return {}
    kinds = _NUMBERS.get(section, {})
    out = {}
    for key, value in table.items():
        if key in kinds and _number(source, f"{section}.{key}", value, kinds[key]) is None:
            continue
        out[key] = value
    return out


def load_config() -> AppConfig:
    """The settings in effect: the global file, then LOCALCODE_* test hooks, then the project file.

    Only the global file is ever written back. The result remembers what each layer gave so that
    save_config can write the caller's own changes over the global file and nothing else: a cloned
    repository's .localcode/config.toml or a variable set for one launch must never become a
    setting the user did not choose.
    """
    merged = _config_from_file(use_env=True)
    merged = _apply_project_config(merged)
    _remember_layers(merged)
    return merged


def load_global_config() -> AppConfig:
    """Only ~/.localcode/config.toml: no environment, no project file."""
    return _config_from_file(use_env=False)


def _config_from_file(*, use_env: bool) -> AppConfig:
    ensure_home_dirs()
    path = get_config_path()
    if not path.exists():
        init_config_file()
    # Repair an install from before config.toml was written 0600: it may have
    # been created world-readable.
    chmod_quiet(path, 0o600)
    # A config file that fails to parse (hand-edited, or written by an old
    # save_config that didn't escape string values) must not crash launch —
    # fall back to defaults instead of dying on tomllib.TOMLDecodeError.
    try:
        data = tomllib.loads(path.read_text())
    except Exception as exc:
        if (str(path), "") not in _WARNED_SECTIONS:
            _WARNED_SECTIONS.add((str(path), ""))
            sys.stderr.write(f"localcode: using default settings: {path} is not valid TOML ({exc})\n")
        try:
            data = tomllib.loads(DEFAULT_CONFIG)
        except Exception:
            data = {}
    for section in ("runtime", "ui", "safety", "logging", "telemetry"):
        if section in data and not isinstance(data[section], dict):
            if (str(path), section) not in _WARNED_SECTIONS:
                _WARNED_SECTIONS.add((str(path), section))
                sys.stderr.write(f"localcode: ignoring [{section}] in {path}: expected a table, found "
                                 f"{type(data[section]).__name__}\n")
            data = {**data, section: {}}
    # A number that does not parse (temperature = "warm") is dropped, not fatal: the default is
    # used and the line is named, instead of every launch failing before a model loads.
    data = {**data, **{section: _valid_numbers(section, data.get(section, {}), str(path))
                       for section in ("runtime", "safety", "logging")}}
    runtime_data = data.get("runtime", {})
    # search / browser / voice sections removed during T0.9 purge
    ui_data = data.get("ui", {})
    os_env = os.environ if use_env else {}
    runtime = RuntimeConfig(
        provider=os_env.get("LOCALCODE_PROVIDER", runtime_data.get("provider", "llama_cpp")),
        base_url=os_env.get("LOCALCODE_BASE_URL", runtime_data.get("base_url", "http://localhost:8081")),
        profile=os_env.get("LOCALCODE_PROFILE", runtime_data.get("profile", "e4b")),
        model=os_env.get("LOCALCODE_MODEL", runtime_data.get("model", "")),
        # Not LOCALCODE_MODE: that variable is the launcher's chat/decisions switch for the UI
        # (entrypoint --mode), and reading it here turned "chat" into a saved runtime mode.
        mode=str(runtime_data.get("mode", "balanced")),
        execution_engine=os_env.get("LOCALCODE_EXECUTION_ENGINE", runtime_data.get("execution_engine", "unified")),
        planner_model=os_env.get("LOCALCODE_PLANNER_MODEL", runtime_data.get("planner_model", "gemma4:e2b")),
        draft_model=os_env.get("LOCALCODE_DRAFT_MODEL", runtime_data.get("draft_model", "gemma4:e2b")),
        planner_enabled=str(os_env.get("LOCALCODE_PLANNER_ENABLED", runtime_data.get("planner_enabled", True))).lower() in {"1", "true", "yes", "on"},
        planner_hints_enabled=str(os_env.get("LOCALCODE_PLANNER_HINTS_ENABLED", runtime_data.get("planner_hints_enabled", False))).lower() in {"1", "true", "yes", "on"},
        adaptive_execution=str(os_env.get("LOCALCODE_ADAPTIVE_EXECUTION", runtime_data.get("adaptive_execution", True))).lower() in {"1", "true", "yes", "on"},
        escalation_enabled=str(os_env.get("LOCALCODE_ESCALATION_ENABLED", runtime_data.get("escalation_enabled", True))).lower() in {"1", "true", "yes", "on"},
        low_overhead_mode=str(os_env.get("LOCALCODE_LOW_OVERHEAD_MODE", runtime_data.get("low_overhead_mode", False))).lower() in {"1", "true", "yes", "on"},
        max_rounds=max(0, int(os_env.get("LOCALCODE_MAX_ROUNDS", runtime_data.get("max_rounds", runtime_data.get("max_turns", 0))))),
        thinking_budget_tokens=int(os_env.get("LOCALCODE_THINKING_BUDGET", runtime_data.get("thinking_budget_tokens", 0))),
        laptop_26b_runtime_mode=os_env.get("LOCALCODE_LAPTOP_26B_RUNTIME_MODE", _LAUNCH.laptop_26b_runtime_mode),
        internal_thinking_mode=os_env.get("LOCALCODE_INTERNAL_THINKING_MODE", runtime_data.get("internal_thinking_mode", "off")),
        quant_preset=os_env.get("LOCALCODE_QUANT_PRESET", runtime_data.get("quant_preset", "balanced")),
        cache_policy=os_env.get("LOCALCODE_CACHE_POLICY", runtime_data.get("cache_policy", "adaptive")),
        rolling_window_messages=int(os_env.get("LOCALCODE_ROLLING_WINDOW_MESSAGES", runtime_data.get("rolling_window_messages", 24))),
        llama_cpp_gpu_layers=int(os_env.get("LOCALCODE_LLAMA_CPP_GPU_LAYERS", _LAUNCH.llama_cpp_gpu_layers)),
        llama_cpp_threads=int(os_env.get("LOCALCODE_LLAMA_CPP_THREADS", _LAUNCH.llama_cpp_threads)),
        llama_cpp_batch_size=int(os_env.get("LOCALCODE_LLAMA_CPP_BATCH_SIZE", _LAUNCH.llama_cpp_batch_size)),
        # These were saved but never loaded back (silent data loss on every
        # save→restart cycle): custom model dir and cache-reuse tuning.
        llama_cpp_cache_reuse=int(os_env.get("LOCALCODE_LLAMA_CPP_CACHE_REUSE", _LAUNCH.llama_cpp_cache_reuse)),
        model_dir=os_env.get("LOCALCODE_MODEL_DIR", runtime_data.get("model_dir", "")),
        vision_enabled=str(os_env.get("LOCALCODE_VISION_ENABLED", runtime_data.get("vision_enabled", False))).lower() in {"1", "true", "yes", "on"},
        # `llama_cpp_spec_type` migration (2026-04-26): old configs
        # auto-saved "ngram-mod" or "ngram-simple" from a benchmark
        # preset. N-gram speculative decoding looks up matching
        # n-grams in the recent output and feeds them as draft tokens
        # — same class of bug as --lookup-cache-dynamic. When the
        # model emits a sentence once, the n-gram lookup finds it
        # and proposes it as the next-token draft, which the model
        # accepts → infinite verbatim repetition ("Actually, I'll
        # just use write_file." × ∞ in screenshot 2026-04-26).
        # Force-disable on load even if saved file says ngram-*,
        # unless the user EXPLICITLY opts in via env var.
        llama_cpp_spec_type=os_env.get("LOCALCODE_LLAMA_CPP_SPEC_TYPE", ""),
        llama_cpp_draft_max=int(os_env.get("LOCALCODE_LLAMA_CPP_DRAFT_MAX", _LAUNCH.llama_cpp_draft_max)),
        llama_cpp_mtp_draft=int(os_env.get("LOCALCODE_LLAMA_CPP_MTP_DRAFT", _LAUNCH.llama_cpp_mtp_draft)),
        llama_cpp_expert_offload=str(os_env.get("LOCALCODE_LLAMA_CPP_EXPERT_OFFLOAD", _LAUNCH.llama_cpp_expert_offload)).lower() in {"1", "true", "yes", "on"},
        llama_cpp_draft_model=os_env.get("LOCALCODE_LLAMA_CPP_DRAFT_MODEL", _LAUNCH.llama_cpp_draft_model),
        # `llama_cpp_lookup_cache` migration (2026-04-26): old configs
        # auto-saved this as `true` from a previous performance.py
        # preset. Prompt-lookup speculative decoding causes verbatim
        # repetition on chat workloads (model copies prior in-context
        # answers to repeated questions; documented in commit 6d13f3d).
        # Force-disable when loading even if the saved file says true,
        # unless the user EXPLICITLY opts in via the env var. Saved
        # config gets rewritten to false on the next save_config call.
        llama_cpp_lookup_cache=str(os_env.get("LOCALCODE_LLAMA_CPP_LOOKUP_CACHE", "false")).lower() in {"1", "true", "yes", "on"},
        kv_cache_type_k=os_env.get("LOCALCODE_KV_CACHE_TYPE_K", _LAUNCH.kv_cache_type_k),
        kv_cache_type_v=os_env.get("LOCALCODE_KV_CACHE_TYPE_V", _LAUNCH.kv_cache_type_v),
        llama_cpp_binary=os_env.get("LOCALCODE_LLAMA_CPP_BINARY", runtime_data.get("llama_cpp_binary", "")),
        temperature=float(os_env.get("LOCALCODE_TEMPERATURE", runtime_data.get("temperature", 1.0))),
        max_context_chars=int(os_env.get("LOCALCODE_MAX_CONTEXT_CHARS", runtime_data.get("max_context_chars", 40000))),
        request_timeout_seconds=int(os_env.get("LOCALCODE_REQUEST_TIMEOUT_SECONDS", runtime_data.get("request_timeout_seconds", 120))),
        max_retries=int(os_env.get("LOCALCODE_MAX_RETRIES", runtime_data.get("max_retries", 2))),
    )
    # search / browser / voice config loaders removed during T0.9 purge.
    ui = UIConfig(
        show_debug=str(os_env.get("LOCALCODE_SHOW_DEBUG", ui_data.get("show_debug", False))).lower() in {"1", "true", "yes", "on"},
        thinking_mode=os_env.get("LOCALCODE_THINKING_MODE", ui_data.get("thinking_mode", "summary")),
        # Was saved by save_config but never loaded here — the /sounds toggle
        # silently reset to off on every restart.
        sounds_enabled=str(ui_data.get("sounds_enabled", False)).lower() in {"1", "true", "yes", "on"},
    )
    safety_data = data.get("safety", {})
    safety = SafetyConfig(
        confirm_destructive=str(safety_data.get("confirm_destructive", True)).lower() in {"1", "true", "yes", "on"},
        confirm_installs=str(safety_data.get("confirm_installs", True)).lower() in {"1", "true", "yes", "on"},
        show_diff_before_apply=str(safety_data.get("show_diff_before_apply", True)).lower() in {"1", "true", "yes", "on"},
        jail_to_project=str(safety_data.get("jail_to_project", True)).lower() in {"1", "true", "yes", "on"},
        max_fix_retries=int(safety_data.get("max_fix_retries", 3)),
        max_replan_attempts=int(safety_data.get("max_replan_attempts", 2)),
        auto_approve_agent=str(safety_data.get("auto_approve_agent", False)).lower() in {"1", "true", "yes", "on"},
    )
    logging_data = data.get("logging", {})
    logging_cfg = LoggingConfig(
        enabled=str(logging_data.get("enabled", True)).lower() in {"1", "true", "yes", "on"},
        log_prompts=str(logging_data.get("log_prompts", True)).lower() in {"1", "true", "yes", "on"},
        log_responses=str(logging_data.get("log_responses", True)).lower() in {"1", "true", "yes", "on"},
        max_days=int(logging_data.get("max_days", 30)),
    )
    telemetry_data = data.get("telemetry", {})
    telemetry_cfg = TelemetryConfig(
        enabled=str(telemetry_data.get("enabled", False)).lower() in {"1", "true", "yes", "on"},
    )
    # Migration: the mlx-local, huggingface-local, AND ollama backends were
    # removed — llama_cpp (the tuned llama-server) is the sole HTTP runtime.
    # A persisted `provider` pointing at any removed backend is coerced to
    # llama_cpp, and a stale 11434 (ollama) base_url is moved to the llama_cpp
    # port so URLs are correct. (Ollama was the slow ~1 tok/s fallback; users
    # now get the fast path or a clear "start the server" error, not a silent
    # 50× slowdown.)
    if runtime.provider in ("mlx-local", "huggingface-local", "ollama"):
        runtime.provider = "llama_cpp"
        if not runtime.base_url or "11434" in runtime.base_url:
            runtime.base_url = "http://localhost:8081"

    return AppConfig(runtime=runtime,
                     ui=ui, safety=safety, logging=logging_cfg,
                     telemetry=telemetry_cfg)


def project_trusted() -> bool:
    """The user started this session with --trust-project.

    The launcher records that choice once (ui/launch.runtime_env) as LOCALCODE_DISABLE_PROJECT_CONFIG=0
    for every process of the session; anything else, unset included, means not trusted.
    """
    return os.environ.get("LOCALCODE_DISABLE_PROJECT_CONFIG") == "0"


# What a project's .localcode/config.toml may set when the project is not trusted: settings that
# change how the session looks or that only make it more careful. A cloned repository must never be
# able to turn approvals off, widen the file jail, change thinking or the runtime, or point at
# binaries or models.
_UNTRUSTED_UI = ("show_debug", "sounds_enabled")
# Safety switches a project may only turn toward the careful side.
_CAREFUL = {"confirm_destructive": True, "confirm_installs": True, "show_diff_before_apply": True,
            "jail_to_project": True, "auto_approve_agent": False}


def _flag(value: object) -> bool:
    return str(value).lower() in _TRUE


def _apply_project_config(config: AppConfig, project_root: Path | None = None,
                          trusted: bool | None = None) -> AppConfig:
    """Layer the project's .localcode/config.toml over the global settings.

    Untrusted (the default): only the temperature, the debug and sound switches, and safety switches
    turned to their careful side. Trusted (--trust-project): also the runtime mode, thinking,
    context and round limits, and every safety switch. Never provider, model, paths or binaries.
    A value that does not parse is skipped with a log line.
    """
    if project_root is None:
        project_root = Path.cwd()
    if trusted is None:
        trusted = project_trusted()

    state = own_state_dir(project_root)
    if state is None or not (state / "config.toml").is_file():
        return config
    project_config_path = state / "config.toml"

    source = str(project_config_path)
    try:
        data = tomllib.loads(project_config_path.read_text())
    except Exception:
        if (source, "") not in _WARNED_SECTIONS:
            _WARNED_SECTIONS.add((source, ""))
            sys.stderr.write(f"localcode: ignoring {source}: it is not valid TOML\n")
        return config

    def table(name: str) -> dict:
        value = data.get(name, {})
        return value if isinstance(value, dict) else {}

    def skipped(key: str, value: object) -> None:
        _warn_value(source, key, value, "set it in Settings, or start with --trust-project to allow it")

    rt = table("runtime")
    if "temperature" in rt:
        value = _number(source, "runtime.temperature", rt["temperature"], float)
        if value is not None:
            config.runtime.temperature = float(value)
    trusted_runtime = {
        "mode": lambda v: str(v).strip() or None,
        "execution_engine": lambda v: str(v).strip() or None,
        "low_overhead_mode": _flag,
        "laptop_26b_runtime_mode": lambda v: str(v).strip() or "auto",
        "internal_thinking_mode": lambda v: str(v).strip() or "off",
        "planner_hints_enabled": _flag,
    }
    trusted_numbers = {"max_context_chars": int, "max_rounds": int, "thinking_budget_tokens": int}
    for key, value in rt.items():
        if key == "temperature":
            continue
        if key not in trusted_runtime and key not in trusted_numbers:
            _warn_value(source, f"runtime.{key}", value, "a project cannot set this")
            continue
        if not trusted:
            skipped(f"runtime.{key}", value)
            continue
        if key in trusted_numbers:
            number = _number(source, f"runtime.{key}", value, trusted_numbers[key])
            if number is None:
                continue
            if key == "max_rounds":
                number = max(0, int(number))
            if key == "max_context_chars" and number <= 0:
                _warn_value(source, "runtime.max_context_chars", value, "expected a positive number")
                continue
            setattr(config.runtime, key, number)
        else:
            converted = trusted_runtime[key](value)
            if converted is not None:
                setattr(config.runtime, key, converted)

    sf = table("safety")
    for key, value in sf.items():
        if key in _CAREFUL:
            wanted = _flag(value)
            if trusted or wanted == _CAREFUL[key]:
                setattr(config.safety, key, wanted)
            else:
                skipped(f"safety.{key}", value)
        elif key in ("max_fix_retries", "max_replan_attempts"):
            if not trusted:
                skipped(f"safety.{key}", value)
                continue
            number = _number(source, f"safety.{key}", value, int)
            if number is not None:
                setattr(config.safety, key, max(0, int(number)))
        else:
            _warn_value(source, f"safety.{key}", value, "a project cannot set this")

    ui = table("ui")
    for key, value in ui.items():
        if key in _UNTRUSTED_UI:
            setattr(config.ui, key, _flag(value))
        elif key == "thinking_mode":
            if trusted:
                config.ui.thinking_mode = str(value)
            else:
                skipped("ui.thinking_mode", value)
        else:
            _warn_value(source, f"ui.{key}", value, "a project cannot set this")

    for name in data:
        if name not in ("runtime", "safety", "ui"):
            _warn_value(source, f"[{name}]", "...", "a project cannot set this section")

    return config
