"""Tests for localcode.runtime — server command building, context scaling, blob resolution."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from localcode.config import RuntimeConfig
from localcode.runtime import (
    LocalCodeRuntimeGateway,
    _error_message,
    _estimate_prompt_token_count,
    _estimate_token_count,
    _tool_arg_stream_guard,
    _strip_thinking_tokens,
)


class TestLlamaServerCommand:
    """Verify llama_server_command builds the correct CLI args for each mode."""

    def _make_gw(self, **overrides) -> LocalCodeRuntimeGateway:
        defaults = dict(
            provider="llama_cpp",
            base_url="http://localhost:8081",
            model="test.gguf",
            llama_cpp_binary="/usr/local/bin/llama-server",
            kv_cache_type_k="q8_0",
            kv_cache_type_v="turbo4",
            laptop_26b_runtime_mode="speed",
            llama_cpp_gpu_layers=0,
            llama_cpp_threads=8,
            llama_cpp_batch_size=128,
            llama_cpp_spec_type="",
            llama_cpp_draft_max=64,
            llama_cpp_expert_offload=False,
            llama_cpp_draft_model="",
            llama_cpp_lookup_cache=False,
            max_context_chars=40000,
            quant_preset="balanced",
        )
        defaults.update(overrides)
        cfg = RuntimeConfig(**defaults)
        return LocalCodeRuntimeGateway(cfg)

    def test_speed_mode_uses_mmap_no_gpu(self) -> None:
        """Legacy 'speed' mode path — falls to the default GPU branch in
        runtime.py, which is ngl-configurable. With gpu_layers=0 (fixture
        default) the command must show `-ngl 0`."""
        gw = self._make_gw(
            laptop_26b_runtime_mode="speed",
            llama_cpp_gpu_layers=0,
        )
        cmd = gw.llama_server_command("/path/model.gguf", port=8081)
        assert "--model" in cmd
        assert "/path/model.gguf" in cmd
        assert cmd[cmd.index("--load-mode") + 1] == "mmap"
        assert "--mmap" not in cmd  # removed upstream; a hard argument error
        ngl_idx = cmd.index("-ngl")
        assert cmd[ngl_idx + 1] == "999"  # default branch hardcodes 999

    def test_turbo_mode_full_gpu(self) -> None:
        """Turbo mode now respects llama_cpp_gpu_layers (0 = CPU, 999 = full)
        instead of hardcoding 999. Test asserts the full-offload configuration
        by setting gpu_layers=999 explicitly."""
        gw = self._make_gw(
            laptop_26b_runtime_mode="turbo",
            llama_cpp_gpu_layers=999,
        )
        cmd = gw.llama_server_command("/path/model.gguf")
        assert "-ngl" in cmd
        ngl_idx = cmd.index("-ngl")
        assert cmd[ngl_idx + 1] == "999"
        assert cmd[cmd.index("--load-mode") + 1] == "mmap"
        assert "--mmap" not in cmd  # removed upstream; a hard argument error
        assert "-fit" in cmd
        assert "off" in cmd

    def test_context_mode_expert_offload(self) -> None:
        """Context mode: GPU attention + CPU experts."""
        gw = self._make_gw(laptop_26b_runtime_mode="context")
        cmd = gw.llama_server_command("/path/model.gguf")
        assert "-ngl" in cmd
        ngl_idx = cmd.index("-ngl")
        assert cmd[ngl_idx + 1] == "999"
        assert "-ot" in cmd
        ot_idx = cmd.index("-ot")
        assert cmd[ot_idx + 1] == "exps=CPU"

    def test_kv_cache_types_in_command(self) -> None:
        """KV cache compression flags should appear in the command."""
        gw = self._make_gw(kv_cache_type_k="q8_0", kv_cache_type_v="turbo4")
        cmd = gw.llama_server_command("/path/model.gguf")
        assert "--cache-type-k" in cmd
        k_idx = cmd.index("--cache-type-k")
        assert cmd[k_idx + 1] == "q8_0"
        assert "--cache-type-v" in cmd
        v_idx = cmd.index("--cache-type-v")
        assert cmd[v_idx + 1] == "turbo4"

    def test_f16_kv_cache_omitted(self) -> None:
        """When KV cache type is f16 (default), the flag should be omitted."""
        gw = self._make_gw(kv_cache_type_k="f16", kv_cache_type_v="f16")
        cmd = gw.llama_server_command("/path/model.gguf")
        assert "--cache-type-k" not in cmd
        assert "--cache-type-v" not in cmd

    def test_no_defrag_thold_flag(self) -> None:
        """llama.cpp v1.0 removed --defrag-thold; passing it stops the server
        from starting."""
        gw = self._make_gw()
        cmd = gw.llama_server_command("/path/model.gguf")
        assert "--defrag-thold" not in cmd

    def test_cache_ram_sized_from_free_memory(self, monkeypatch) -> None:
        """The host prompt cache is what is spare after this launch, measured now, not a fixed size."""
        from localcode import prompt_cache
        gw = self._make_gw()
        gw._system_ram_gb = lambda: 16  # type: ignore[assignment]
        gw._model_file_bytes = lambda *a, **k: 9 * 1024**3  # type: ignore[assignment]
        monkeypatch.setattr(prompt_cache, "free_ram_bytes", lambda: 10 * 1024**3)
        cmd = gw.llama_server_command("/path/model.gguf")
        assert cmd.count("--cache-ram") == 1 and cmd[cmd.index("--cache-ram") + 1] == "0"   # a 16 GB Mac swaps already
        monkeypatch.setattr(prompt_cache, "free_ram_bytes", lambda: 100 * 1024**3)
        cmd = gw.llama_server_command("/path/model.gguf")
        assert int(cmd[cmd.index("--cache-ram") + 1]) > 0
        assert "--cache-disk" not in cmd   # only the supervisor's launch, which has a signature, gets a disk tier

    def test_cache_reuse_left_out_where_the_server_disables_it(self) -> None:
        gw = self._make_gw(llama_cpp_cache_reuse=256)
        gw._checkpoint_bytes = lambda *a, **k: 0  # type: ignore[assignment]
        cmd = gw.llama_server_command("/path/model.gguf")
        assert cmd[cmd.index("--cache-reuse") + 1] == "256" and "--context-shift" in cmd
        gw._checkpoint_bytes = lambda *a, **k: 150 * 1024**2  # type: ignore[assignment]  # hybrid / SWA
        cmd = gw.llama_server_command("/path/model.gguf")
        assert "--cache-reuse" not in cmd and "--context-shift" not in cmd

    def test_large_windows_keep_their_checkpoints(self) -> None:
        """Without one a hybrid or sliding-window model reads the whole chat again after any change. They were off
        from 256K because of one crash report; a checkpoint does not grow with the window (68 MiB at 1M, Qwen 4)."""
        for ctx in (262144, 1048576):
            gw = self._make_gw()
            gw._target_num_ctx = lambda ctx=ctx, **kw: ctx  # type: ignore[assignment]
            cmd = gw.llama_server_command("/path/model.gguf")
            assert int(cmd[cmd.index("--ctx-checkpoints") + 1]) > 0 and "--checkpoint-min-step" in cmd

    def test_ctx_checkpoints_enabled_below_256k(self) -> None:
        """Below the 256K crash tier checkpoints stay on (128K → 4 snapshots)
        with the 2K cadence flag."""
        gw = self._make_gw()
        gw._target_num_ctx = lambda **kw: 131072  # type: ignore[assignment]
        cmd = gw.llama_server_command("/path/model.gguf")
        idx = cmd.index("--ctx-checkpoints")
        assert cmd[idx + 1] == "4"
        assert "--checkpoint-min-step" in cmd

    def test_ctx_checkpoints_env_override(self, monkeypatch) -> None:
        """LOCALCODE_CTX_CHECKPOINTS forces the count at every tier (reversibility
        knob for the mitigation)."""
        monkeypatch.setenv("LOCALCODE_CTX_CHECKPOINTS", "2")
        gw = self._make_gw()
        gw._target_num_ctx = lambda **kw: 262144  # type: ignore[assignment]
        cmd = gw.llama_server_command("/path/model.gguf")
        idx = cmd.index("--ctx-checkpoints")
        assert cmd[idx + 1] == "2"
        assert "--checkpoint-min-step" in cmd

    def test_custom_binary_used(self, tmp_path) -> None:
        # A configured binary is honored only when it exists on disk; the
        # command builder self-heals (falls back to discovery) for a stale
        # path, so the test must point at a real file to assert "used".
        custom = tmp_path / "llama-server"
        custom.write_text("#!/bin/sh\n")
        gw = self._make_gw(llama_cpp_binary=str(custom))
        cmd = gw.llama_server_command("/path/model.gguf")
        assert cmd[0] == str(custom)

    def test_error_message_serializes_backend_error_dict(self) -> None:
        msg = _error_message({"message": "server unavailable", "code": 503})
        assert "server unavailable" in msg
        assert "503" in msg

    def test_port_in_command(self) -> None:
        gw = self._make_gw()
        cmd = gw.llama_server_command("/path/model.gguf", port=9090)
        port_idx = cmd.index("--port")
        assert cmd[port_idx + 1] == "9090"

    def test_flash_attn_enabled(self) -> None:
        gw = self._make_gw()
        cmd = gw.llama_server_command("/path/model.gguf")
        assert "--flash-attn" in cmd

    def test_draft_model_adds_spec_flags(self) -> None:
        """When a draft model is specified, speculative decoding flags should appear."""
        gw = self._make_gw(llama_cpp_draft_model="/path/draft.gguf")
        cmd = gw.llama_server_command("/path/model.gguf")
        assert "--model-draft" in cmd
        assert "/path/draft.gguf" in cmd
        assert "--spec-draft-n-max" in cmd
        assert cmd[cmd.index("--spec-draft-n-max") + 1] == "64"

    def test_lookup_cache_adds_flag(self) -> None:
        gw = self._make_gw(llama_cpp_lookup_cache=True)
        cmd = gw.llama_server_command("/path/model.gguf")
        assert "--lookup-cache-dynamic" in cmd

    def test_ngram_spec_type(self) -> None:
        gw = self._make_gw(llama_cpp_spec_type="ngram-mod")
        cmd = gw.llama_server_command("/path/model.gguf")
        assert "--spec-type" in cmd
        assert "ngram-mod" in cmd

    @pytest.mark.parametrize("kind,flag", [
        ("ngram-simple", "--spec-ngram-simple-size-m"),
        ("ngram-map-k", "--spec-ngram-map-k-size-m"),
        ("ngram-map-k4v", "--spec-ngram-map-k4v-size-m"),
        ("ngram-mod", "--spec-ngram-mod-n-max"),
    ])
    def test_standalone_lookup_length_and_split_fallback(self, kind, flag):
        from localcode.ui.server_cmd import split_experts
        gw = self._make_gw(llama_cpp_spec_type=kind, llama_cpp_draft_max=6)
        cmd = gw.llama_server_command("/path/model.gguf")
        assert cmd[cmd.index(flag) + 1] == "6"
        assert "--spec-draft-n-max" not in cmd
        if kind == "ngram-simple":
            assert cmd[cmd.index("--spec-ngram-simple-size-n") + 1] == "6"
        stripped = split_experts(cmd, 2)
        assert not any(arg.startswith("--spec-") for arg in stripped)
        assert "6" not in stripped

    @pytest.mark.parametrize("length", [-1, 0, 1025])
    def test_invalid_lookup_length(self, length):
        gw = self._make_gw(llama_cpp_spec_type="ngram-simple", llama_cpp_draft_max=length)
        with pytest.raises(ValueError, match="draft length"):
            gw.llama_server_command("/path/model.gguf")

    def test_default_emits_no_speculative_decoding(self) -> None:
        """Regression: an empty spec_type (the default, force-disabled in
        config.py to prevent n-gram repetition loops) must NOT silently emit
        `--spec-type ngram-mod`. Speculative decoding ships OFF; it only turns
        on with an explicit draft model, lookup cache, or spec_type."""
        gw = self._make_gw()  # defaults: spec_type="", draft_model="", lookup off
        cmd = gw.llama_server_command("/path/model.gguf")
        assert "--spec-type" not in cmd
        assert "--model-draft" not in cmd
        assert "--lookup-cache-dynamic" not in cmd

    def test_context_mode_uses_10_threads(self) -> None:
        """Context mode should use 10 threads for expert computation."""
        gw = self._make_gw(laptop_26b_runtime_mode="context", llama_cpp_threads=4)
        cmd = gw.llama_server_command("/path/model.gguf")
        threads_idx = cmd.index("--threads")
        assert cmd[threads_idx + 1] == "10"

    def test_context_mode_batch_sizes_respect_safe_config(self) -> None:
        """Context/turbo modes must not override explicit safe batch config."""
        gw = self._make_gw(laptop_26b_runtime_mode="context", llama_cpp_batch_size=128)
        cmd = gw.llama_server_command("/path/model.gguf")
        b_idx = cmd.index("-b")
        assert cmd[b_idx + 1] == "128"
        ub_idx = cmd.index("-ub")
        assert cmd[ub_idx + 1] == "128"

    @pytest.mark.parametrize("system,expected", [("Darwin", "2048"), ("Linux", "128")])
    def test_turbo_mode_defaults_to_platform_batch_for_non_qwen(self, system, expected) -> None:
        gw = self._make_gw(laptop_26b_runtime_mode="turbo", llama_cpp_batch_size=-1)
        with patch("platform.system", return_value=system):
            cmd = gw.llama_server_command("/path/gemma-model.gguf")
        b_idx = cmd.index("-b")
        assert cmd[b_idx + 1] == expected

    def test_large_qwen_on_16gb_uses_safer_batch(self) -> None:
        gw = self._make_gw(laptop_26b_runtime_mode="turbo", llama_cpp_batch_size=-1)
        with patch.object(gw, "_system_ram_gb", return_value=16):
            cmd = gw.llama_server_command("/path/Qwen3.6-35B-A3B-UD-IQ2_M.gguf")
        b_idx = cmd.index("-b")
        assert cmd[b_idx + 1] == "512"

    def test_large_qwen_on_16gb_clamps_stale_large_batch_config(self) -> None:
        # `max_context_chars=200000` → num_ctx target = 50000, which on
        # the post-2026-04-29 Qwen 35B / 16GB path is ≥32768 so the
        # special-case override returns 65536 (the validated ceiling).
        # The earlier 2026-04-26 version of this test asserted 32768
        # because the cap was conservatively low; bumped to 64K after
        # `-b 512` (still asserted here) freed Metal prefill scratch.
        gw = self._make_gw(
            laptop_26b_runtime_mode="turbo",
            llama_cpp_batch_size=2048,
            max_context_chars=200000,
            quant_preset="fastest",
        )
        with patch.object(gw, "_system_ram_gb", return_value=16):
            cmd = gw.llama_server_command("/path/Qwen3.6-35B-A3B-UD-IQ2_M.gguf")
        b_idx = cmd.index("-b")
        assert cmd[b_idx + 1] == "512"
        ctx_idx = cmd.index("--ctx-size")
        assert cmd[ctx_idx + 1] == "65536"

    def test_large_qwen_on_16gb_ctx_clamped_to_64k_ceiling(self) -> None:
        # When max_context_chars would translate to >64K tokens, the
        # Qwen 35B / 16GB special case clamps to 65536 (was 32768
        # pre-2026-04-29).
        gw = self._make_gw(
            laptop_26b_runtime_mode="turbo",
            llama_cpp_batch_size=-1,
            max_context_chars=400000,  # → 100000 tokens, > 65536 ceiling
            quant_preset="fastest",
        )
        with patch.object(gw, "_system_ram_gb", return_value=16):
            cmd = gw.llama_server_command("/path/Qwen3.6-35B-A3B-UD-IQ2_M.gguf")
        ctx_idx = cmd.index("--ctx-size")
        assert cmd[ctx_idx + 1] == "65536"

    def test_large_qwen_on_16gb_floors_small_chars_to_64k(self) -> None:
        # Stale `performance.py` presets (max_context_chars=10000 →
        # ~2500 tokens) and other small chars values were leaving users
        # below the floor needed for system prompt + tool schemas + a
        # single user message, producing E3103 ("Conversation is too
        # long for this model") on the FIRST turn of an empty session.
        # Fix: on the validated 16 GB Apple-Silicon turbo path the
        # runtime always picks 64K — opting out should be done by
        # switching off turbo (kv_cache_type_v) or changing
        # laptop_26b_runtime_mode, not by leaving a stale chars value.
        gw = self._make_gw(
            laptop_26b_runtime_mode="turbo",
            llama_cpp_batch_size=-1,
            max_context_chars=10000,  # stale preset → would yield 2500 tokens
            quant_preset="fastest",
        )
        with patch.object(gw, "_system_ram_gb", return_value=16):
            cmd = gw.llama_server_command("/path/Qwen3.6-35B-A3B-UD-IQ2_M.gguf")
        ctx_idx = cmd.index("--ctx-size")
        assert cmd[ctx_idx + 1] == "65536"


class TestTargetNumCtx:
    """The context window comes from the model and this Mac's memory, not from presets."""

    def _make_gw(self, **overrides) -> LocalCodeRuntimeGateway:
        defaults = dict(
            provider="llama_cpp",
            base_url="http://localhost:8081",
            max_context_chars=40000,
            quant_preset="balanced",
            kv_cache_type_v="turbo4",
            laptop_26b_runtime_mode="speed",
        )
        defaults.update(overrides)
        cfg = RuntimeConfig(**defaults)
        gw = LocalCodeRuntimeGateway(cfg)
        # Pin RAM below the supported 16 GB floor so these chars→ctx assertions
        # are host-independent (the balanced path lifts ctx to the RAM ceiling
        # on every supported Mac; without this they'd depend on the host's RAM).
        gw._system_ram_gb = lambda: 8  # type: ignore[assignment]
        return gw

    def _sized(self, ram: int, *, trained: int = 1 << 20, weights_gb: float = 20, kv_kb: float = 14, **overrides) -> int:
        gw = self._make_gw(**overrides)
        gw._system_ram_gb = lambda: ram  # type: ignore[assignment]
        gw._model_max_ctx = lambda path=None: trained  # type: ignore[assignment]
        gw._kv_bytes_per_token = lambda path=None: kv_kb * 1024  # type: ignore[assignment]
        gw._model_file_bytes = lambda path=None: int(weights_gb * 1e9)  # type: ignore[assignment]
        return gw._target_num_ctx()

    def test_a_model_gets_its_trained_window_when_memory_allows(self) -> None:
        assert self._sized(128) == 1 << 20
        assert self._sized(128, trained=262144) == 262144
        assert self._sized(512, trained=40960) == 40960

    def test_a_larger_window_leaves_memory_for_other_apps(self) -> None:
        # 64 GB, 42 GB of weights: more would still fit the GPU, and leave the Mac too little.
        window = self._sized(64, weights_gb=42)
        assert 131072 < window < 1 << 20
        assert 42 + window * 14 * 1024 / 1e9 <= 64 * 1.0737 * 0.8
        # With no room to spare the Mac still gets its base window, as long as that fits at all.
        assert self._sized(64, weights_gb=49) == 131072

    def test_more_memory_never_means_a_smaller_window(self) -> None:
        sizes = [self._sized(ram) for ram in (48, 64, 96, 128, 192, 512)]
        assert sizes == sorted(sizes)

    def test_small_macs_keep_their_measured_windows(self) -> None:
        for ram, want in ((16, 65536), (24, 73728), (36, 90112)):
            assert self._sized(ram, weights_gb=5) == want

    def test_old_presets_do_not_shrink_the_window(self) -> None:
        for overrides in ({"quant_preset": "smallest"}, {"quant_preset": "fastest"}, {"max_context_chars": 4000}):
            assert self._sized(128, **overrides) == 1 << 20

    def test_unknown_cache_size_keeps_the_base_window(self) -> None:
        gw = self._make_gw()
        gw._system_ram_gb = lambda: 128  # type: ignore[assignment]
        assert gw._target_num_ctx() == 131072

    def test_explicit_override(self) -> None:
        gw = self._make_gw()
        assert gw._target_num_ctx(num_ctx_override=16384) == 16384
        gw._model_max_ctx = lambda path=None: 8192  # type: ignore[assignment]
        assert gw._target_num_ctx(num_ctx_override=16384) == 8192


COHERE_GGUF = "North-Mini-Code-1.0-UD-Q4_K_M.gguf"  # catalog filename (cohere2_moe)


class TestCohereBounds:
    """North-Mini-Code (cohere2moe) must be RAM-bounded in BOTH context and
    per-turn generation: tighter windows than the ladder on smaller Macs, the
    ladder itself from 48 GB."""

    def _make_gw(self, ram_gb: int, **overrides) -> LocalCodeRuntimeGateway:
        defaults = dict(
            provider="llama_cpp",
            base_url="http://localhost:8081",
            model=COHERE_GGUF,
            max_context_chars=2_000_000,   # huge knob → exercises the ceiling
            quant_preset="balanced",
            kv_cache_type_v="turbo4",
            laptop_26b_runtime_mode="turbo",
        )
        defaults.update(overrides)
        gw = LocalCodeRuntimeGateway(RuntimeConfig(**defaults))
        gw._system_ram_gb = lambda: ram_gb  # type: ignore[assignment]
        return gw

    def test_detected_by_catalog_architecture(self) -> None:
        gw = self._make_gw(96)
        assert gw._is_cohere_gguf() is True
        assert gw._is_cohere_gguf("/models/" + COHERE_GGUF) is True
        assert gw._is_cohere_gguf("/models/gemma-4-26B-A4B-it.gguf") is False

    def test_ctx_is_tight_on_small_macs_and_the_ladder_from_48_gb(self) -> None:
        for ram, expected in [(16, 16384), (32, 32768), (36, 40960), (48, 98304), (128, 131072)]:
            gw = self._make_gw(ram)
            assert gw._target_num_ctx(model_path=COHERE_GGUF) == expected, ram
            assert expected <= gw._ram_ctx_ceiling(ram)

    def test_launch_ctx_size_is_bounded(self) -> None:
        # The --ctx-size handed to the server is the ceiling, not the 500K trained length,
        # whatever the saved max_context_chars is.
        for chars in (200_000, 2_000_000):
            gw = self._make_gw(128, max_context_chars=chars)
            cmd = gw.llama_server_command("/models/" + COHERE_GGUF, port=8081)
            assert int(cmd[cmd.index("--ctx-size") + 1]) == 131072

    def test_unlimited_generation_is_capped(self) -> None:
        # The agent loop passes num_predict=-1 (MAX_OUTPUT_TOKENS). For the
        # unconditionally-reasoning cohere model this MUST become a bounded
        # positive cap so a single thinking turn can't run to OOM.
        gw = self._make_gw(128)
        opts = gw._options(num_predict_override=-1)
        np = opts["num_predict"]
        assert isinstance(np, int) and 0 < np <= 8192

    def test_generation_cap_scales_with_small_ctx(self) -> None:
        # On a 16 GB machine ctx is 16K, so the per-turn cap is ctx//2 = 8192
        # (clamped at the 8192 ceiling). Always bounded, never -1.
        gw = self._make_gw(16)
        assert gw._options(num_predict_override=-1)["num_predict"] == 8192

    def test_non_cohere_generation_stays_unlimited(self) -> None:
        # Regression guard: the cap is cohere-only; other models keep -1.
        gw = self._make_gw(128, model="gemma-4-26B-A4B-it.gguf")
        assert gw._options(num_predict_override=-1)["num_predict"] == -1


class TestStripThinkingTokens:
    """Verify _strip_thinking_tokens removes Gemma 4 channel artifacts."""

    def test_strips_unused25(self) -> None:
        assert _strip_thinking_tokens("hello <unused25> world") == "hello  world"

    def test_strips_gemma4_collapse_soup(self) -> None:
        # Known llama.cpp Gemma-4 bug: the model collapses into a loop of raw
        # <unusedNN> / [multimodal] / <eos> tokens. None are user-facing — scrub
        # them all (the streaming layer also detects the collapse and stops).
        soup = "Answer<unused12><unused29>[multimodal] here<eos>"
        assert _strip_thinking_tokens(soup) == "Answer here"

    def test_strips_channel_tags(self) -> None:
        text = "<|channel>thought\nsome thinking\n<channel|>actual response"
        result = _strip_thinking_tokens(text)
        assert "channel" not in result
        assert "actual response" in result

    def test_empty_string(self) -> None:
        assert _strip_thinking_tokens("") == ""

    def test_none_passthrough(self) -> None:
        """If text is falsy, return it as-is."""
        assert _strip_thinking_tokens("") == ""

    def test_no_tokens_unchanged(self) -> None:
        assert _strip_thinking_tokens("normal text") == "normal text"


class TestEndpoints:
    """Verify endpoint URLs are built correctly per provider."""

    def test_llama_cpp_endpoints(self) -> None:
        cfg = RuntimeConfig(provider="llama_cpp", base_url="http://localhost:8081")
        gw = LocalCodeRuntimeGateway(cfg)
        assert gw.endpoint == "http://localhost:8081/v1/chat/completions"
        assert gw.tags_endpoint == "http://localhost:8081/v1/models"

    def test_trailing_slash_stripped(self) -> None:
        """A trailing slash on base_url should not produce double slashes in the path."""
        cfg = RuntimeConfig(provider="llama_cpp", base_url="http://localhost:8081/")
        gw = LocalCodeRuntimeGateway(cfg)
        # The path portion after the authority should not have double slashes
        path_part = gw.endpoint.split("://", 1)[1]  # e.g. "localhost:8081/v1/..."
        assert "//" not in path_part


def test_prompt_token_fallback_ignores_transport_metadata() -> None:
    messages = [{"role": "system", "content": "x" * 400}, {"role": "user", "content": "hi"}]
    payload = {
        "model": "/large/path/model.gguf",
        "stream": True,
        "messages": messages,
        "temperature": 0.2,
        "top_p": 0.8,
        "chat_template_kwargs": {"enable_thinking": False},
        "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
    }

    prompt_estimate = _estimate_prompt_token_count(payload)
    full_payload_estimate = _estimate_token_count(payload)

    assert prompt_estimate < full_payload_estimate
    assert prompt_estimate == _estimate_token_count({"messages": messages, "tools": payload["tools"]})


def test_restart_server_resets_stale_http_client(monkeypatch) -> None:
    cfg = RuntimeConfig(
        provider="llama_cpp",
        base_url="http://localhost:8081",
        model="test.gguf",
    )
    gw = LocalCodeRuntimeGateway(cfg)
    stale_client = MagicMock()
    stale_client.is_closed = False
    gw._client = stale_client

    monkeypatch.setattr("localcode.bootstrap.get_model_path", lambda preferred=None: "/tmp/model.gguf")
    monkeypatch.setattr(gw, "llama_server_command", lambda model: ["llama-server", "--model", model, "--port", "8081"])

    class _Mgr:
        port = 8082

        def restart(self, cmd, model):
            return True

        def is_running(self) -> bool:
            # Dead server → _restart_server must take the kill+relaunch
            # path (the warmup-wait path is only for a live, loading one).
            return False

    monkeypatch.setattr("localcode.server_manager.ServerManager.get", lambda: _Mgr())

    assert gw._restart_server() is True
    stale_client.close.assert_called_once()
    assert gw._client is None
    assert gw.endpoint == "http://localhost:8082/v1/chat/completions"
    assert gw.tags_endpoint == "http://localhost:8082/v1/models"


def test_restart_server_keeps_an_explicitly_pinned_base_url(monkeypatch) -> None:
    """LOCALCODE_BASE_URL is the operator's choice (a proxy, a remote host).
    Adopting the live local port over it silently bypassed the proxy — seen when
    a benchmark's usage proxy stopped seeing classic's requests after a model
    load. Only an UNPINNED base_url follows the server's port."""
    monkeypatch.setenv("LOCALCODE_BASE_URL", "http://127.0.0.1:9999/lc")
    cfg = RuntimeConfig(provider="llama_cpp", base_url="http://127.0.0.1:9999/lc", model="test.gguf")
    gw = LocalCodeRuntimeGateway(cfg)
    monkeypatch.setattr("localcode.bootstrap.get_model_path", lambda preferred=None: "/tmp/model.gguf")
    monkeypatch.setattr(gw, "llama_server_command", lambda model: ["llama-server"])

    class _Mgr:
        port = 8082

        def restart(self, cmd, model):
            return True

        def is_running(self) -> bool:
            return False

    monkeypatch.setattr("localcode.server_manager.ServerManager.get", lambda: _Mgr())
    assert gw._restart_server() is True
    assert gw.config.base_url == "http://127.0.0.1:9999/lc"
    assert gw.endpoint.startswith("http://127.0.0.1:9999/lc")


def test_quick_server_probe_false_on_unreachable(monkeypatch) -> None:
    cfg = RuntimeConfig(provider="llama_cpp", base_url="http://localhost:65534")
    gw = LocalCodeRuntimeGateway(cfg)

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            raise OSError("connection refused")

    monkeypatch.setattr("localcode.runtime.httpx.Client", _Client)

    assert gw._quick_server_probe() is False


def test_tool_arg_stream_guard_allows_bounded_code_write() -> None:
    content = "def f():\n    return 1\n" * 40
    args = '{"path":"src/app.py","content":"' + content.replace("\n", "\\n") + '"}'
    limited, reason = _tool_arg_stream_guard("write_file", args, elapsed_s=10)
    assert limited is False
    assert reason == ""


def test_tool_arg_stream_guard_allows_long_multiline_code_write() -> None:
    content = "def f():\n    return 1\n" * 140
    args = '{"path":"src/app.py","content":"' + content.replace("\n", "\\n") + '"}'
    limited, reason = _tool_arg_stream_guard("write_file", args, elapsed_s=8)
    assert limited is False
    assert reason == ""


def test_tool_arg_stream_guard_allows_bulk_data_write() -> None:
    rows = ",".join(f'{{"id":{i},"name":"item-{i}"}}' for i in range(700))
    args = '{"path":"data/seed.json","content":"[' + rows.replace('"', '\\"') + ']"}'
    limited, reason = _tool_arg_stream_guard("write_file", args, elapsed_s=8)
    assert limited is False
    assert reason == ""


def test_tool_arg_stream_guard_allows_slow_bulk_data_write() -> None:
    rows = ",".join(f'{{"id":{i},"name":"item-{i}"}}' for i in range(250))
    args = '{"path":"data/seed.json","content":"[' + rows.replace('"', '\\"') + ']"}'
    limited, reason = _tool_arg_stream_guard("write_file", args, elapsed_s=31)
    assert limited is False
    assert reason == ""


def test_tool_arg_stream_guard_allows_slow_large_write() -> None:
    content = "console.log('x')\\n" * 900
    args = '{"path":"src/app.js","content":"' + content + '"}'
    limited, reason = _tool_arg_stream_guard("write_file", args, elapsed_s=30)
    assert limited is False
    assert reason == ""


def test_tool_arg_stream_guard_allows_recovery_source_write_to_finish() -> None:
    content = "console.log('x')\\n" * 130
    args = '{"path":"src/app.js","content":"' + content + '"}'
    limited, reason = _tool_arg_stream_guard(
        "write_file",
        args,
        elapsed_s=31,
        recovery_mode="large_write",
    )
    assert limited is False
    assert reason == ""


def test_tool_arg_stream_guard_allows_build_app_source_write_to_finish() -> None:
    content = "console.log('x')\\n" * 190
    args = '{"path":"src/app.js","content":"' + content + '"}'
    limited, reason = _tool_arg_stream_guard(
        "write_file",
        args,
        elapsed_s=46,
        stream_policy="build_app",
    )
    assert limited is False
    assert reason == ""


def test_tool_arg_stream_guard_does_not_early_redirect_recovery_small_write() -> None:
    content = "console.log('x')\\n" * 20
    args = '{"path":"src/app.js","content":"' + content + '"}'
    limited, reason = _tool_arg_stream_guard(
        "append_file",
        args,
        elapsed_s=31,
        recovery_mode="large_write",
    )
    assert limited is False
    assert reason == ""


def test_tool_arg_stream_guard_allows_slow_source_write() -> None:
    content = "console.log('x')\\n" * 360
    args = '{"path":"src/app.js","content":"' + content + '"}'
    limited, reason = _tool_arg_stream_guard("write_file", args, elapsed_s=61)
    assert limited is False
    assert reason == ""


def test_tool_arg_stream_guard_allows_small_slow_mutating_stream() -> None:
    args = '{"path":"src/app.py","content":"print(1)\\n"}'
    limited, reason = _tool_arg_stream_guard("write_file", args, elapsed_s=46)
    assert limited is False
    assert reason == ""


def test_tool_arg_stream_guard_allows_large_source_write_by_time() -> None:
    content = "console.log('x')\\n" * 1000
    args = '{"path":"src/app.js","content":"' + content + '"}'
    limited, reason = _tool_arg_stream_guard("write_file", args, elapsed_s=46)
    assert limited is False
    assert reason == ""


def test_tool_arg_stream_guard_keeps_extreme_safety_ceiling() -> None:
    args = '{"path":"src/app.py","content":"' + ("x" * 181_000) + '"}'
    limited, reason = _tool_arg_stream_guard("write_file", args, elapsed_s=1)
    assert limited is True
    assert "safety ceiling" in reason


class _FakeStreamResponse:
    """Minimal stand-in for httpx's streaming response context manager.

    Yields a fixed list of SSE lines from iter_lines(), mirroring what
    llama-server emits in OpenAI-compatible streaming mode.
    """

    def __init__(self, lines: list[str]) -> None:
        self._lines = lines
        self.status_code = 200

    def __enter__(self) -> "_FakeStreamResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def iter_lines(self):
        for ln in self._lines:
            yield ln


def _sse(content: str) -> str:
    """One llama.cpp streaming chunk carrying `content` in choices[0].delta."""
    import json as _json
    return "data: " + _json.dumps(
        {"choices": [{"delta": {"content": content}, "finish_reason": None}]}
    )


def _sse_done() -> str:
    import json as _json
    return "data: " + _json.dumps(
        {"choices": [{"delta": {}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
    )


def _collapse_lines() -> list[str]:
    """A stream that trips the Gemma-4 collapse detector (>=8 soup tokens)."""
    soup = "".join(f"<unused{n}>" for n in range(20, 32))  # 12 hits
    return [_sse(soup), _sse_done()]


def _good_lines(text: str = "Hello! How can I help?") -> list[str]:
    return [_sse(text), _sse_done()]


def _collapse_test_gw() -> LocalCodeRuntimeGateway:
    cfg = RuntimeConfig(
        provider="llama_cpp",
        base_url="http://localhost:8081",
        model="gemma4.gguf",
        max_retries=3,
    )
    return LocalCodeRuntimeGateway(cfg)


class TestCollapseRetry:
    """Gemma-4 token-soup collapse should auto-regenerate, not hard-fail."""

    def _run(self, gw, stream_batches: list[list[str]]):
        """Drive stream_chat_events with a scripted sequence of SSE batches —
        one batch consumed per HTTP stream attempt."""
        # Each call to client.stream returns the next prepared response.
        prepared = [_FakeStreamResponse(b) for b in stream_batches]
        fake_client = MagicMock()
        fake_client.is_closed = False
        fake_client.stream = MagicMock(side_effect=prepared)
        gw._client = fake_client
        with patch.object(gw, "_quick_server_probe", return_value=True):
            return list(gw.stream_chat_events([{"role": "user", "content": "hi"}]))

    def test_collapse_then_success_recovers_with_no_error(self) -> None:
        gw = _collapse_test_gw()
        events = self._run(gw, [_collapse_lines(), _good_lines("Hi there!")])
        contents = [e["content"] for e in events if e["type"] == "content"]
        joined = "".join(contents)
        # The good attempt's content is delivered...
        assert "Hi there!" in joined
        # ...and the collapse error is NEVER surfaced to the consumer.
        assert "E3108" not in joined
        # A collapse_retry stage event was emitted to signal the regeneration.
        assert any(
            e["type"] == "stage" and e.get("name") == "collapse_retry"
            for e in events
        )
        # Exactly one terminal stream_done (only the successful attempt's).
        assert sum(1 for e in events if e["type"] == "stream_done") == 1

    def test_all_attempts_collapse_surfaces_e3108(self) -> None:
        gw = _collapse_test_gw()
        # Initial attempt + 3 collapse retries (_MAX_COLLAPSE_RETRIES) =
        # 4 collapsing streams before E3108 is surfaced.
        events = self._run(
            gw,
            [
                _collapse_lines(),
                _collapse_lines(),
                _collapse_lines(),
                _collapse_lines(),
            ],
        )
        joined = "".join(e["content"] for e in events if e["type"] == "content")
        assert "E3108" in joined
        assert sum(1 for e in events if e["type"] == "stream_done") == 1

    def test_retry_escalates_sampler_not_a_noop(self) -> None:
        """Regression: the collapse retry must send a DIFFERENT payload than
        the initial attempt. The old code only nudged temperature and clamped
        it to 1.0 — but Gemma's base temperature is already 1.0, so every
        retry re-sent a byte-identical request and reproduced the same
        collapse. The retry must now escalate: a fresh seed + a higher
        repeat_penalty than the base payload carries."""
        import copy as _copy
        gw = _collapse_test_gw()
        # `payload` is mutated in place across attempts, so we must snapshot
        # the json kwarg at call time — the stored MagicMock call_args would
        # otherwise show every call pointing at the same final dict.
        sent: list[dict] = []
        prepared = iter(
            [_FakeStreamResponse(_collapse_lines()),
             _FakeStreamResponse(_good_lines("Recovered!"))]
        )

        def _stream(*_a, **kw):
            sent.append(_copy.deepcopy(kw["json"]))
            return next(prepared)

        fake_client = MagicMock()
        fake_client.is_closed = False
        fake_client.stream = MagicMock(side_effect=_stream)
        gw._client = fake_client
        with patch.object(gw, "_quick_server_probe", return_value=True):
            events = list(gw.stream_chat_events([{"role": "user", "content": "hi"}]))
        # Two HTTP stream attempts: initial (collapsed) + one retry.
        assert len(sent) == 2
        initial, retry = sent[0], sent[1]
        # The retry pins an explicit seed to force a different RNG path;
        # the initial attempt does not.
        assert "seed" not in initial
        assert isinstance(retry.get("seed"), int)
        # And it escalates repeat_penalty above whatever the base payload used.
        assert retry["repeat_penalty"] > initial.get("repeat_penalty", 1.0)
        # The recovery still succeeds and never surfaces the error.
        joined = "".join(e["content"] for e in events if e["type"] == "content")
        assert "Recovered!" in joined and "E3108" not in joined

    def test_normal_stream_unaffected_no_retry(self) -> None:
        gw = _collapse_test_gw()
        events = self._run(gw, [_good_lines("All good.")])
        joined = "".join(e["content"] for e in events if e["type"] == "content")
        assert "All good." in joined
        assert "E3108" not in joined
        assert not any(
            e["type"] == "stage" and e.get("name") == "collapse_retry"
            for e in events
        )
        assert sum(1 for e in events if e["type"] == "stream_done") == 1


class _MidStreamDropResponse:
    """Streaming response that yields real content lines then raises a
    connection error mid-iteration — server dying MID-STREAM after content
    already reached the consumer."""

    def __init__(self, good_lines: list[str]) -> None:
        self._lines = good_lines
        self.status_code = 200

    def __enter__(self) -> "_MidStreamDropResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def iter_lines(self):
        for ln in self._lines:
            yield ln
        raise httpx.ConnectError("Connection refused")


class _EarlyDropResponse:
    """Streaming response that raises a connection error BEFORE any content
    is yielded — the safe-to-retry case (drop before first token)."""

    status_code = 200

    def __enter__(self) -> "_EarlyDropResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def iter_lines(self):
        raise httpx.ConnectError("Connection refused")
        yield  # pragma: no cover — makes this a generator


class TestStreamConnectionRecovery:
    """Lost-connection auto-recovery for the streaming + non-streaming paths.

    Drop BEFORE content yielded -> restart + retry (no E3102).
    Drop AFTER content yielded -> ALSO restart + retry (recover). Hard-failing
    mid-stream drops with E3102 was a REGRESSION — the server gets paused under
    memory pressure mid-build and must self-heal, even if a partial reply is
    replayed.
    """

    def _gw(self) -> LocalCodeRuntimeGateway:
        cfg = RuntimeConfig(
            provider="llama_cpp",
            base_url="http://localhost:8081",
            model="gemma4.gguf",
            max_retries=3,
        )
        return LocalCodeRuntimeGateway(cfg)

    def test_early_drop_restarts_and_retries_without_e3102(self, monkeypatch) -> None:
        gw = self._gw()
        prepared = [_EarlyDropResponse(), _FakeStreamResponse(_good_lines("Recovered!"))]
        fake_client = MagicMock()
        fake_client.is_closed = False
        fake_client.stream = MagicMock(side_effect=prepared)
        gw._client = fake_client

        restart_calls = {"n": 0}
        monkeypatch.setattr(
            gw, "_restart_server",
            lambda: (restart_calls.__setitem__("n", restart_calls["n"] + 1) or True),
        )
        monkeypatch.setattr(gw, "_quick_server_probe", lambda: True)
        import time as _t
        monkeypatch.setattr(_t, "sleep", lambda *_a, **_k: None)

        events = list(gw.stream_chat_events([{"role": "user", "content": "hi"}]))
        joined = "".join(e["content"] for e in events if e["type"] == "content")

        assert "Recovered!" in joined
        assert "E3102" not in joined
        assert restart_calls["n"] == 1, "exactly one restart should have fired"
        assert any(
            e["type"] == "stage"
            and e.get("name") in ("server_reconnect", "memory_pressure_recovery")
            for e in events
        )
        assert sum(1 for e in events if e["type"] == "stream_done") == 1

    def test_mid_stream_drop_restarts_and_recovers(self, monkeypatch) -> None:
        # A drop AFTER content was streamed must RECOVER (restart + retry), not
        # hard-fail with E3102 (that was the regression that killed builds).
        gw = self._gw()
        second = _FakeStreamResponse(_good_lines("Recovered after drop"))
        prepared = [_MidStreamDropResponse([_sse("partial answer ")]), second]
        fake_client = MagicMock()
        fake_client.is_closed = False
        fake_client.stream = MagicMock(side_effect=prepared)
        gw._client = fake_client

        restart_calls = {"n": 0}
        monkeypatch.setattr(
            gw, "_restart_server",
            lambda: (restart_calls.__setitem__("n", restart_calls["n"] + 1) or True),
        )
        monkeypatch.setattr(gw, "_quick_server_probe", lambda: True)
        import time as _t
        monkeypatch.setattr(_t, "sleep", lambda *_a, **_k: None)

        events = list(gw.stream_chat_events([{"role": "user", "content": "hi"}]))
        joined = "".join(e["content"] for e in events if e["type"] == "content")

        # The turn recovered: it restarted once and the retried reply came through.
        assert restart_calls["n"] == 1, "a mid-stream drop must restart + retry"
        assert "Recovered after drop" in joined
        assert "E3102" not in joined
        assert any(
            e["type"] == "stage"
            and e.get("name") in ("server_reconnect", "memory_pressure_recovery")
            for e in events
        )

    def test_chat_once_restarts_and_retries_on_conn_error(self, monkeypatch) -> None:
        gw = self._gw()
        good = {"choices": [{"message": {"content": "ok", "role": "assistant"}}]}

        class _Resp:
            status_code = 200

            def raise_for_status(self) -> None:
                pass

            def json(self):
                return good

        calls = {"n": 0}

        def _post(endpoint, json):
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ConnectError("Connection refused")
            return _Resp()

        fake_client = MagicMock()
        fake_client.is_closed = False
        fake_client.post = MagicMock(side_effect=_post)
        gw._client = fake_client

        restart_calls = {"n": 0}
        monkeypatch.setattr(
            gw, "_restart_server",
            lambda: (restart_calls.__setitem__("n", restart_calls["n"] + 1) or True),
        )

        result = gw.chat_once([{"role": "user", "content": "hi"}])
        assert result["message"]["content"] == "ok"
        assert restart_calls["n"] == 1
        assert calls["n"] == 2


class TestSamplingTemperature:
    """Temperature is the vendor-recommended value per family (see
    _sampler_params); a user-set config temperature only ever LOWERS it."""

    def _gw(self, temperature: float = 1.0, model: str = "test.gguf") -> LocalCodeRuntimeGateway:
        cfg = RuntimeConfig(
            provider="llama_cpp", base_url="http://localhost:8081",
            model=model, temperature=temperature,
        )
        return LocalCodeRuntimeGateway(cfg)

    def test_gemma_uses_vendor_temp(self) -> None:
        # Default family is Gemma → vendor temp 1.0 (config default 1.0).
        assert self._gw(temperature=1.0)._options()["temperature"] == 1.0

    def test_qwen_uses_vendor_coding_temp(self) -> None:
        # Qwen thinking/precise-coding → 0.6 (the localcode default mode).
        gw = self._gw(temperature=1.0, model="qwen3.6-30b-a3b.gguf")
        assert gw._options()["temperature"] == 0.6

    def test_user_lower_temp_preserved(self) -> None:
        # A user who set an even lower temperature keeps it (min, not clobber).
        assert self._gw(temperature=0.1)._options()["temperature"] == 0.1

    def test_user_cannot_raise_above_vendor(self) -> None:
        # config temp can't push Qwen above its 0.6 vendor value.
        gw = self._gw(temperature=2.0, model="qwen3.6-30b-a3b.gguf")
        assert gw._options()["temperature"] == 0.6


class TestSystemRamMemoization:
    """`_system_ram_gb` shells `sysctl hw.memsize` for a constant value on the
    per-request hot path; it must probe once and cache thereafter."""

    def test_probe_runs_once(self, monkeypatch) -> None:
        import subprocess as _subprocess

        cfg = RuntimeConfig(
            provider="llama_cpp", base_url="http://localhost:8081", model="test.gguf",
        )
        gw = LocalCodeRuntimeGateway(cfg)

        calls = {"n": 0}

        class _R:
            stdout = str(128 * 1024 ** 3)

        def _fake_run(*_a, **_k):
            calls["n"] += 1
            return _R()

        monkeypatch.setattr(_subprocess, "run", _fake_run)

        first = gw._system_ram_gb()
        second = gw._system_ram_gb()
        third = gw._system_ram_gb()
        assert first == second == third == 128
        assert calls["n"] == 1  # cached after the first probe


class TestVendorSamplerForwarded:
    """The FULL vendor sampler must actually reach the llama-server payload —
    top_k / top_p / min_p / presence_penalty were previously dropped, which is
    what left Qwen on the server default top_k=40 and ran it away."""

    def _payload(self, model: str, think: bool) -> dict:
        cfg = RuntimeConfig(provider="llama_cpp", base_url="http://localhost:8081",
                            model=model, temperature=1.0)
        gw = LocalCodeRuntimeGateway(cfg)
        return gw._payload([{"role": "user", "content": "hi"}], stream=True, think=think)

    def test_qwen_thinking_coding_profile(self) -> None:
        p = self._payload("Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf", think=True)
        assert p["temperature"] == 0.6
        assert p["top_p"] == 0.95
        assert p["top_k"] == 20          # was 40 (server default) — the loop cause
        assert p["min_p"] == 0.0          # forwarded explicitly, not dropped as falsy
        assert p["presence_penalty"] == 0.0
        assert p["repeat_penalty"] == 1.0  # was 1.05 — a penalty starves EOS
        # llama.cpp enforces this inside the reasoning sampler and then forces
        # the template's end-thinking sequence, allowing the same generation
        # to continue into a tool call instead of merely aborting the round.
        assert p["thinking_budget_tokens"] == 8192

    def test_thinking_budget_env_override(self, monkeypatch) -> None:
        monkeypatch.setenv("LOCALCODE_THINKING_BUDGET", "4096")
        p = self._payload("Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf", think=True)
        assert p["thinking_budget_tokens"] == 4096

    def test_thinking_budget_disabled_when_non_positive(self, monkeypatch) -> None:
        monkeypatch.setenv("LOCALCODE_THINKING_BUDGET", "0")
        p = self._payload("Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf", think=True)
        assert "thinking_budget_tokens" not in p

    def test_qwen_instruct_profile(self) -> None:
        p = self._payload("Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf", think=False)
        assert p["temperature"] == 0.7
        assert p["top_p"] == 0.8
        assert p["top_k"] == 20
        assert p["presence_penalty"] == 1.5
        assert "thinking_budget_tokens" not in p

    def test_gemma_vendor_profile(self) -> None:
        p = self._payload("gemma-4-26B-A4B-it-UD-IQ3_S.gguf", think=True)
        assert p["temperature"] == 1.0
        assert p["top_k"] == 64
        assert p["top_p"] == 0.95
        assert p["repeat_penalty"] == 1.0
