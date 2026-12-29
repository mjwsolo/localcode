from __future__ import annotations

from localcode.models import infer_profile_from_model, resolve_profile
from localcode.models_catalog import (
    CHOICES,
    _parse_total_active_b,
    by_key,
    estimate_decode_tok_s,
)


def test_diffusiongemma_catalog_entry_uses_release_gguf() -> None:
    choice = by_key("diffusiongemma")

    assert choice is not None
    assert choice.name == "Gemma 4 Diffusion 26B-A4B (Q4)"
    assert choice.hf_repo == "unsloth/diffusiongemma-26B-A4B-it-GGUF"
    assert choice.filename == "diffusiongemma-26B-A4B-it-Q4_K_M.gguf"
    assert choice.size_gb == 16.81
    assert choice.active_params == "4B (adaptive diffusion MoE)"
    assert choice.architecture == "diffusion_gemma"
    assert choice.license == "Apache 2.0"
    assert choice.humaneval_pass_at_1 is None
    assert not choice.supports_vision
    assert "diffusion" in choice.notes.lower()


def test_north_mini_code_catalog_entry() -> None:
    # North-Mini-Code is served via a dedicated llama-server built from
    # llama.cpp PR #24260 (cohere2moe), so it's a real catalog model again.
    choice = by_key("north-mini-code")
    assert choice is not None
    assert choice.hf_repo == "unsloth/North-Mini-Code-1.0-GGUF"
    assert choice.filename == "North-Mini-Code-1.0-UD-Q4_K_M.gguf"
    assert choice.architecture == "cohere2_moe"


def test_new_models_are_available_in_model_picker_order() -> None:
    keys = [choice.key for choice in CHOICES]

    assert "diffusiongemma" in keys
    assert "north-mini-code" in keys
    assert keys.index("gemma") < keys.index("diffusiongemma") < keys.index("north-mini-code")


def test_diffusiongemma_profile_and_aliases() -> None:
    profile = resolve_profile("diffusiongemma", None)

    assert profile.key == "diffusiongemma-26b-moe"
    assert profile.default_model == "diffusiongemma26b-q4"
    assert profile.family == "diffusiongemma"
    assert profile.tool_strategy == "prompt"
    assert profile.supports_native_system is False
    assert infer_profile_from_model("unsloth/diffusiongemma-26B-A4B-it-Q4_K_M.gguf") == profile


def test_north_mini_code_profile_and_aliases() -> None:
    profile = resolve_profile("north-mini-code", None)

    assert profile.key == "north-mini-code-30b-moe"
    assert profile.default_model == "north-mini-code-q4"
    assert profile.family == "cohere2_moe"
    assert profile.tool_strategy == "prompt"
    assert profile.supports_native_system is False
    assert infer_profile_from_model("unsloth/North-Mini-Code-1.0-UD-Q4_K_M.gguf") == profile


# ---------------------------------------------------------------------------
# Capability surface tests
# ---------------------------------------------------------------------------

# Expected per-key vision capability. Vision is declared iff the entry ships an
# mmproj sidecar; this is the contract the runtime relies on.
_EXPECTED_VISION = {
    "gemma": True,
    "gemma-q2": True,
    "gemma-12b": True,
    "gemma-12b-bf16": True,
    "qwen": True,
    "gemma-q8": True,
    "qwen-q8": True,
    "qwen38": True,
    "qwen38-q8": True,
    "muse-glimmer": True,
    "diffusiongemma": False,
    "north-mini-code": False,
    "kolibri": False,
    "nemochonk-nano": True,
    "nemochonk-nano-q8": True,
    "muse-glimmer-1.5": True,
    "muse-glimmer-1.5-q8": True,
    "flint": False,
    "flint-q8": False,
    "flint-1.1": False,
    "flint-1.1-q8": False,
    "qwen4": True,
    "qwen4-q2": True,
    "qwen4-iq2xs": True,
    "deepseek-v4-flash": True,
    "deepseek-v4.1-flash": True,
    "inkling-2-mini": True,
    "inkling-2-mini-q8": True,
    "openjev": True,
}


class TestCapabilitySurface:
    def test_every_catalog_entry_has_expected_vision(self) -> None:
        for choice in CHOICES:
            assert choice.key in _EXPECTED_VISION, (
                f"new catalog entry {choice.key!r} missing from _EXPECTED_VISION "
                "— add its expected vision flag"
            )
            assert choice.supports_vision is _EXPECTED_VISION[choice.key], (
                f"{choice.key} vision={choice.supports_vision}, "
                f"expected {_EXPECTED_VISION[choice.key]}"
            )

    def test_vision_derived_from_mmproj(self) -> None:
        # supports_vision must stay equivalent to the original inference.
        for choice in CHOICES:
            assert choice.supports_vision == (choice.mmproj_filename is not None)

    def test_vision_models_have_mmproj_path(self) -> None:
        for choice in CHOICES:
            if choice.supports_vision:
                assert choice.mmproj_path is not None
            else:
                assert choice.mmproj_path is None

    def test_audio_in_out_default_true_for_all(self) -> None:
        # Audio is hardware-gated (voice.py), not model-gated — every entry
        # declares both audio capabilities.
        for choice in CHOICES:
            assert choice.supports_audio_in is True
            assert choice.supports_audio_out is True

    def test_capabilities_rollup_matches_properties(self) -> None:
        for choice in CHOICES:
            expected = set()
            if choice.supports_vision:
                expected.add("vision")
            if choice.supports_thinking:
                expected.add("thinking")
            expected.add("audio_in")
            expected.add("audio_out")
            assert choice.capabilities == frozenset(expected)

    def test_vision_entry_capability_set(self) -> None:
        gemma = by_key("gemma")
        assert gemma is not None
        assert gemma.capabilities == frozenset(
            {"vision", "thinking", "audio_in", "audio_out"}
        )

    def test_text_only_entry_capability_set(self) -> None:
        # diffusiongemma is text-only. Measured 2026-09-06 (dev/thinking_matrix.py
        # on the bundled server): it DOES emit a hidden-reasoning channel
        # (52-90 tokens of reasoning_content on a one-line probe) and the
        # standard server switch (--reasoning off --reasoning-budget 0) silences
        # it to 4 tokens — so its policy is the server switch, like every other
        # model, and "thinking" is a real capability. north-mini-code is
        # text-only and supports thinking too.
        diff = by_key("diffusiongemma")
        assert diff is not None
        assert diff.capabilities == frozenset({"thinking", "audio_in", "audio_out"})
        assert "vision" not in diff.capabilities

        nmc = by_key("north-mini-code")
        assert nmc is not None
        assert nmc.capabilities == frozenset({"thinking", "audio_in", "audio_out"})
        assert "vision" not in nmc.capabilities

    def test_thinking_support_gated_by_reasoning_control(self) -> None:
        # Measured 2026-09-06 (dev/thinking_matrix.py): every shipped catalog
        # model, DiffusionGemma included, has a hidden-reasoning channel that
        # the standard server switch controls. Only an explicit
        # reasoning_control="none" entry lacks /thinking.
        for choice in CHOICES:
            assert choice.supports_thinking is (choice.reasoning_control != "none"), (
                f"{choice.key} ({choice.architecture}) "
                f"supports_thinking={choice.supports_thinking}"
            )


# ---------------------------------------------------------------------------
# estimate_decode_tok_s and _parse_total_active_b tests
# ---------------------------------------------------------------------------

M5_MAX_BW = 614.0  # GB/s — confirmed Apple spec


class TestParseTotalActiveB:
    def test_moe_hyphen_separator(self) -> None:
        assert _parse_total_active_b("Gemma 4 26B-A4B") == (26.0, 4.0)

    def test_moe_decimal_total(self) -> None:
        total, active = _parse_total_active_b("Qwen 3.6 35B-A3B")
        assert total == 35.0
        assert active == 3.0

    def test_dense_single_b(self) -> None:
        total, active = _parse_total_active_b("Gemma 4 12B")
        assert total == active == 12.0

    def test_north_mini_moe(self) -> None:
        total, active = _parse_total_active_b("North-Mini-Code 1.0 30B-A3B")
        assert total == 30.0
        assert active == 3.0

    def test_unknown_returns_zeros(self) -> None:
        assert _parse_total_active_b("no-size-here") == (0.0, 0.0)


class TestEstimateDecodeTokS:
    def test_returns_none_for_zero_size(self) -> None:
        assert estimate_decode_tok_s(0.0, "Gemma 4 26B-A4B", M5_MAX_BW) is None

    def test_returns_none_for_zero_bandwidth(self) -> None:
        assert estimate_decode_tok_s(11.2, "Gemma 4 26B-A4B", 0.0) is None

    def test_moe_tiny_active_does_not_exceed_sane_ceiling(self) -> None:
        # Qwen 3.6 35B-A3B IQ2_M: very small active fraction — should not
        # show 150+ tok/s even on the fastest chip (M5 Max at 614 GB/s).
        result = estimate_decode_tok_s(10.7, "Qwen 3.6 35B-A3B", M5_MAX_BW)
        assert result is not None
        assert result <= 100, f"Qwen IQ2 at 614 GB/s predicted {result} tok/s — unrealistically high"

    def test_moe_quants_monotonic_with_size(self) -> None:
        # Larger quants (same model) must be slower, not faster.
        iq3 = estimate_decode_tok_s(11.2, "Gemma 4 26B-A4B", M5_MAX_BW)
        q8 = estimate_decode_tok_s(28.0, "Gemma 4 26B-A4B", M5_MAX_BW)
        assert iq3 is not None and q8 is not None
        assert iq3 > q8, f"IQ3 ({iq3}) should be faster than Q8 ({q8})"

    def test_dense_slower_than_moe_same_bandwidth(self) -> None:
        # Dense 12B Q4 has no active-param discount → slower than MoE IQ3.
        dense = estimate_decode_tok_s(7.37, "Gemma 4 12B", M5_MAX_BW)
        moe_iq3 = estimate_decode_tok_s(11.2, "Gemma 4 26B-A4B", M5_MAX_BW)
        assert dense is not None and moe_iq3 is not None
        assert dense < moe_iq3, (
            f"Dense 12B Q4 ({dense}) should be slower than MoE IQ3 ({moe_iq3})"
        )

    def test_scales_with_bandwidth(self) -> None:
        # Higher bandwidth → higher tok/s for the same model.
        low = estimate_decode_tok_s(11.2, "Gemma 4 26B-A4B", 200.0)
        high = estimate_decode_tok_s(11.2, "Gemma 4 26B-A4B", M5_MAX_BW)
        assert low is not None and high is not None
        assert high > low, f"614 GB/s ({high}) should beat 200 GB/s machine ({low})"

    def test_moe_spread_is_sane(self) -> None:
        # For MoE the quant-to-quant ratio should be modest — NOT 5x.
        # IQ2 vs Q8 on the same model family should be under 2x.
        iq2 = estimate_decode_tok_s(10.7, "Qwen 3.6 35B-A3B", M5_MAX_BW)
        q8 = estimate_decode_tok_s(38.5, "Qwen 3.6 35B-A3B", M5_MAX_BW)
        assert iq2 is not None and q8 is not None
        ratio = iq2 / q8
        assert ratio < 2.5, (
            f"Qwen IQ2/Q8 ratio {ratio:.2f}x is too large — "
            f"MoE decode should be flatter (got IQ2={iq2}, Q8={q8})"
        )

    def test_gemma_iq3_ballpark_m5_max(self) -> None:
        # Anchor: measured ~83 tok/s at 614 GB/s (IQ3_S + TurboQuant KV).
        # We allow ±20 tok/s since this is a rough estimate.
        result = estimate_decode_tok_s(11.2, "Gemma 4 26B-A4B", M5_MAX_BW)
        assert result is not None
        assert 60 <= result <= 105, (
            f"Gemma IQ3 estimated {result} tok/s at 614 GB/s — expected 60-105 range"
        )



def test_kolibri_catalog_entry_is_pinned_and_never_auto_recommended() -> None:
    from localcode.models_catalog import _NO_AUTO_RECOMMEND_ARCHS, group_for_filename, recommend
    from localcode.model_families import ModelFamily, infer_family_from_profile

    choice = by_key("kolibri")
    assert choice is not None
    assert choice.architecture == "kolibri1"
    # a community quant: must be pinned to a revision AND a digest, never `main`
    assert choice.revision != "main" and len(choice.revision) == 40
    assert choice.sha256 and len(choice.sha256) == 64
    assert choice.size_bytes == 47454113472
    assert choice.reasoning_control == "chat_template"  # the standard server switch
    assert not choice.supports_vision

    # experimental architecture: no RAM tier may land a first-run user on it
    assert "kolibri1" in _NO_AUTO_RECOMMEND_ARCHS
    for ram in (16, 32, 64, 96, 128, 192, 512):
        assert recommend(ram).key != "kolibri"

    # browsed quants of the repo resolve to the group, and the family adapter is Qwen-style
    g = group_for_filename("Kolibri-1-Q4_K_M.gguf")
    assert g is not None and g.architecture == "kolibri1"
    assert infer_family_from_profile("kolibri-1-q4") == ModelFamily.QWEN


def test_openjev_is_pinned_listed_with_quants_and_never_auto_recommended() -> None:
    from localcode.models_catalog import group_for_filename, recommend
    from localcode.model_families import ModelFamily, infer_family_from_profile

    choice = by_key("openjev")
    assert choice is not None
    assert choice.architecture == "qwen35"
    assert choice.revision != "main" and len(choice.revision) == 40
    assert choice.sha256 and len(choice.sha256) == 64
    assert choice.size_bytes == 18973872288
    assert choice.supports_vision
    # the licence restriction must be visible wherever the entry is shown
    assert "non-commercial" in choice.license.lower()
    assert "decision" in choice.name.lower()

    # a decision model shares qwen35 with Qwen 3.8, so it is excluded by key
    for ram in (16, 32, 64, 96, 128, 192, 512):
        assert recommend(ram).key != "openjev"

    # the other quants in the repo resolve to the group
    for quant in ("OpenJev-Q8_0.gguf", "OpenJev-BF16.gguf"):
        g = group_for_filename(quant)
        assert g is not None and g.key == "openjev"
    assert infer_family_from_profile("openjev-q4") == ModelFamily.QWEN


def test_drafters_are_pinned_and_attached_to_every_quant_of_their_model():
    """A vendor-trained drafter ships with the model: exact size and sha256
    like a model, same file on every quant and on browsed quants of the group."""
    from localcode.models_catalog import CHOICES, DRAFTERS, MODEL_GROUPS, choice_for_quant

    for d in DRAFTERS:
        assert d.spec_type in {"draft-mtp", "draft-dflash", "draft-dflash2", "draft-dspark"}
        assert len(d.sha256) == 64 and d.size_bytes > 100_000_000
        assert abs(d.size_bytes / 1e9 - d.size_gb) < 0.05
        assert "/" not in d.filename  # local name is flat and unique
    assert len({d.filename for d in DRAFTERS}) == len(DRAFTERS)
    with_drafter = {c.key: c.drafter.filename for c in CHOICES if c.drafter}
    assert with_drafter == {
        "inkling-2-mini": "dspark-Inkling-2-Mini-Q8_0.gguf",
        "inkling-2-mini-q8": "dspark-Inkling-2-Mini-Q8_0.gguf",
        "gemma": "mtp-gemma-4-26B-A4B-it-Q8_0.gguf", "gemma-q8": "mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        "gemma-q2": "mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        "gemma-12b": "mtp-gemma-4-12b-it-Q8_0.gguf", "gemma-12b-bf16": "mtp-gemma-4-12b-it-Q8_0.gguf",
        "qwen": "dflash-Qwen3.6-35B-A3B-Q8_0.gguf", "qwen-q8": "dflash-Qwen3.6-35B-A3B-Q8_0.gguf",
        "muse-glimmer": "dflash2-Muse-Glimmer-30B-Q4_K_M.gguf",
        "muse-glimmer-1.5": "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        "muse-glimmer-1.5-q8": "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        "nemochonk-nano": "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
        "nemochonk-nano-q8": "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
        "qwen4": "mtp-Qwen4-35B-A3B-Q8_0.gguf", "qwen4-q2": "mtp-Qwen4-35B-A3B-Q8_0.gguf",
    }
    # Qwen 3.8 carries its head in the GGUF; the others have no vendor drafter.
    assert all(c.drafter is None for c in CHOICES if c.key in {"qwen38", "qwen38-q8", "kolibri", "openjev", "north-mini-code", "diffusiongemma"})
    g = next(g for g in MODEL_GROUPS if g.key == "gemma-4-12b")
    assert choice_for_quant(g, "gemma-4-12b-it-UD-IQ2_M.gguf", 4.2).drafter is g.drafter
    # Qwen4's quants also carry an older MTP layer; the separate retrained head wins on every quant.
    g = next(g for g in MODEL_GROUPS if g.key == "qwen-4-35b-a3b")
    assert g.drafter is not None and g.drafter.filename == "mtp-Qwen4-35B-A3B-Q8_0.gguf"


def test_retired_sidecars_are_names_nothing_current_uses(tmp_path):
    from localcode import bootstrap
    from localcode.models_catalog import CHOICES, DRAFTERS, RETIRED_SIDECARS

    live = {d.filename for d in DRAFTERS} | {c.filename for c in CHOICES} | {c.mmproj_filename for c in CHOICES if c.mmproj_filename}
    assert RETIRED_SIDECARS and not (set(RETIRED_SIDECARS) & live)
    for name in RETIRED_SIDECARS:   # only sidecars are ever retired, never a model
        assert name.startswith(("mtp-", "dflash"))
    # Only exact retired names are removed; models and current drafters stay.
    keep = tmp_path / DRAFTERS[0].filename
    keep.write_bytes(b"x")
    model = tmp_path / "Some-Model-Q4_K_M.gguf"
    model.write_bytes(b"x")
    for name in RETIRED_SIDECARS:
        (tmp_path / name).write_bytes(b"old")
    assert sorted(bootstrap.remove_retired_sidecars(tmp_path)) == sorted(RETIRED_SIDECARS)
    assert keep.exists() and model.exists()
    assert not any((tmp_path / n).exists() for n in RETIRED_SIDECARS)
    assert bootstrap.remove_retired_sidecars(tmp_path) == []   # idempotent
    assert bootstrap.remove_retired_sidecars(tmp_path / "missing") == []


def test_ram_probe_honours_the_eval_knob(monkeypatch):
    from localcode import models_catalog as mc

    monkeypatch.setenv("LOCALCODE_RAM_GB", "16")
    assert mc._system_ram_gb() == 16
    monkeypatch.setenv("LOCALCODE_RAM_GB", "junk")
    assert mc._system_ram_gb() >= 1 and mc._forced_ram_gb() is None   # ignored, real probe used
    monkeypatch.delenv("LOCALCODE_RAM_GB")
    assert mc._forced_ram_gb() is None


def test_flint_1_1_files_map_to_their_own_group() -> None:
    # "flint-v1.1-..." also starts with "flint": the 1.1 group must win.
    from localcode.models_catalog import by_filename, group_for_filename
    assert group_for_filename("flint-v1.1-UD-IQ2_XXS.gguf").key == "flint-1.1"
    assert group_for_filename("flint-UD-IQ2_XXS.gguf").key == "flint"
    assert by_filename("flint-v1.1-UD-Q4_K_XL.gguf").key == "flint-1.1"
    assert by_filename("flint-v1.1-Q8_0.gguf").key == "flint-1.1-q8"
    for key in ("flint-1.1", "flint-1.1-q8"):
        choice = next(c for c in CHOICES if c.key == key)
        assert choice.reasoning_control == "always"
        assert choice.architecture == "flint"


def test_qwen4_is_sharded_and_not_yet_a_default() -> None:
    from localcode.models_catalog import by_filename, group_for_filename, recommend
    assert group_for_filename("Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf").key == "qwen-4-35b-a3b"
    assert group_for_filename("Qwen3.6-35B-A3B-UD-IQ2_M.gguf").key == "qwen-3.6-35b-a3b"
    for key, fname in (("qwen4", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
                       ("qwen4-q2", "Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf")):
        choice = by_filename(fname)
        assert choice.key == key
        assert choice.architecture == "qwen4exp"
        assert len(choice.shards) == 2 and sum(b for _, b in choice.shards) == choice.size_bytes
        # Thinking goes off through the server switch, which the template maps to effort "off".
        assert choice.reasoning_control in ("chat_template", "server")
    for ram in (16, 24, 32, 48, 64, 96, 128):
        assert not recommend(ram).key.startswith("qwen4")


def test_qwen4_is_unsloth_only() -> None:
    """Owner decision 2026-12-17: Unsloth's quants only. ISTA-DASLab's GSQ-RCO quants (0.6.0) are gone."""
    from localcode.models_catalog import CHOICES, MODEL_GROUPS, by_filename, by_key, group_for_filename, recommend
    qwen4 = [c for c in CHOICES if c.architecture == "qwen4exp"] + [g for g in MODEL_GROUPS if g.architecture == "qwen4exp"]
    assert qwen4 and {c.hf_repo for c in qwen4} == {"unsloth/Qwen4-35B-A3B-GGUF"}
    assert by_key("qwen4-ista-q2") is None
    c = by_key("qwen4-iq2xs")
    assert c.filename == "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
    assert c.revision == "61e125a455b30ec3f2c024c3dc241c12587fad19"   # Dynamic v3.5
    assert c.sha256 == "b8c795d710b3c5c52a2546948237c2816d2b968ac1555ff6e357e85b265fbbad"
    assert c.shards == (("UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf", 12999819360),
                        ("UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf", 11520258240))
    assert sum(b for _, b in c.shards) == c.size_bytes and abs(c.size_bytes / 1e9 - c.size_gb) < 0.05
    # Every UD quant's part 2 is the same per-layer table.
    assert {ch.shards[-1][1] for ch in CHOICES if ch.architecture == "qwen4exp"} == {11520258240}
    assert by_filename(c.filename) is c
    for ram in (16, 24, 32, 48, 64, 96, 128):
        assert not recommend(ram).key.startswith("qwen4")
    # A Mac that downloaded 0.6.0's ISTA quant keeps a working model: its files fall under the Unsloth
    # group (same name prefix), with the drafter and the BF16 projector that release fetched with it.
    old = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
    assert group_for_filename(old).key == "qwen-4-35b-a3b"
    minted = by_filename(old)
    assert minted.architecture == "qwen4exp" and minted.drafter is not None
    assert "mmproj-Qwen4-35B-A3B-BF16.gguf" in minted.mmproj_previous
    assert all("mmproj-Qwen4-35B-A3B-BF16.gguf" in ch.mmproj_previous for ch in CHOICES if ch.architecture == "qwen4exp")


def test_qwen4_iq2xs_drafts_with_its_own_head() -> None:
    """Unsloth's quants since 2026-12-07 carry the retrained MTP head, so UD-IQ2_XS comes without the 2 GB file:
    not downloaded with it, not counted in its size, not loaded. Other quants keep the group's drafter."""
    from localcode.models_catalog import by_group, by_key, choice_for_quant, drafter_for
    g = by_group("qwen-4-35b-a3b")
    c = by_key("qwen4-iq2xs")
    assert c.drafter is None and g.drafter is not None
    assert drafter_for(g, c.filename) is None
    assert choice_for_quant(g, c.filename, c.size_gb, c.shards).drafter is None
    assert drafter_for(g, "Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf") is g.drafter
    assert drafter_for(g, "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf") is g.drafter


def test_runtime_uses_the_built_in_head_for_iq2xs(tmp_path, monkeypatch) -> None:
    from localcode import models_catalog
    from localcode.models_catalog import by_key, DRAFTER_QWEN4
    from localcode.runtime import LocalCodeRuntimeGateway
    monkeypatch.setattr(models_catalog, "model_dir", lambda: tmp_path)
    (tmp_path / DRAFTER_QWEN4.filename).write_bytes(b"")
    import os
    os.truncate(tmp_path / DRAFTER_QWEN4.filename, DRAFTER_QWEN4.size_bytes)   # sparse, exact size
    gw = LocalCodeRuntimeGateway.__new__(LocalCodeRuntimeGateway)
    assert gw._catalog_drafter_path(str(tmp_path / by_key("qwen4-iq2xs").filename)) is None
    got = gw._catalog_drafter_path(str(tmp_path / by_key("qwen4-q2").filename))
    assert got is not None and got[0] is DRAFTER_QWEN4
