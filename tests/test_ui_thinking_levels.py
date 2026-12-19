"""Thinking levels follow what the loaded model's server reports (ui/thinking_levels.py).

Caps below are the /props chat_template_caps measured on the bundled server, 2026-12-13.
"""
from localcode.ui.thinking_levels import thinking_levels

QWEN4 = {"supports_reasoning_effort": True, "reasoning_effort_levels": ["low", "high", "xhigh"]}
QWEN38 = {"supports_reasoning_effort": True, "reasoning_effort_levels": ["low", "medium", "xhigh"]}
INKLING = {"reasoning_effort_levels": ["none", "minimal", "low", "medium", "high", "max"]}
MUSE = {"reasoning_effort_levels": ["none", "minimal", "low", "medium", "high", "xhigh", "max"]}
GEMMA = {"supports_reasoning_effort": False, "reasoning_effort_levels": []}


def test_effort_models_offer_their_own_levels_without_none():
    assert thinking_levels(QWEN4, "server") == {"control": "effort", "levels": ["low", "high", "xhigh"], "off": True}
    assert thinking_levels(QWEN38, "server")["levels"] == ["low", "medium", "xhigh"]
    assert thinking_levels(INKLING, "reasoning_effort")["levels"] == ["minimal", "low", "medium", "high", "max"]


def test_on_off_models_offer_only_on():
    assert thinking_levels(GEMMA, "server") == {"control": "budget", "levels": ["on"], "off": True}
    assert thinking_levels(None, "chat_template")["control"] == "budget"


def test_a_model_that_always_reasons_cannot_be_switched_off():
    muse = thinking_levels(MUSE, "always")
    assert muse["off"] is False and muse["levels"][-1] == "max"
    assert thinking_levels(GEMMA, "always") == {"control": "none", "levels": [], "off": False}


def test_models_that_cannot_think_offer_nothing():
    assert thinking_levels(QWEN4, "none") == {"control": "none", "levels": [], "off": True}


def test_uncatalogued_models_need_a_thinking_switch_in_their_template():
    assert thinking_levels(GEMMA, "", "{% if enable_thinking %}<think>{% endif %}")["control"] == "budget"
    assert thinking_levels(GEMMA, "", "{{ messages }}")["control"] == "none"


def test_the_servers_report_decides_whether_thinking_turns_off():
    nemochonk = {"reasoning_effort_levels": ["low", "high", "max"], "supports_thinking_off": False}
    assert thinking_levels(nemochonk, "chat_template") == {"control": "effort", "levels": ["low", "high", "max"], "off": False}
    assert thinking_levels(nemochonk, "")["off"] is False
    assert thinking_levels({**QWEN4, "supports_thinking_off": True}, "chat_template")["off"] is True
    # A template that takes any level name says "none" works; the catalog knows the model thinks anyway.
    assert thinking_levels({**MUSE, "supports_thinking_off": True}, "always")["off"] is False


def test_a_model_without_thinking_is_not_called_always_thinking():
    plain = {"reasoning_effort_levels": [], "supports_thinking_off": False}
    assert thinking_levels(plain, "", "{{ messages }}") == {"control": "none", "levels": [], "off": True}
