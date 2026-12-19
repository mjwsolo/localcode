"""A model with no thinking-off level gets its lowest level when thinking is off.

`--reasoning off --reasoning-budget 0` left NemoChonk at its default effort (high) with the
thought cut at zero tokens, and the thought leaked into the reply as a loop (0.6.0rc6). Muse
Glimmer 1.5 got no level at all and thought at its own default, xhigh. Which models this covers
is read from the GGUF's template, not from a name.
"""
import json

import pytest

from localcode.ui import server_cmd

NEMOCHONK = "{%- set effort = reasoning_effort | default('high', true) -%}{%- if effort not in ['low', 'high', 'max'] -%}"
GLIMMER_15 = "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}{% if x is none %}"
GLIMMER_10 = "{%- set rs = reasoning_strength if reasoning_strength is defined else 'high' -%}"
QWEN4 = "{%- if enable_thinking and reasoning_effort == 'off' -%}"
NORTH = '{%- set reasoning = false if reasoning_effort | lower == "none" else true -%}'
FLINT = "{{ messages }}<think>"


def _cmd(tmp_path, monkeypatch, name, template, mode=None):
    monkeypatch.delenv("LOCALCODE_INTERNAL_THINKING_MODE", raising=False)
    if mode:
        monkeypatch.setenv("LOCALCODE_INTERNAL_THINKING_MODE", mode)
    monkeypatch.setattr(server_cmd, "_gguf_template", lambda path: template)
    gguf = tmp_path / name
    gguf.write_bytes(b"GGUF")
    return server_cmd.server_command(str(gguf), 18999)


def _kwargs(cmd):
    return json.loads(cmd[cmd.index("--chat-template-kwargs") + 1]) if "--chat-template-kwargs" in cmd else {}


@pytest.mark.parametrize("name,template,expected", [
    ("NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf", NEMOCHONK, {"reasoning_effort": "low"}),
    ("someone-mistral-5-finetune.gguf", NEMOCHONK, {"reasoning_effort": "low"}),
    ("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", GLIMMER_15, {"reasoning_effort": "low"}),
    ("Muse-Glimmer-30B-UD-Q4_K_XL.gguf", GLIMMER_10, {"reasoning_strength": "low"}),
])
def test_off_is_the_lowest_level_for_a_model_that_always_thinks(tmp_path, monkeypatch, name, template, expected):
    cmd = _cmd(tmp_path, monkeypatch, name, template)
    assert _kwargs(cmd) == expected
    assert "--reasoning-budget" not in cmd
    assert cmd[cmd.index("--reasoning-format") + 1] == "auto"


@pytest.mark.parametrize("name,template", [
    ("gemma-4-12b-it-UD-Q4_K_XL.gguf", "{% if enable_thinking %}"),
    ("Qwen4-35B-A3B-UD-Q4_K_XL.gguf", QWEN4),
    ("North-Mini-Code-1.0-UD-Q4_K_M.gguf", NORTH),
])
def test_models_with_an_off_switch_keep_it(tmp_path, monkeypatch, name, template):
    cmd = _cmd(tmp_path, monkeypatch, name, template)
    assert _kwargs(cmd) == {}
    assert cmd[cmd.index("--reasoning") + 1] == "off"


def test_a_model_without_levels_is_left_alone(tmp_path, monkeypatch):
    cmd = _cmd(tmp_path, monkeypatch, "flint-v1.1-Q8_0.gguf", FLINT)
    assert _kwargs(cmd) == {} and "--reasoning" not in cmd
