"""A chat must start the same way before and after midnight, or the server reads all of it again."""
import json

import pytest

MUSE = """{%- set current_date = current_date | default(strftime_now('%Y-%m-%d') if strftime_now is defined else none) -%}
You are a model.
{%- if current_date -%}
 Current date: {{ current_date }}.
{%- endif -%}
{%- if reasoning_effort %} Reasoning strength: {{ reasoning_effort }}.{% endif %}"""


def kwargs_for(monkeypatch, template, file="/models/some-model.gguf"):
    from localcode.ui import server_cmd
    monkeypatch.delenv("LOCALCODE_INTERNAL_THINKING_MODE", raising=False)
    monkeypatch.setattr(server_cmd, "_gguf_template", lambda path: template)
    cmd = server_cmd.server_command(file, 8081, "m")
    assert cmd.count("--chat-template-kwargs") <= 1
    return json.loads(cmd[cmd.index("--chat-template-kwargs") + 1]) if "--chat-template-kwargs" in cmd else {}


def test_the_prompt_is_the_same_on_both_sides_of_midnight(monkeypatch):
    jinja2 = pytest.importorskip("jinja2")
    kwargs = kwargs_for(monkeypatch, MUSE)
    assert kwargs["current_date"] == ""

    def render(day, **kw):
        env = jinja2.Environment()
        env.globals["strftime_now"] = lambda fmt: day
        return env.from_string(MUSE).render(**kw)

    assert render("2026-12-28") != render("2026-12-29")
    assert render("2026-12-28", **kwargs) == render("2026-12-29", **kwargs)
    assert "Current date" not in render("2026-12-29", **kwargs)


@pytest.mark.parametrize("template", [
    "", "plain", "{{ strftime_now('%Y') }}",
    "{% set current_date = current_date | default(strftime_now('%Y')) %}Date: {{ current_date }}",
])
def test_other_templates_are_left_alone(monkeypatch, template):
    assert "current_date" not in kwargs_for(monkeypatch, template)
