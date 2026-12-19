"""Thinking levels the loaded model offers, from what its server reports.

Thinking stays off unless the user asks (/thinking, or the localcode tool; for one
model). Models control it three ways, and the levels follow the model, never a
fixed list:

- "effort": the chat template has its own effort switch and the server lists
  its levels in /props (chat_template_caps.reasoning_effort_levels), e.g. Qwen 4
  low/high/xhigh, Inkling 2 minimal..max. Those exact levels are offered.
- "budget": the template can only turn thinking on or off (Gemma 4, Qwen 3.6),
  so there is one level, "on".
- "none": the model cannot think, or cannot be told to (diffusion).

`off` says whether the model can answer without thinking. The server reports it
from the template (chat_template_caps.supports_thinking_off: the prompt changes
with enable_thinking, or "none" is a level). A catalog entry that says "always"
wins: those models think whatever the prompt says.
"""
from __future__ import annotations

# Ascending. A Settings level maps to the model's nearest level at or above it.
RANK = ("minimal", "low", "medium", "high", "xhigh", "max")
ON_OFF_LEVELS = ("on",)
_OFF = {"none", "off"}


def thinking_levels(caps: dict | None, control: str, template: str = "") -> dict:
    """{"control": "effort"|"budget"|"none", "levels": [...], "off": bool}.

    ``caps`` is /props chat_template_caps, ``control`` the catalog's
    reasoning_control ("server", "chat_template", "reasoning_effort", "always",
    "none"; "" for a model the catalog does not know), ``template`` the chat
    template from /props, used only for models the catalog does not know.
    """
    control = (control or "").strip().lower()
    if control == "none":
        return {"control": "none", "levels": [], "off": True}
    native = [str(x) for x in ((caps or {}).get("reasoning_effort_levels") or [])]
    effort = [x for x in native if x.lower() not in _OFF]
    can_off = control != "always" and (caps or {}).get("supports_thinking_off", True) is not False
    if effort:
        return {"control": "effort", "levels": effort, "off": can_off}
    if not control:
        # Not in the catalog: offer levels only when the template has a thinking switch.
        from localcode.hf_community import template_thinking
        if not template_thinking(template or ""):
            return {"control": "none", "levels": [], "off": True}
    if not can_off:
        return {"control": "none", "levels": [], "off": False}
    return {"control": "budget", "levels": list(ON_OFF_LEVELS), "off": True}
