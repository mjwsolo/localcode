"""When chats are summarized by themselves: the choice made with /compact.

"auto" is LocalCode's own point (ui/context_budget.py), a number is a chat size in tokens, and "off"
leaves it to the person. Saved beside the port preference, so it holds for every chat and after a
restart. The supervisor puts it in /status, which the runtime reads every two seconds: a change needs
no model reload.
"""
from __future__ import annotations

import json
import os
import re
import tempfile

from localcode.ui import run_dir

FILE = "compaction.json"
# A summary leaves the instructions, itself and the newest messages: some 20K tokens or more. A limit
# close to that would summarize a chat every few steps.
MIN_TOKENS = 40000
_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*([km]?)(?:\s*tokens?)?", re.IGNORECASE)


def parse(text: str) -> str | int:
    """What was typed after /compact. ValueError says what can be typed."""
    value = text.strip().lower()
    if value in ("auto", "off"):
        return value
    if value == "on":
        return "auto"
    size = _SIZE.fullmatch(re.sub(r"(?<=\d)[,_](?=\d{3})", "", value))
    if not size:
        raise ValueError("Use /compact alone to summarize now, or /compact off, /compact auto, /compact 120k or /compact status.")
    return int(float(size.group(1)) * {"": 1, "k": 1000, "m": 1000000}[size.group(2)])


def check(value: str | int, room: int) -> None:
    """Refuse a size this model cannot reach (`room`, 0 when no model is loaded) or that is too small."""
    if not isinstance(value, int):
        return
    if 0 < room < MIN_TOKENS:
        raise ValueError(f"This model has room for {room:,} tokens, too few to choose a size. Use /compact auto or /compact off.")
    wrong = "small" if value < MIN_TOKENS else "large" if room and value > room else ""
    if wrong:
        choose = f"between {MIN_TOKENS:,} and {room:,}, the most this model has room for" if room else f"at least {MIN_TOKENS:,}"
        raise ValueError(f"{value:,} tokens is too {wrong}. Choose {choose}.")


def load() -> str | int:
    """The saved choice; "auto" when there is none or the file is damaged."""
    try:
        value = json.loads((run_dir() / FILE).read_text())["compact"]
    except (OSError, ValueError, KeyError, TypeError):
        return "auto"
    return value if value in ("auto", "off") or (type(value) is int and value >= MIN_TOKENS) else "auto"


def save(value: str | int) -> None:
    directory = run_dir()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(prefix=".compaction-", dir=directory)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump({"compact": value}, stream)
        os.replace(name, directory / FILE)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def describe(value: str | int, *, ctx: int, budget: int, chat: int = 0) -> str:
    """The choice in words, with what it means for the loaded model (`budget` tokens, 0 without one) and the chat."""
    if value == "off":
        parts = ["Automatic summaries are off.",
                 f"A chat that fills the model's {ctx:,} tokens stops with a message until you run /compact." if budget
                 else "A chat that fills the model's context stops with a message until you run /compact."]
    elif value == "auto":
        parts = [f"Automatic summaries are on: LocalCode summarizes a chat at {budget:,} tokens with this model." if budget
                 else "Automatic summaries are on: LocalCode chooses when, for each model."]
    else:
        parts = [f"Chats are summarized at {value:,} tokens."]
        if budget and budget < value:
            parts.append(f"This model has room for {budget:,}, so here it happens then.")
    if chat > 0:
        parts.append(f"This chat has about {chat:,} tokens.")
        if value != "off" and budget and chat >= budget:
            parts.append("It is summarized before the next reply.")
    return " ".join(parts)
