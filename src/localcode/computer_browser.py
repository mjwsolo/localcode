"""Compact, text-first Cua browser calls scoped to one MCP connection."""

from __future__ import annotations

import json
import uuid
from urllib.parse import urlsplit

DESCRIPTIONS = {
    "get_browser_state": "Prefer for Chrome, Edge, Brave. Bind pid + window_id, then read target_id + tab_id. Optional query.",
    "browser_prepare": "Open a fresh signed-out browser for public work. Never attaches a profile. List its windows, then bind.",
    "browser_navigate": "Open HTTP(S) in a bound tab. Read again for fresh refs.",
    "browser_click": "Click a current page ref.",
    "browser_type": "Type at ref. replace=true replaces the field.",
    "browser_select": "Select an option by label or value.",
}
FIELDS = {
    "get_browser_state": ("pid", "window_id", "target_id", "tab_id", "query", "continuation"),
    "browser_prepare": (),
    "browser_navigate": ("target_id", "tab_id", "url"),
    "browser_click": ("target_id", "tab_id", "ref"),
    "browser_type": ("target_id", "tab_id", "ref", "text", "replace"),
    "browser_select": ("target_id", "tab_id", "ref", "label", "value"),
}


def compact_page(data: dict) -> dict:
    """Skip duplicate trees, layout details, hidden values and native screenshot data."""
    page = data.get("page") or {}
    snap = data.get("snapshot") or {}
    out = {"title": str(page.get("title", ""))[:240], "elements": []}
    remaining = 6000
    for item in data.get("refs") or []:
        row = [str(item.get(k) or "")[:160] for k in ("ref", "role", "name")]
        states = item.get("states") or {}
        row.extend(k for k in ("checked", "disabled", "selected", "required") if states.get(k) is True)
        remaining -= len(json.dumps(row, ensure_ascii=False))
        if remaining < 0:
            out["more"] = "Use query for other elements."
            break
        out["elements"].append(row)
    # The outline carries non-interactive page text, including search results.
    outline = str(data.get("outline") or "")
    out["text"] = outline[:3500]
    if len(outline) > 3500 or snap.get("complete") is False:
        out["more"] = "Use query or continuation."
    if snap.get("continuation"):
        out["continuation"] = snap["continuation"]
    return out


class Browser:
    def __init__(self):
        self.session = "lc-" + uuid.uuid4().hex
        self.pending = {}
        self.targets = {}

    def prepare(self, message, schemas, policy):
        """Only use targets the driver bound exactly. Recheck app policy for each call."""
        params = message.get("params") or {}
        name = params.get("name")
        args = params.get("arguments", {})
        if name not in schemas or not isinstance(args, dict) or "id" not in message:
            raise ValueError("Browser unavailable. Use desktop controls.")
        args = {k: args[k] for k in FIELDS[name] if k in args}
        window = None
        if name == "browser_prepare":
            # Never accept model-supplied profile, endpoint or startup options.
            args = {"allow_launch": True, "profile": {"mode": "isolated_new"}}
        elif name == "get_browser_state" and not {"target_id", "tab_id"}.intersection(args):
            if set(args) != {"pid", "window_id"} or any(type(v) is not int or v <= 0 for v in args.values()):
                raise ValueError("Bind a browser with pid and window_id only.")
            window = dict(args)
        else:
            target, tab = args.get("target_id"), args.get("tab_id")
            if not isinstance(target, str) or not isinstance(tab, str) or (target, tab) not in self.targets:
                raise ValueError("Bind the browser window again before using this tab.")
            if "pid" in args or "window_id" in args:
                raise ValueError("Use only target_id and tab_id after binding.")
            if name == "get_browser_state":
                args.update(snapshot_format="semantic_v2", include_screenshot=False)
            elif name == "browser_navigate":
                url = args.get("url")
                if not isinstance(url, str) or urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).hostname:
                    raise ValueError("Use an HTTP or HTTPS URL.")
            elif not isinstance(args.get("ref"), str) or not args["ref"]:
                raise ValueError("Use a fresh page ref.")
            window = self.targets[target, tab]
        reason = policy({"method": "tools/call", "params": {"name": name, "arguments": window or {}}}, {})
        if reason:
            raise ValueError(reason)
        args["session"] = self.session
        self.pending[message["id"]] = (name, window, "target_id" in args)
        return dict(message, params={"name": name, "arguments": args})

    def observe(self, message):
        entry = self.pending.pop(message.get("id"), None)
        if entry is None or "error" in message:
            return message
        name, window, bound = entry
        result = message.get("result") or {}
        data = result.get("structuredContent") or {}
        if result.get("isError") or data.get("refusal") or data.get("status") == "refused":
            return self.reply(message, "Browser action unavailable. Do not retry it. Use desktop controls for setup issues only, respect denials.", True)
        if name == "get_browser_state" and not bound:
            self.targets = {k: v for k, v in self.targets.items() if v != window}
            target = data.get("target_id")
            if not target or data.get("binding_quality") != "exact":
                return self.reply(message, "No exact tab binding. Use desktop controls for this window.", True)
            tabs = []
            for t in data.get("tabs") or []:
                tab = t.get("tab_id")
                if not isinstance(tab, str):
                    continue
                self.targets[target, tab] = window
                tabs.append({"tab_id": tab, "active": t.get("active"), "title": str(t.get("title", ""))[:100]})
            out = {"target_id": target, "tabs": tabs}
        elif name == "get_browser_state":
            out = compact_page(data)
        elif name == "browser_prepare":
            if not data.get("prepared_pid"):
                return self.reply(message, "Browser setup failed.", True)
            out = {"pid": data["prepared_pid"], "next": "list_windows with this pid"}
        else:
            return message
        return self.reply(message, json.dumps(out, ensure_ascii=False, separators=(",", ":")))

    @staticmethod
    def reply(message, text, error=False):
        return dict(message, result={"content": [{"type": "text", "text": text}], "isError": error})
