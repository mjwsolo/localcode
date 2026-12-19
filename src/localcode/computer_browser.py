"""Compact, text-first Cua browser calls scoped to one MCP connection."""

from __future__ import annotations

import json
import plistlib
import re
import subprocess
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

# Connecting Chrome's own profile to the page tools brings it forward, types in its address bar and turns on remote
# debugging (tried 2026-12-19), so the user's browser is read through its window instead. That works in any browser.
OWN_WINDOW = ("The page tools only work in the browser opened with browser_prepare. Read the user's own browser as text with "
              "inspect op get_window_state (pid and window_id), and act with act and its element_token.")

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


def is_browser(pid: int) -> bool:
    """Whether the app opens web links: true for any browser, with no list of names to keep."""
    try:
        out = subprocess.run(["/usr/bin/lsappinfo", "info", "-only", "bundlepath", str(pid)], capture_output=True,
                             text=True, timeout=2, env={"PATH": "/usr/bin:/bin"}).stdout
        path = re.search(r'="(/.+)"', out)
        info = plistlib.loads((Path(path[1]) / "Contents/Info.plist").read_bytes()) if path else {}
    except (OSError, subprocess.SubprocessError, plistlib.InvalidFileException, ValueError):
        return False
    return any("https" in (kind.get("CFBundleURLSchemes") or []) for kind in info.get("CFBundleURLTypes") or [])


class Browser:
    def __init__(self):
        self.session = "lc-" + uuid.uuid4().hex
        self.pending = {}
        self.targets = {}
        self.opening = {}   # request id -> {"pid", "tries"} while its window and tabs are looked up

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
        elif name == "get_browser_state" and type(args.get("pid")) is int and args["pid"] > 0 and not {
                "window_id", "target_id", "tab_id"}.intersection(args):
            return self.find_window(message["id"], args["pid"])
        elif name == "get_browser_state" and self.tab(args) is None and all(
                type(args.get(k)) is int and args[k] > 0 for k in ("pid", "window_id")):
            # A window opens its tab list; whatever else came along belongs to the next call.
            args = {k: args[k] for k in ("pid", "window_id")}
            window = dict(args)
        else:
            found = self.tab(args)
            if found is None:
                raise ValueError(self.next_step(name))
            args = {k: v for k, v in args.items() if k not in ("pid", "window_id")}
            args["target_id"], args["tab_id"] = target, tab = found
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

    def tab(self, args):
        """The bound tab a call means: the one it names, or the only one there is when it names none."""
        named = {k: args[k] for k in ("target_id", "tab_id") if args.get(k)}
        window = {k: args[k] for k in ("pid", "window_id") if args.get(k)}
        hits = [(target, tab) for (target, tab), at in self.targets.items()
                if named.get("target_id", target) == target and named.get("tab_id", tab) == tab
                and all(at.get(k) == v for k, v in window.items())]
        # A window without a tab asks for that window's tab list.
        return hits[0] if len(hits) == 1 and (named or not window) else None

    def next_step(self, name):
        """What to call instead, spelled out: a refusal alone sends a model in circles."""
        if self.targets:
            tabs = ", ".join(f"target_id {target} tab_id {tab}" for target, tab in list(self.targets)[:8])
            return f"{name} needs one of these tabs: {tabs}."
        return ("No page is open yet. Call browser with op browser_prepare for a fresh browser, or read the "
                "user's own browser with inspect op get_window_state.")

    def find_window(self, key, pid, tries=0):
        """Look the window up here, so opening a page is one call for the model instead of three."""
        self.opening[key] = {"pid": pid, "tries": tries}
        return {"jsonrpc": "2.0", "id": key, "method": "tools/call", "params": {"name": "list_windows", "arguments": {"pid": pid}}}

    def follow(self, message, policy):
        """The next driver request for an answer that is only a step, or None when it is the answer."""
        key = message.get("id")
        if "method" in message or key is None:
            return None
        data = (message.get("result") or {}).get("structuredContent") or {}
        step = self.opening.pop(key, None)
        if step is None:
            entry = self.pending.get(key)
            if entry and entry[0] == "browser_prepare" and type(data.get("prepared_pid")) is int:
                del self.pending[key]
                return self.find_window(key, data["prepared_pid"])
            return None
        windows = [w for w in data.get("windows") or [] if w.get("pid") == step["pid"] and type(w.get("window_id")) is int]
        # A browser that has just started needs a moment to show its window.
        if not windows and step["tries"] < 4:
            time.sleep(0.4)
            return self.find_window(key, step["pid"], step["tries"] + 1)
        # Several windows: the model chooses, and gets the list to choose from.
        if len(windows) != 1:
            message["result"] = self.reply(message, json.dumps({"pid": step["pid"], "windows": [
                {"window_id": w["window_id"], "title": str(w.get("title", ""))[:100]} for w in windows[:12]],
                "next": "get_browser_state with pid and window_id"}))["result"]
            return None
        window = {"pid": step["pid"], "window_id": windows[0]["window_id"]}
        reason = policy({"method": "tools/call", "params": {"name": "get_browser_state", "arguments": window}}, {})
        if reason:
            message["result"] = self.reply(message, reason, True)["result"]
            return None
        self.pending[key] = ("get_browser_state", window, False)
        return {"jsonrpc": "2.0", "id": key, "method": "tools/call",
                "params": {"name": "get_browser_state", "arguments": {**window, "session": self.session}}}

    def observe(self, message):
        entry = self.pending.pop(message.get("id"), None)
        if entry is None or "error" in message:
            return message
        name, window, bound = entry
        result = message.get("result") or {}
        data = result.get("structuredContent") or {}
        if result.get("isError") or data.get("refusal") or data.get("status") == "refused":
            return self.reply(message, OWN_WINDOW if name == "get_browser_state" and not bound
                              else "Browser action unavailable. Do not retry it. Respect denials.", True)
        if name == "get_browser_state" and not bound:
            self.targets = {k: v for k, v in self.targets.items() if v != window}
            target = data.get("target_id")
            if not target or data.get("binding_quality") != "exact":
                return self.reply(message, OWN_WINDOW, True)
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
            return self.reply(message, "Browser setup failed.", True)   # a pid is followed to its tabs
        else:
            return message
        return self.reply(message, json.dumps(out, ensure_ascii=False, separators=(",", ":")))

    @staticmethod
    def reply(message, text, error=False):
        return dict(message, result={"content": [{"type": "text", "text": text}], "isError": error})
