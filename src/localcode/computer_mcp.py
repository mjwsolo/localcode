"""Computer use for the agent: Cua Driver's own MCP server, with a short tool list.

Cua Driver offers 63 tools whose descriptions add up to about 55,000 tokens; even the 17 LocalCode
allows cost about 20,000 on every request. This sits between LocalCode and `cua-driver mcp`: it
passes every message through unchanged except two replies it shortens.

- `initialize`: Cua's instructions name tools LocalCode does not offer, so ours replace them.
- `tools/list`: only the allowed tools, each with a short description and only the arguments a
  model needs.
- `tools/call`: only the arguments that short list offers reach Cua Driver. The hidden ones include
  `screenshot_out_file` on get_window_state, which runs without asking: forwarded, a model could
  write a PNG over any file the user can write.

A call to any other tool is refused here as well as by the permission rules.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from typing import Any

INSTRUCTIONS = (
    "Use the user's Mac apps. Find the app with list_apps or list_windows (or launch_app) to get pid and window_id. "
    "Read the window with get_window_state: it returns a screenshot and a numbered element list. get_desktop_state shows the whole screen. "
    "Act on an element by its element_token; use x, y (screenshot pixels) only for things missing from the list. "
    "After switching windows, get_window_state again. Never reuse element tokens across windows."
)

TARGET = "pid and window_id from list_windows or launch_app, or element_token alone."

# Short descriptions of the tools LocalCode offers (addons.READ_TOOLS + addons.ACTION_TOOLS).
TOOLS: dict[str, str] = {
    "list_apps": "List running apps with their pid.",
    "list_windows": "List windows with pid and window_id. Optional app name filter.",
    "get_window_state": "Screenshot plus numbered element list of one window. Each element has an element_token for actions. "
                        "Use query to filter elements by text.",
    "get_desktop_state": "Screenshot of the whole screen, every app at once. Use it when asked for a screenshot or to see the desktop.",
    "get_screen_size": "Screen size in pixels.",
    "zoom": "Zoomed screenshot of part of a window, for small text. Then click with from_zoom.",
    "check_permissions": "Whether Accessibility and Screen Recording are granted.",
    "launch_app": "Open an app by name or bundle id. Returns its pid and windows.",
    "click": "Click an element (element_token) or a point (x, y in screenshot pixels). " + TARGET,
    "double_click": "Double-click an element or a point. " + TARGET,
    "right_click": "Right-click an element or a point. " + TARGET,
    "type_text": "Type text into an element, or into the focused field. " + TARGET,
    "set_value": "Set a field's value or choose a popup option directly. " + TARGET,
    "press_key": "Press one key, e.g. return, escape, tab, down. Optional modifiers.",
    "hotkey": "Press a key combination, e.g. [\"cmd\", \"s\"].",
    "scroll": "Scroll an element or window. direction up/down/left/right.",
    "drag": "Drag from one point or element to another.",
    "invoke_menu": "Choose a menu bar item by its path, e.g. [\"File\", \"Save\"].",
}

# Arguments only automation scripts or debugging need. Required arguments are always kept.
ADVANCED = {
    "session", "ui_tree_revision", "debug_image_out", "post_action_wait", "delivery_mode", "capture_id",
    "locked_input", "verbose", "full_output", "capture_mode", "since", "timeout_ms", "screenshot_out_file",
    "screenshot_format", "screenshot_quality", "max_image_dimension", "max_dimension", "display_only", "target",
    "scope", "tree_format", "max_elements", "max_depth", "delay_ms", "literal", "include_accessibility_tree",
    "include_screenshot", "count", "action", "duration_ms", "steps", "webkit_inspector_port",
    "creates_new_application_instance", "additional_arguments", "probe_direct_capture", "prompt", "on_screen_only",
    "by",
}

# Arguments whose meaning the name and the instructions already give: no description, or ours.
PLAIN = {"pid", "window_id", "x", "y", "text", "key", "value", "name", "app", "bundle_id", "x1", "x2", "y1", "y2",
         "from_x", "from_y", "to_x", "to_y", "button", "direction", "amount", "query", "urls"}
OWN = {
    "element_token": "Only from the latest get_window_state for this window. A new read invalidates older tokens.",
    "modifier": "cmd, shift, option or ctrl.",
    "modifiers": "cmd, shift, option or ctrl.",
    "keys": "e.g. [\"cmd\", \"s\"].",
    "path": "Menu titles, e.g. [\"File\", \"Save\"].",
}

# Arguments that name a file or folder for Cua Driver to write. Never forwarded, whatever a schema says.
OUTPUT_ARGUMENT = re.compile(r"(?:_file|_path|_dir|_out|_output)$|out_file|^output")

PROPERTY_LIMIT = 60  # characters of any other argument's own description that are kept


def _first_sentence(text: str) -> str:
    text = " ".join(str(text).split())
    cut = text.find(". ")
    if 0 < cut < PROPERTY_LIMIT:
        return text[: cut + 1]
    return text if len(text) <= PROPERTY_LIMIT else text[: PROPERTY_LIMIT - 1].rstrip() + "…"


def _short_property(name: str, spec: Any) -> Any:
    if not isinstance(spec, dict):
        return spec
    out = {k: v for k, v in spec.items() if k in ("type", "enum", "items")}
    if isinstance(out.get("items"), dict):
        out["items"] = {k: v for k, v in out["items"].items() if k in ("type", "enum")}
    if name in OWN:
        out["description"] = OWN[name]
    elif name not in PLAIN and spec.get("description"):
        out["description"] = _first_sentence(spec["description"])
    if "type" not in out and "anyOf" in spec:
        out["anyOf"] = [_short_property("", x) for x in spec["anyOf"]]
    return out


def short_tool(tool: dict) -> dict:
    """The tool as the model sees it: our description, the arguments it needs."""
    schema = tool.get("inputSchema") or {"type": "object", "properties": {}}
    required = list(schema.get("required") or [])
    props = {
        name: _short_property(name, spec)
        for name, spec in (schema.get("properties") or {}).items()
        if name not in ADVANCED or name in required
    }
    short_schema: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        short_schema["required"] = required
    return {"name": tool["name"], "description": TOOLS[tool["name"]], "inputSchema": short_schema}


def rewrite(message: dict, pending: dict[Any, str], schemas: dict[str, set[str]] | None = None) -> dict:
    """Shorten the reply to a request we noted (initialize or tools/list); pass anything else through.

    `schemas` collects, per tool, the argument names the model was offered, for `restrict`."""
    kind = pending.pop(message.get("id"), None) if "id" in message and "method" not in message else None
    result = message.get("result")
    if kind is None or not isinstance(result, dict):
        return message
    if kind == "initialize":
        result = dict(result, instructions=INSTRUCTIONS)
        caps = dict(result.get("capabilities") or {})
        caps.pop("extensions", None)  # Cua's skills extension would add its long guides back
        result["capabilities"] = caps
    elif kind == "tools/list":
        tools = [short_tool(t) for t in result.get("tools") or [] if t.get("name") in TOOLS]
        if schemas is not None:
            for t in tools:
                schemas[t["name"]] = set(t["inputSchema"]["properties"])
        result = dict(result, tools=tools)
        result.pop("nextCursor", None)
    return dict(message, result=result)


def refuse(message: dict) -> dict | None:
    """An error reply for a call to a tool LocalCode does not offer, else None."""
    if message.get("method") != "tools/call":
        return None
    name = (message.get("params") or {}).get("name")
    if name in TOOLS:
        return None
    return {"jsonrpc": "2.0", "id": message.get("id"),
            "error": {"code": -32602, "message": f"Unknown tool: {name}"}}


def restrict(message: dict, schemas: dict[str, set[str]]) -> dict:
    """A tools/call with only the arguments the model was offered for that tool.

    Before the tool list has been seen, everything in ADVANCED is dropped instead. Arguments that
    name a file to write are always dropped."""
    if message.get("method") != "tools/call":
        return message
    params = message.get("params")
    if not isinstance(params, dict) or not isinstance(params.get("arguments"), dict):
        return message
    allowed = schemas.get(params.get("name"))

    def keep(name: str) -> bool:
        if OUTPUT_ARGUMENT.search(name):
            return False
        return name in allowed if allowed is not None else name not in ADVANCED

    arguments = {k: v for k, v in params["arguments"].items() if keep(str(k))}
    return dict(message, params=dict(params, arguments=arguments))


class WindowTokens:
    """Track snapshot IDs only. A stale action becomes one read, never a guessed click."""

    def __init__(self):
        self.pending = {}
        self.windows = {}
        self.actions = {}
        self.refreshes = set()

    def refresh(self, key, target):
        self.refreshes.add(key)
        self.pending[key] = str(target["window_id"])
        return {"jsonrpc": "2.0", "id": key, "method": "tools/call",
                "params": {"name": "get_window_state", "arguments": target}}

    def check(self, message):
        if message.get("method") != "tools/call" or "id" not in message:
            return message
        params = message.get("params") or {}
        args = params.get("arguments") or {}
        if not isinstance(args, dict) or args.get("window_id") is None:
            return message
        key = message["id"]
        window = str(args["window_id"])
        if params.get("name") == "get_window_state":
            self.pending[key] = window
            return message
        token = str(args.get("element_token", "")).partition(":")[0]
        if not token or args.get("pid") is None:
            return message
        target = {"window_id": args["window_id"], "pid": args["pid"]}
        newest = next((k for k in reversed(self.windows) if self.windows[k] == window), None)
        if token in self.windows and (self.windows[token] != window or newest != token):
            return self.refresh(key, target)
        self.actions[key] = target
        return message

    def observe(self, message, enabled=True):
        if "method" in message:
            return
        key = message.get("id")
        window = self.pending.pop(key, None)
        target = self.actions.pop(key, None)
        result = message.get("result")
        refreshed = key in self.refreshes
        self.refreshes.discard(key)
        if not isinstance(result, dict):
            return
        parts = result.get("content") or []
        texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("type") == "text"]
        if result.get("isError"):
            # Another client can advance Cua's snapshot without this proxy seeing the read.
            if target and enabled and any("element_token is stale" in t for t in texts):
                return self.refresh(key, target)
            return
        if window is None:
            return
        for text in texts:
            match = re.search(r"\b(?:snapshot_id=)?(s[0-9a-fA-F]{8})(?=:\d+|\s|$)", text)
            if match:
                self.windows[match[1]] = window
                if len(self.windows) > 32:
                    self.windows.pop(next(iter(self.windows)))
                break
        if refreshed:
            result["content"] = [{"type": "text", "text":
                "Action NOT run. The element token expired or belonged to another window. "
                "Use the fresh window state below to locate the intended element and act with its new token."}, *parts]


def main(argv: list[str] | None = None) -> int:
    from localcode import addons, computer_policy

    if not addons.computer_active():
        sys.stderr.write("Computer use is disabled.\n")
        return 1
    driver = addons.driver_binary()
    if not driver.is_file():
        sys.stderr.write("Computer use is not installed.\n")
        return 1
    proc = subprocess.Popen([str(driver), "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            env=addons.driver_env(), text=True, bufsize=1)
    pending: dict[Any, str] = {}
    schemas: dict[str, set[str]] = {}
    windows = WindowTokens()
    lock = threading.Lock()
    out = sys.stdout

    def write(message: dict) -> None:
        with lock:
            out.write(json.dumps(message) + "\n")
            out.flush()

    def from_driver() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            with lock:
                refresh = windows.observe(message, enabled=message.get("id") not in windows.actions or addons.computer_active())
                if refresh is not None and computer_policy.refusal(refresh, windows.windows):
                    windows.refreshes.discard(message.get("id"))
                    windows.pending.pop(message.get("id"), None)
                    refresh = None
                if refresh is not None:
                    if proc.stdin and not proc.stdin.closed:
                        proc.stdin.write(json.dumps(refresh) + "\n")
                        proc.stdin.flush()
                    continue
                message = rewrite(message, pending, schemas)
            write(message)

    reader = threading.Thread(target=from_driver, daemon=True)
    reader.start()
    assert proc.stdin is not None
    try:
        for line in sys.stdin:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("method") == "tools/call" and not addons.computer_active():
                write({"jsonrpc": "2.0", "id": message.get("id"),
                       "error": {"code": -32601, "message": "Computer use is disabled."}})
                continue
            refusal = refuse(message)
            if refusal is not None:
                write(refusal)
                continue
            with lock:
                if message.get("method") in ("initialize", "tools/list") and "id" in message:
                    pending[message["id"]] = message["method"]
                message = restrict(message, schemas)
                reason = computer_policy.refusal(message, windows.windows)
                if reason:
                    out.write(json.dumps({"jsonrpc": "2.0", "id": message.get("id"),
                                          "error": {"code": -32602, "message": reason}}) + "\n")
                    out.flush()
                    continue
                message = windows.check(message)
                proc.stdin.write(json.dumps(message) + "\n")
                proc.stdin.flush()
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    reader.join(timeout=2)
    return proc.returncode or 0


if __name__ == "__main__":
    sys.exit(main())
