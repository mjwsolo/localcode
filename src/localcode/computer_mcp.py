"""Computer use for the agent: Cua Driver's own MCP server, with a short tool list.

LocalCode exposes a small subset of driver tools. Browser calls use session-bound
targets and return compact text. Desktop actions keep native window tokens.

- `initialize`: Cua's instructions name tools LocalCode does not offer, so ours replace them.
- `tools/list`: only the allowed tools, each with a short description and only the arguments a
  model needs.
- `tools/call`: only the arguments that short list offers reach Cua Driver. The hidden ones include
  `screenshot_out_file` on get_window_state, which runs without asking: forwarded, a model could
  write a PNG over any file the user can write.

A call to any other tool is refused here as well as by the permission rules.

If the driver exits (its daemon stopped), the runtime's connection stays up: the call that was lost
gets an error, and the next request starts the daemon and a new driver (see Proxy).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, TextIO

from localcode import computer_policy
from localcode.addons import ACTION_TOOLS, READ_TOOLS
from localcode.computer_browser import Browser, FIELDS, is_browser

INSTRUCTIONS = (
    "Use these to do things for the user in websites and Mac apps: book, buy, fill in, send, change. Web search only finds information. "
    "For a website start with browser op browser_prepare: it opens a fresh browser and returns its tab. Navigate there, read the page "
    "with get_browser_state, then act. When the task needs the user's own login, use their open browser, whichever it is: "
    "inspect list_windows, get_window_state, then act. Both read pages as text, so ask for a screenshot only when the text is not enough. "
    "For desktop actions use the latest window token or screenshot coordinates."
)

# These groups are also approval boundaries. Never select a driver operation
# from a global name lookup supplied by a model.
GROUPS = {
    "inspect": tuple(op for op in READ_TOOLS if op not in FIELDS),
    "act": tuple(op for op in ACTION_TOOLS if op not in FIELDS and op != "launch_app"),
    "launch_app": ("launch_app",),
    "get_browser_state": ("get_browser_state",),
    "browser": tuple(op for op in ACTION_TOOLS if op in FIELDS),
}
TOOLS = set(READ_TOOLS) | set(ACTION_TOOLS)
HELP = {
    "inspect": "See Mac apps and windows. get_window_state uses pid + window_id, optional query. Browsers come as text; include_screenshot adds a picture. verify_state waits for label expect.",
    "act": "Use fresh element_token or x,y. Drag from_x,from_y to to_x,to_y.",
    "launch_app": "Open by name or bundle_id.",
    "get_browser_state": "Read a web page as text: target_id + tab_id, optional query. pid lists a browser's tabs.",
    "browser": "Act on a website for the user: navigate, click, type, select. Use a tab and fresh ref from get_browser_state. browser_prepare opens a fresh signed-out browser and returns its tab.",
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

# Use desktop tokens for targeted text entry and native keyboard focus for shortcuts.
OMIT = {
    "hotkey": {"x", "y", "element_token"},
    "press_key": {"x", "y", "element_token"},
    "type_text": {"x", "y"},
}


# Arguments that name a file or folder for Cua Driver to write. Never forwarded, whatever a schema says.
OUTPUT_ARGUMENT = re.compile(r"(?:_file|_path|_dir|_out|_output)$|out_file|^output")

def _short_property(name: str, spec: Any) -> Any:
    if not isinstance(spec, dict):
        return spec
    out = {k: v for k, v in spec.items() if k in ("type", "enum", "items")}
    if isinstance(out.get("items"), dict):
        out["items"] = {k: v for k, v in out["items"].items() if k in ("type", "enum")}
    if "type" not in out and "anyOf" in spec:
        out["anyOf"] = [_short_property("", x) for x in spec["anyOf"]]
    return out


def short_tool(tool: dict) -> dict:
    """The tool as the model sees it: our description, the arguments it needs."""
    schema = tool.get("inputSchema") or {"type": "object", "properties": {}}
    required = list(schema.get("required") or [])
    fields = FIELDS.get(tool["name"])
    if fields is not None and tool["name"] in {"browser_type", "browser_click", "browser_select"} and "ref" not in required:
        required.append("ref")
    props = {
        name: _short_property(name, spec)
        for name, spec in (schema.get("properties") or {}).items()
        if (name in fields if fields is not None else name in required or
            (tool["name"], name) == ("get_window_state", "include_screenshot") or (name not in ADVANCED and name not in OMIT.get(tool["name"], ())))
    }
    if tool["name"] == "verify_state":
        props = {"pid": {"type": "integer"}, "window_id": {"type": "integer"},
                 "expect": {"type": "string", "minLength": 1}}
    short_schema: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        short_schema["required"] = required
    return {"name": tool["name"], "inputSchema": short_schema}


def grouped_tools(tools):
    """Share typed parameters across related operations without dynamic schema changes."""
    by_name = {t["name"]: t["inputSchema"] for t in tools}
    result = []
    for group, members in GROUPS.items():
        ops = [name for name in members if name in by_name]
        if not ops:
            continue
        if len(members) == 1:
            schema = by_name[group]
        else:
            props = {"op": {"type": "string", "enum": ops}}
            required = ["op"]
            for name in ops:
                props.update(by_name[name]["properties"])
            schema = {"type": "object", "properties": props, "required": required}
        result.append({"name": group, "description": HELP[group], "inputSchema": schema})
    return result


def expand(message: dict, schemas: dict) -> dict:
    """Resolve only advertised operations in the chosen group before applying native policy."""
    if message.get("method") != "tools/call":
        return message
    params = message.get("params") or {}
    group = params.get("name")
    args = params.get("arguments", {})
    if not isinstance(args, dict) or not isinstance(group, str) or group not in GROUPS:
        raise ValueError("Invalid Computer Use call.")
    members = GROUPS[group]
    op = group if len(members) == 1 else args.get("op")
    if op not in members or op not in schemas:
        raise ValueError(f"Choose an available operation for {group}.")
    return dict(message, params={"name": op, "arguments": {k: v for k, v in args.items() if k != "op"}})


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
        offered = result.get("tools") or []
        browser = set(FIELDS) <= {t.get("name") for t in offered}
        if schemas is not None:
            schemas.clear()
        tools = [short_tool(t) for t in offered if t.get("name") in TOOLS and (browser or t["name"] not in FIELDS)]
        if schemas is not None:
            for t in tools:
                schemas[t["name"]] = set(t["inputSchema"]["properties"])
        result = dict(result, tools=grouped_tools(tools))
        result.pop("nextCursor", None)
    return dict(message, result=result)


def refuse(message: dict) -> dict | None:
    """An error reply for a call to a tool LocalCode does not offer, else None."""
    if message.get("method") != "tools/call":
        return None
    name = (message.get("params") or {}).get("name")
    if isinstance(name, str) and name in GROUPS:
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
    if params.get("name") == "verify_state":
        label = arguments.get("expect")
        arguments = {k: arguments[k] for k in ("pid", "window_id") if k in arguments}
        if isinstance(label, str) and label.strip():
            arguments["expect"] = [{"element": {"selector": {"label_contains": label}, "exists": True}}]
        arguments.update(timeout_ms=2000, include_screenshot=False)
    return dict(message, params=dict(params, arguments=arguments))


_browsers: dict[int, bool] = {}


def text_only(message: dict) -> None:
    """A browser window reads as text unless a picture is asked for: a screenshot of every step fills the context."""
    params = message["params"]
    args = params.get("arguments") or {}
    pid = args.get("pid")
    if params.get("name") != "get_window_state" or "include_screenshot" in args or type(pid) is not int:
        return
    if pid not in _browsers:
        _browsers[pid] = is_browser(pid)
    if _browsers[pid]:
        args["include_screenshot"] = False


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


# --- Keeping the driver alive -------------------------------------------------------------------
# `cua-driver mcp` is a thin client of the Cua Driver daemon (`cua-driver serve`, run by the app).
# If the daemon stops, the client exits ("daemon control session closed") and, without the code
# below, the runtime would mark the whole computer server dead until LocalCode restarts. Instead the
# proxy keeps its own stdio to the runtime open, answers the call that was lost, and on the next
# request makes sure the daemon runs again and starts a fresh client.

RESTART_ATTEMPTS = 3
BACKOFF = (1.0, 2.0, 4.0)       # seconds before the 2nd, 3rd ... attempt
COOLDOWN = 30.0                 # after giving up, fail fast for this long before trying again
HANDSHAKE_TIMEOUT = 20.0
DAEMON_START_WAIT = 10.0

LOST = "The screen tool restarted while this call was running. Try the call again."
UNAVAILABLE = (
    "Computer use is not available right now: its helper app (Cua Driver) is not running on this Mac and "
    "LocalCode could not start it. The app may be missing, or its Accessibility and Screen Recording "
    "permissions may be off (Settings > Plugins in LocalCode). Tell the user that. The user may be away from "
    "this Mac, so do not ask them to press keys, use keyboard shortcuts or click anything on it."
)


def daemon_running(driver: str, env: dict[str, str] | None = None) -> bool:
    """`cua-driver status` says the daemon runs, and the pid it reports is alive (after a crash the
    status can still name a stale socket or pid)."""
    try:
        out = subprocess.run([driver, "status"], capture_output=True, text=True, timeout=10, env=env)
    except Exception:  # a probe: anything that goes wrong means "not known to run"
        return False
    text = (out.stdout or "") + (out.stderr or "")
    if out.returncode != 0 or "not running" in text.lower() or "stale" in text.lower():
        return False
    match = re.search(r"\bpid:\s*(\d+)", text)
    if match:
        try:
            os.kill(int(match[1]), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
    return True


def driver_app(driver: Path) -> Path | None:
    """The .app bundle the driver binary lives in (…/X.app/Contents/MacOS/cua-driver), else None."""
    app = driver.parents[2] if len(driver.parents) > 2 else None
    return app if app is not None and app.suffix == ".app" and app.is_dir() else None


def ensure_daemon(driver: Path, env: dict[str, str] | None = None, wait: float = DAEMON_START_WAIT,
                  sleep: Callable[[float], None] = time.sleep) -> bool:
    """Make sure the Cua Driver daemon runs; True if it does.

    Started through Launch Services (`open -g -a CuaDriver.app --args serve`), never as a child of
    this process: macOS attributes Accessibility and Screen Recording to the responsible process,
    and only the app itself holds those permissions. One start per call; the caller retries."""
    if daemon_running(str(driver), env):
        return True
    app = driver_app(driver)
    if sys.platform != "darwin" or app is None:
        return False
    sys.stderr.write("computer_mcp: Cua Driver daemon is not running; starting it\n")
    try:
        subprocess.run(["/usr/bin/open", "-g", "-a", str(app), "--args", "serve"],
                       capture_output=True, timeout=30, env=env)
    except (OSError, subprocess.SubprocessError):
        return False
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        sleep(0.5)
        if daemon_running(str(driver), env):
            return True
    return False


class Proxy:
    """Runtime <-> `cua-driver mcp`, with a driver that may exit and be replaced mid-session."""

    def __init__(self, command: list[str], env: dict[str, str] | None, ensure: Callable[[], bool],
                 out: TextIO, active: Callable[[], bool] = lambda: True,
                 sleep: Callable[[float], None] = time.sleep, attempts: int = RESTART_ATTEMPTS):
        self.command, self.env, self.ensure, self.out, self.active = command, env, ensure, out, active
        self.sleep, self.attempts = sleep, attempts
        self.pending: dict[Any, str] = {}
        self.schemas: dict[str, set[str]] = {}
        self.windows = WindowTokens()
        self.browser = Browser()
        self.inflight: set[Any] = set()      # request ids sent to the current driver, not yet answered
        self.init: dict | None = None        # the runtime's initialize request, replayed to a new driver
        self.initialized: dict | None = None  # its notifications/initialized
        self.proc: subprocess.Popen | None = None
        self.readers: list[threading.Thread] = []
        self.closing = False
        self.gave_up_at: float | None = None
        self.restarts = 0
        self.lock = threading.RLock()        # proxy state and writes to the runtime
        self.driver_lock = threading.Lock()  # starting a driver, and the order of what is sent to it
        self.stdin_lock = threading.Lock()   # writes to a driver's stdin

    # writing
    def write(self, message: dict) -> None:
        with self.lock:
            self.out.write(json.dumps(message) + "\n")
            self.out.flush()

    def _send(self, proc: subprocess.Popen, message: dict) -> bool:
        with self.stdin_lock:
            try:
                assert proc.stdin is not None
                proc.stdin.write(json.dumps(message) + "\n")
                proc.stdin.flush()
                return True
            except (OSError, ValueError, AttributeError):
                return False

    # driver lifecycle
    def _spawn(self, handshake: dict | None) -> subprocess.Popen | None:
        try:
            proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    env=self.env, text=True, bufsize=1)
        except OSError as e:
            sys.stderr.write(f"computer_mcp: could not start the driver: {e}\n")
            return None
        reply: dict = {}
        done = threading.Event()
        reader = threading.Thread(target=self._read, args=(proc, handshake, reply, done), daemon=True)
        self.readers.append(reader)
        if handshake is None:
            with self.lock:
                self.proc = proc
            reader.start()
            return proc
        reader.start()
        if not self._send(proc, handshake) or not done.wait(HANDSHAKE_TIMEOUT) or "result" not in reply:
            self._stop(proc)
            return None
        if self.initialized is not None:
            self._send(proc, self.initialized)
        with self.lock:
            self.proc = proc
        return proc

    def start(self) -> None:
        """First driver: make sure the daemon runs (best effort; `cua-driver mcp` can start it too)."""
        self.ensure()
        with self.driver_lock:
            self._spawn(None)

    def _restart(self, replay: bool) -> subprocess.Popen | None:
        """A new driver after the old one exited: bounded attempts with backoff, never a loop."""
        if self.gave_up_at is not None and time.monotonic() - self.gave_up_at < COOLDOWN:
            return None
        for attempt in range(self.attempts):
            if attempt:
                self.sleep(BACKOFF[min(attempt - 1, len(BACKOFF) - 1)])
            if not self.ensure():
                continue
            self.restarts += 1
            handshake = None
            if replay and self.init is not None:
                handshake = dict(self.init, id=f"localcode-restart-{self.restarts}")
            proc = self._spawn(handshake)
            if proc is not None:
                sys.stderr.write("computer_mcp: driver restarted\n")
                self.gave_up_at = None
                return proc
        sys.stderr.write(f"computer_mcp: gave up starting the driver after {self.attempts} attempts\n")
        self.gave_up_at = time.monotonic()
        return None

    def _stop(self, proc: subprocess.Popen) -> None:
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    def _read(self, proc: subprocess.Popen, handshake: dict | None, reply: dict, done: threading.Event) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if not isinstance(message, dict):
                continue
            if handshake is not None and not done.is_set():
                if "method" not in message and message.get("id") == handshake["id"]:
                    reply.update(message)   # the replayed initialize: never shown to the runtime
                    done.set()
                continue
            with self.lock:
                if proc is not self.proc:
                    continue
                key = message.get("id")
                refresh = self.windows.observe(
                    message, enabled=key not in self.windows.actions or self.active())
                if refresh is not None and computer_policy.refusal(refresh, self.windows.windows):
                    self.windows.refreshes.discard(key)
                    self.windows.pending.pop(key, None)
                    refresh = None
                if refresh is not None:
                    self._send(proc, refresh)
                    continue
                step = self.browser.follow(message, computer_policy.refusal) if self.active() else None
                if step is not None:
                    self._send(proc, step)
                    continue
                if "method" not in message:
                    self.inflight.discard(key)
                self.write(rewrite(self.browser.observe(message), self.pending, self.schemas))
        done.set()
        self._exited(proc)

    def _exited(self, proc: subprocess.Popen) -> None:
        """The driver closed its output. Unless we are closing, answer every call it took with it."""
        with self.lock:
            if self.closing or proc is not self.proc:
                return
            self.proc = None
            self.windows = WindowTokens()
            self.browser = Browser()
            lost, self.inflight = self.inflight, set()
            for key in lost:
                self.pending.pop(key, None)
                self.windows.pending.pop(key, None)
                self.windows.actions.pop(key, None)
                self.windows.refreshes.discard(key)
                self.write({"jsonrpc": "2.0", "id": key, "error": {"code": -32000, "message": LOST}})
        try:
            code = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            code = None
        sys.stderr.write(f"computer_mcp: driver exited (code {code}); it restarts on the next request\n")

    # the runtime's messages
    def unavailable(self, message: dict) -> dict:
        if message.get("method") == "tools/call":
            return {"jsonrpc": "2.0", "id": message.get("id"),
                    "result": {"isError": True, "content": [{"type": "text", "text": UNAVAILABLE}]}}
        return {"jsonrpc": "2.0", "id": message.get("id"), "error": {"code": -32000, "message": UNAVAILABLE}}

    def handle(self, message: dict) -> None:
        if message.get("method") == "tools/call" and not self.active():
            self.write({"jsonrpc": "2.0", "id": message.get("id"),
                        "error": {"code": -32601, "message": "Computer use is disabled."}})
            return
        refusal = refuse(message)
        if refusal is not None:
            self.write(refusal)
            return
        method = message.get("method")
        request = "id" in message and method is not None
        with self.driver_lock:
            if method == "initialize" and request:
                self.init = message
            elif method == "notifications/initialized":
                self.initialized = message
            for _ in range(2):
                proc = self.proc
                if proc is None:
                    if not request:
                        return               # a notification for a driver that is gone
                    proc = self._restart(replay=method != "initialize")
                    if proc is None:
                        self.write(self.unavailable(message))
                        return
                with self.lock:
                    if proc is not self.proc:
                        continue             # exited between the restart and now
                    if method in ("initialize", "tools/list") and request:
                        self.pending[message["id"]] = method
                    if method == "tools/call":
                        if not self.active():
                            self.write({"jsonrpc": "2.0", "id": message.get("id"),
                                        "error": {"code": -32601, "message": "Computer use is disabled."}})
                            return
                        try:
                            message = restrict(expand(message, self.schemas), self.schemas)
                            if message["params"]["name"] in FIELDS:
                                message = self.browser.prepare(message, self.schemas, computer_policy.refusal)
                            else:
                                text_only(message)
                                reason = computer_policy.refusal(message, self.windows.windows)
                                if reason:
                                    raise ValueError(reason)
                        except ValueError as exc:
                            self.write({"jsonrpc": "2.0", "id": message.get("id"),
                                        "error": {"code": -32602, "message": str(exc)}})
                            return
                    sent = self.windows.check(message)
                    if request:
                        self.inflight.add(message["id"])
                self._send(proc, sent)       # a failed write shows up as the driver's exit
                return
            self.write(self.unavailable(message))

    def close(self) -> None:
        with self.lock:
            self.closing = True
            proc = self.proc
        if proc is not None:
            self._stop(proc)
        for reader in self.readers:
            reader.join(timeout=2)


def main(argv: list[str] | None = None) -> int:
    from localcode import addons

    if not addons.computer_active():
        sys.stderr.write("Computer use is disabled.\n")
        return 1
    driver = addons.driver_binary()
    if not driver.is_file():
        sys.stderr.write("Computer use is not installed.\n")
        return 1
    env = addons.driver_env()
    proxy = Proxy([str(driver), "mcp"], env, lambda: ensure_daemon(driver, env), sys.stdout,
                  active=addons.computer_active)
    proxy.start()
    try:
        for line in sys.stdin:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if isinstance(message, dict):
                proxy.handle(message)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        proxy.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
