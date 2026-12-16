"""The Telegram bridge `localcode serve` runs: Bot API long polling in, a LocalCode agent server out.

  getUpdates (long poll, outbound HTTPS)  ->  Bridge.handle
      the paired account's text and photos  ->  a prompt in its LocalCode session (one per chat; /new starts another)
      everyone else                         ->  "This LocalCode is private."
  a Turn thread per reply: "typing" while the agent works, one status line edited in place for tool steps,
  screenshots from tool results as photos, permission requests as Allow once / Always / Deny buttons, then the
  final answer split at Telegram's 4096-character limit (plain text, nothing to escape).

The agent server is `localcode-ui serve --stdio --port 0`: the same private server a LocalCode window starts, on
127.0.0.1 with a random password, using the model service serve already holds. It exits when the bridge closes
its stdin. The bridge polls only while Experimental features are on and a bot is set up; it checks both on every
round, so switching either off stops it and switching back resumes it, with the pairing kept.
"""
from __future__ import annotations

import base64
import json
import queue
import secrets
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from localcode.ui import telegram
from localcode.ui.telegram import PRIVATE, NetworkError, TelegramError

POLL_TIMEOUT_S = 50
BACKOFF_START_S = 2.0
BACKOFF_MAX_S = 120.0
IDLE_CHECK_S = 5.0          # how often a switched-off bridge looks again
TURN_POLL_S = 1.0
TYPING_EVERY_S = 4.5
STEP_EDIT_EVERY_S = 2.5
STALE_MESSAGE_S = 600       # messages older than this when they arrive (the Mac was off) are skipped
NO_START_S = 30.0
MAX_PHOTOS_PER_REPLY = 6
STRANGER_REPLY_EVERY_S = 60.0

COMMANDS = [
    ("new", "Start a new conversation"),
    ("stop", "Stop the reply in progress"),
    ("models", "List the models on the Mac"),
    ("model", "Switch model: /model 2"),
    ("status", "What the Mac is doing"),
    ("help", "What this bot can do"),
]

HELP = ("Send a message and LocalCode works on it on your Mac, then answers here. Photos go to the model too "
        "when it can see images.\n\n"
        "/new  start a new conversation\n"
        "/stop  stop the reply in progress\n"
        "/models  list the models on the Mac\n"
        "/model 2  switch to model 2 from that list\n"
        "/status  what the Mac is doing\n"
        "/help  this message")

NOT_LOADED = "The Mac's model isn't loaded. Send /models to pick one."
NO_SERVICE = "LocalCode's model service isn't running on the Mac right now. It restarts by itself; try again in a minute."


class AgentError(Exception):
    """The agent server failed; the message is for people."""


# ── the agent server ─────────────────────────────────────────────────


class AgentServer:
    """A private `localcode-ui serve --stdio` on 127.0.0.1, started on first use and restarted when the model
    service it was configured for changes."""

    def __init__(self, ui_bin: Path, env_provider, workspace: Path, log) -> None:
        self.ui_bin = ui_bin
        self.env_provider = env_provider
        self.workspace = workspace
        self.log = log
        self.lock = threading.RLock()
        self.process: subprocess.Popen | None = None
        self.url: str | None = None
        self.auth: str | None = None
        self.key = None

    def _start(self, env: dict) -> None:
        password = secrets.token_urlsafe(32)
        env = {**env, "OPENCODE_PASSWORD": password}
        env.pop("OPENCODE_SERVER_PASSWORD", None)
        process = subprocess.Popen([str(self.ui_bin), "serve", "--stdio", "--port", "0"], cwd=str(self.workspace),
                                   env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL)
        lines: queue.Queue = queue.Queue()

        def drain() -> None:   # keeps reading after the ready line so the server never blocks on a full pipe
            assert process.stdout is not None
            for raw in process.stdout:
                lines.put(raw)
            lines.put(None)

        threading.Thread(target=drain, daemon=True).start()
        try:
            first = lines.get(timeout=90)
            url = json.loads(first)["url"] if first else None
        except (queue.Empty, ValueError, KeyError, TypeError):
            url = None
        if not url:
            self._kill(process)
            raise AgentError("LocalCode's agent did not start on the Mac. Try again in a minute.")
        self.process, self.url = process, str(url).rstrip("/")
        self.auth = "Basic " + base64.b64encode(f"opencode:{password}".encode()).decode()
        self.log(f"telegram: agent server started (pid {process.pid})")

    @staticmethod
    def _kill(process: subprocess.Popen) -> None:
        try:
            if process.stdin:
                process.stdin.close()   # the server's ownership lease ends with its stdin
            process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    def close(self) -> None:
        with self.lock:
            process, self.process, self.url = self.process, None, None
            if process is not None and process.poll() is None:
                self._kill(process)
                self.log("telegram: agent server stopped")

    def endpoint(self) -> tuple[str, str]:
        with self.lock:
            env = self.env_provider()
            if env is None:
                raise AgentError(NO_SERVICE)
            key = (env.get("LOCALCODE_CONFIG"), env.get("LOCALCODE_CONTROL_URL"))
            if self.process is not None and (self.process.poll() is not None or key != self.key):
                self.close()
            if self.process is None:
                self._start(env)
                self.key = key
            assert self.url and self.auth
            return self.url, self.auth

    def request(self, method: str, path: str, body=None, *, timeout: float = 30.0, raw: bool = False):
        from localcode.ui.http import local_urlopen
        url, auth = self.endpoint()
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Authorization": auth, "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url + path, data=data, headers=headers, method=method)
        try:
            with local_urlopen(request, timeout=timeout) as response:
                payload = response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise LookupError(path) from None
            try:
                detail = json.loads(error.read())
            except Exception:  # noqa: BLE001
                detail = {}
            message = detail.get("message") if isinstance(detail, dict) else None
            raise AgentError(f"LocalCode's agent answered with an error ({message or error.code}).") from None
        except (urllib.error.URLError, OSError) as error:
            raise AgentError(f"LocalCode's agent did not answer ({getattr(error, 'reason', error)}).") from None
        if raw:
            return payload
        return json.loads(payload) if payload.strip() else None


class Agent:
    """The session routes the bridge uses."""

    def __init__(self, server: AgentServer, workspace: Path) -> None:
        self.server = server
        self.workspace = workspace

    def create_session(self) -> str:
        answer = self.server.request("POST", "/api/session", {
            "title": "Telegram", "location": {"directory": str(self.workspace)}})
        return answer["data"]["id"]

    def session_exists(self, sid: str) -> bool:
        try:
            self.server.request("GET", f"/api/session/{sid}")
            return True
        except LookupError:
            return False

    def prompt(self, sid: str, text: str, files: list[dict]) -> None:
        body: dict = {"text": text}
        if files:
            body["files"] = files
        self.server.request("POST", f"/api/session/{sid}/prompt", body)

    def messages(self, sid: str, limit: int = 100) -> list[dict]:
        answer = self.server.request("GET", f"/api/session/{sid}/message?order=desc&limit={limit}")
        return list(reversed((answer or {}).get("data") or []))

    def active(self, sid: str) -> bool:
        answer = self.server.request("GET", "/api/session/active")
        return sid in ((answer or {}).get("data") or {})

    def permissions(self, sid: str) -> list[dict]:
        answer = self.server.request("GET", f"/api/session/{sid}/permission")
        return list((answer or {}).get("data") or [])

    def reply_permission(self, sid: str, request_id: str, decision: str) -> None:
        self.server.request("POST", f"/api/session/{sid}/permission/{request_id}/reply", {"decision": decision})

    def interrupt(self, sid: str) -> bool:
        answer = self.server.request("POST", f"/api/session/{sid}/interrupt")
        return bool((answer or {}).get("interrupted"))

    def media(self, digest: str) -> bytes:
        return self.server.request("GET", f"/api/experimental/media/{digest}", raw=True)

    def close(self) -> None:
        self.server.close()


# ── the model service ────────────────────────────────────────────────


class Control:
    """The supervisor's control API: status, the installed models, switching."""

    def __init__(self, port_provider) -> None:
        self.port_provider = port_provider

    def _call(self, method: str, path: str, body=None, timeout: float = 10.0):
        from localcode.ui import run_dir
        from localcode.ui.auth import control_token, read_auth_file, TOKEN_HEADER
        from localcode.ui.http import local_urlopen
        port = self.port_provider()
        if not port:
            return None
        saved = read_auth_file(run_dir())
        token = saved[0] if saved else control_token()
        headers = {TOKEN_HEADER: token}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
        try:
            with local_urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            try:
                return json.load(error)
            except Exception:  # noqa: BLE001
                return {"error": f"HTTP {error.code}"}
        except Exception:  # noqa: BLE001
            return None

    def status(self) -> dict | None:
        return self._call("GET", "/status", timeout=5)

    def installed(self) -> list[dict]:
        """Every model file on disk, as {group, filename, name, size_gb, current}. Nothing that would download."""
        catalog = self._call("GET", "/catalog", timeout=20) or {}
        rows = []
        for group in catalog.get("groups") or []:
            if not group.get("installed_count"):
                continue
            quants = self._call("GET", f"/quants?group={urllib.parse.quote(str(group['key']))}", timeout=20) or {}
            for q in quants.get("quants") or []:
                if q.get("downloaded") and not q.get("unsupported"):
                    rows.append({"group": group["key"], "filename": q["filename"], "alias": q.get("alias"),
                                 "name": f"{group.get('display_name') or group['key']} {q.get('label') or ''}".strip(),
                                 "size_gb": q.get("size_gb"), "current": bool(q.get("current"))})
        return rows

    def select(self, group: str, filename: str) -> dict:
        return self._call("POST", "/select", {"group": group, "filename": filename, "force": True}, timeout=60) or {
            "error": "the model service did not answer"}


# ── text helpers ─────────────────────────────────────────────────────


def split_text(text: str, limit: int = telegram.TEXT_LIMIT) -> list[str]:
    """Pieces of at most `limit` characters, cut at a paragraph, then a line, then a space when one is near."""
    text = text.strip()
    pieces = []
    while len(text) > limit:
        window = text[:limit]
        cut = max(window.rfind("\n\n"), -1)
        if cut < limit // 2:
            cut = window.rfind("\n")
        if cut < limit // 2:
            cut = window.rfind(" ")
        if cut < limit // 2:
            cut = limit
        pieces.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        pieces.append(text)
    return pieces


def _short(value, n: int = 60) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def tool_line(part: dict) -> str:
    """One short line for a tool step: its name and the one argument that says what it did."""
    name = str(part.get("name") or "tool")
    state = part.get("state") or {}
    args = state.get("input") if isinstance(state.get("input"), dict) else {}
    hint = ""
    for key in ("command", "filePath", "file_path", "path", "pattern", "url", "query", "description"):
        if args.get(key):
            hint = str(args[key])
            break
    if hint.startswith(str(Path.home())):
        hint = "~" + hint[len(str(Path.home())):]
    return f"{name} {_short(hint)}".strip()


def error_text(error) -> str:
    if isinstance(error, dict):
        for key in ("message", "data", "type", "_tag"):
            value = error.get(key)
            if isinstance(value, dict):
                value = value.get("message")
            if value:
                return str(value)
    return str(error or "unknown error")


def describe_permission(request: dict) -> str:
    action = str(request.get("action") or "do something")
    resources = [str(r) for r in request.get("resources") or [] if r and r != "*"]
    words = {"bash": "run a command", "edit": "change a file", "read": "read a file", "webfetch": "open a web page",
             "external_directory": "work outside the project folder", "edit.protected": "change a protected file"}
    what = words.get(action, action)
    detail = request.get("message") or ("\n" + "\n".join(_short(r, 300) for r in resources[:3]) if resources else "")
    return f"LocalCode wants to {what}.{(' ' + detail) if detail and not detail.startswith(chr(10)) else detail}"


# ── one reply ────────────────────────────────────────────────────────


class Turn(threading.Thread):
    """Watches the session from a prompt until it goes idle, and reports back to the chat."""

    def __init__(self, bridge: "Bridge", chat_id: int, sid: str, baseline: str | None) -> None:
        super().__init__(daemon=True, name="telegram-turn")
        self.bridge = bridge
        self.chat_id = chat_id
        self.sid = sid
        self.baseline = baseline
        self.more = False          # another prompt arrived while this one ran

    def run(self) -> None:
        try:
            self._run()
        except Exception as error:  # noqa: BLE001
            self.bridge.log(f"telegram: reply failed: {type(error).__name__}")
            self.bridge.send(self.chat_id, f"Something went wrong on the Mac: {error}")
        finally:
            self.bridge.turn_done(self)

    def _run(self) -> None:
        b = self.bridge
        clock = b.clock
        started = clock()
        last_typing = -1e9
        steps: list[str] = []
        step_msg = None
        step_shown = 0
        step_edit = -1e9
        seen_tools: set[str] = set()
        seen_files: set[str] = set()
        photos = 0
        while not b.stopping.is_set():
            now = clock()
            if now - last_typing >= TYPING_EVERY_S:
                b.api_call("sendChatAction", {"chat_id": self.chat_id, "action": "typing"})
                last_typing = now
            msgs = [m for m in b.agent.messages(self.sid) if self.baseline is None or str(m.get("id", "")) > self.baseline]
            self._permissions()
            for m in msgs:
                if m.get("type") != "assistant":
                    continue
                for part in m.get("content") or []:
                    if part.get("type") != "tool":
                        continue
                    state = part.get("state") or {}
                    pid = str(part.get("id"))
                    if state.get("status") in ("completed", "error") and pid not in seen_tools:
                        seen_tools.add(pid)
                        steps.append(tool_line(part))
                    for item in state.get("content") or []:
                        uri = str(item.get("uri") or "") if isinstance(item, dict) else ""
                        if (item.get("type") == "file" and str(item.get("mime", "")).startswith("image/")
                                and uri and uri not in seen_files and photos < MAX_PHOTOS_PER_REPLY):
                            seen_files.add(uri)
                            if b.send_photo(self.chat_id, uri, str(item.get("mime"))):
                                photos += 1
            if len(steps) > step_shown and now - step_edit >= STEP_EDIT_EVERY_S:
                text = f"Working: {steps[-1]}" + (f" ({len(steps)} steps)" if len(steps) > 1 else "")
                if step_msg is None:
                    step_msg = b.send(self.chat_id, text)
                else:
                    b.api_call("editMessageText", {"chat_id": self.chat_id, "message_id": step_msg, "text": text})
                step_shown, step_edit = len(steps), now
            idle_at = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("type") == "idle"), None)
            if idle_at is not None and not any(m.get("type") == "user" for m in msgs[idle_at + 1:]):
                self._answer(msgs[: idle_at + 1], msgs[idle_at])
                if step_msg is not None:
                    b.api_call("deleteMessage", {"chat_id": self.chat_id, "message_id": step_msg})
                    step_msg = None
                with b.lock:
                    if not self.more:
                        return
                    self.more = False
                self.baseline = str(msgs[idle_at].get("id"))
                steps, step_shown, started = [], 0, clock()
                continue
            if not msgs and now - started > NO_START_S and not b.agent.active(self.sid):
                b.send(self.chat_id, "LocalCode did not start on that message. Try again, or send /status.")
                return
            b.stopping.wait(TURN_POLL_S)

    def _permissions(self) -> None:
        b = self.bridge
        for request in b.agent.permissions(self.sid):
            rid = str(request.get("id"))
            if rid in b.asked:
                continue
            key = secrets.token_hex(4)
            b.asked[rid] = key
            b.pending[key] = (self.sid, rid)
            buttons = [[{"text": "Allow once", "callback_data": f"p:{key}:once"},
                        {"text": "Always", "callback_data": f"p:{key}:always"},
                        {"text": "Deny", "callback_data": f"p:{key}:reject"}]]
            b.send(self.chat_id, describe_permission(request), reply_markup={"inline_keyboard": buttons})

    def _answer(self, msgs: list[dict], idle: dict) -> None:
        b = self.bridge
        text = ""
        for m in reversed(msgs):
            if m.get("type") != "assistant":
                continue
            text = "\n\n".join(str(p.get("text") or "").strip() for p in m.get("content") or []
                               if p.get("type") == "text" and str(p.get("text") or "").strip())
            if text:
                break
        outcome = idle.get("outcome")
        if outcome == "failed":
            failure = f"LocalCode stopped with an error: {error_text(idle.get('error'))}"
            text = f"{text}\n\n{failure}" if text else failure
        elif outcome == "interrupted":
            text = f"{text}\n\n(Stopped.)" if text else "Stopped."
        for piece in split_text(text or "Done."):
            b.send(self.chat_id, piece)


# ── the bridge ───────────────────────────────────────────────────────


class Bridge:
    def __init__(self, *, agent: Agent | None, control: Control | None, log, stopping: threading.Event,
                 api_factory=telegram.BotAPI, enabled=telegram.experimental_enabled, clock=time.monotonic,
                 wall=time.time) -> None:
        self.agent = agent
        self.control = control
        self.log = log
        self.stopping = stopping
        self.api_factory = api_factory
        self.enabled = enabled
        self.clock = clock
        self.wall = wall
        self.lock = threading.Lock()
        self.api = None
        self.token: str | None = None
        self.bad_token: str | None = None
        self.offset: int | None = None
        self.started_wall = wall()
        self.turn: Turn | None = None
        self.asked: dict[str, str] = {}
        self.pending: dict[str, tuple[str, str]] = {}
        self.models: list[dict] = []
        self.strangers: dict[int, float] = {}
        self.active = False

    # Telegram calls that never raise: a failed send is logged, not fatal.

    def api_call(self, method: str, params: dict, **kw):
        if self.api is None:
            return None
        try:
            return self.api.call(method, params, **kw)
        except (TelegramError, NetworkError) as error:
            self.log(f"telegram: {method} failed: {telegram.scrub(str(error), self.token)}")
            return None

    def send(self, chat_id: int, text: str, **extra) -> int | None:
        result = None
        for piece in split_text(text) or [""]:
            result = self.api_call("sendMessage", {"chat_id": chat_id, "text": piece, **extra})
        return result.get("message_id") if isinstance(result, dict) else None

    def send_photo(self, chat_id: int, uri: str, mime: str) -> bool:
        data = None
        try:
            if uri.startswith("data:"):
                data = base64.b64decode(uri.split(",", 1)[1])
            elif uri.startswith("media:") and self.agent is not None:
                data = self.agent.media(uri.split(":", 1)[1])
            elif uri.startswith("file://"):
                path = Path(urllib.parse.unquote(urllib.parse.urlsplit(uri).path))
                if path.is_file() and path.stat().st_size < 10 * 1024 * 1024:
                    data = path.read_bytes()
        except (ValueError, OSError, LookupError, AgentError, IndexError):
            data = None
        if not data:
            return False
        ext = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif"}.get(mime, "png")
        return self.api_call("sendPhoto", {"chat_id": str(chat_id)},
                             files={"photo": (f"screenshot.{ext}", data, mime)}, timeout=60) is not None

    # the polling loop

    def run(self) -> None:
        backoff = BACKOFF_START_S
        try:
            while not self.stopping.is_set():
                cfg = telegram.load()
                token = cfg.get("token")
                if not token or not self.enabled() or token == self.bad_token:
                    self._pause()
                    self.stopping.wait(IDLE_CHECK_S)
                    continue
                if token != self.token:
                    self.token, self.api, self.offset = token, self.api_factory(token), None
                    self.bad_token = None
                    self.api_call("setMyCommands", {"commands": [{"command": c, "description": d} for c, d in COMMANDS]})
                if not self.active:
                    self.active = True
                    self.log(f"telegram: answering as @{cfg.get('bot_username') or 'bot'}")
                try:
                    params: dict = {"timeout": POLL_TIMEOUT_S, "allowed_updates": ["message", "callback_query"]}
                    if self.offset is not None:
                        params["offset"] = self.offset
                    updates = self.api.call("getUpdates", params, timeout=POLL_TIMEOUT_S + 15)
                    backoff = BACKOFF_START_S
                except TelegramError as error:
                    if error.code in (401, 404):
                        self.bad_token = token
                        self.log("telegram: Telegram no longer accepts the bot token; run `localcode telegram setup` again")
                        continue
                    wait = error.retry_after or backoff
                    if error.code == 409:
                        self.log("telegram: another program is reading this bot's messages; retrying")
                    else:
                        self.log(f"telegram: getUpdates failed ({error.code}); retrying in {wait:g} s")
                    backoff = min(backoff * 2, BACKOFF_MAX_S)
                    self.stopping.wait(wait)
                    continue
                except NetworkError:
                    self.stopping.wait(backoff)
                    backoff = min(backoff * 2, BACKOFF_MAX_S)
                    continue
                for update in updates or []:
                    self.offset = int(update.get("update_id", 0)) + 1
                    try:
                        self.handle(update)
                    except Exception as error:  # noqa: BLE001
                        self.log(f"telegram: could not handle a message: {type(error).__name__}: "
                                 f"{telegram.scrub(str(error), self.token)}")
        finally:
            self._pause()

    def _pause(self) -> None:
        if self.active:
            self.active = False
            self.log("telegram: not answering (Experimental features off or no bot set up)")
        if self.agent is not None and (self.turn is None or not self.turn.is_alive()):
            self.agent.close()

    # one update

    def handle(self, update: dict) -> None:
        cfg = telegram.load()
        if "callback_query" in update:
            return self._callback(update["callback_query"], cfg)
        msg = update.get("message")
        if not isinstance(msg, dict):
            return
        chat = msg.get("chat") or {}
        sender = msg.get("from") or {}
        chat_id, user_id = chat.get("id"), sender.get("id")
        text = str(msg.get("text") or msg.get("caption") or "").strip()
        if chat_id is None:
            return
        if not cfg.get("user_id"):
            if chat.get("type") != "private":
                return
            if text.startswith("/pair") and user_id is not None:
                code = text[len("/pair"):].strip().split("@")[0].strip()
                result = telegram.try_pair(code, int(user_id), int(chat_id))
                if result == "paired":
                    self.log("telegram: paired with a Telegram account")
                    self.send(chat_id, "Paired. This bot now answers only you.\n\n" + HELP)
                elif result == "expired":
                    self.send(chat_id, "That code has expired. Get a new one on the Mac with "
                                       "`localcode telegram status` or in LocalCode's settings.")
                else:
                    self.send(chat_id, "That code is not right.")
            else:
                self.send(chat_id, "Send /pair and the six-digit code LocalCode showed you.")
            return
        if user_id != cfg.get("user_id") or chat_id != cfg.get("chat_id"):
            last = self.strangers.get(chat_id, -1e9)
            if self.clock() - last >= STRANGER_REPLY_EVERY_S:
                self.strangers[chat_id] = self.clock()
                self.send(chat_id, PRIVATE)
            return
        date = msg.get("date")
        if isinstance(date, (int, float)) and date < self.started_wall - STALE_MESSAGE_S:
            return
        if text.startswith("/"):
            command, _, rest = text[1:].partition(" ")
            command = command.split("@")[0].lower()
            handler = {"start": self._help, "help": self._help, "new": self._new, "stop": self._stop,
                       "status": self._status, "models": self._models, "model": self._model,
                       "pair": lambda c, r: self.send(c, "This bot is already paired.")}.get(command)
            if handler is not None:
                return handler(chat_id, rest.strip())
        files = []
        if msg.get("photo"):
            image = self._photo(chat_id, msg["photo"])
            if image is None:
                return
            files.append(image)
        elif msg.get("document") and str((msg["document"] or {}).get("mime_type", "")).startswith("image/"):
            image = self._photo(chat_id, [msg["document"]], mime=msg["document"]["mime_type"])
            if image is None:
                return
            files.append(image)
        if not text and not files:
            self.send(chat_id, "Send text or a photo.")
            return
        self.prompt(chat_id, text or "What is in this image?", files)

    def _photo(self, chat_id: int, sizes: list, mime: str = "image/jpeg") -> dict | None:
        status = self.control.status() if self.control else None
        if status is not None and not status.get("vision"):
            self.send(chat_id, "The model on the Mac can't see images. Send /models to pick one that can, "
                               "or describe it in words.")
            return None
        best = max(sizes, key=lambda s: int(s.get("file_size") or 0) or int(s.get("width") or 0))
        info = self.api_call("getFile", {"file_id": best.get("file_id")})
        if not isinstance(info, dict) or not info.get("file_path"):
            self.send(chat_id, "Could not get that photo from Telegram. Try sending it again.")
            return None
        try:
            data = self.api.download(info["file_path"])
        except (TelegramError, NetworkError):
            self.send(chat_id, "Could not get that photo from Telegram. Try sending it again.")
            return None
        uri = f"data:{mime};base64,{base64.b64encode(data).decode()}"
        return {"uri": uri, "name": Path(str(info["file_path"])).name or "photo.jpg"}

    # prompting

    def prompt(self, chat_id: int, text: str, files: list[dict]) -> None:
        if self.agent is None or self.control is None:
            self.send(chat_id, "LocalCode answers here once it is serving on the Mac (`localcode serve --install`).")
            return
        status = self.control.status()
        if status is None:
            self.send(chat_id, NO_SERVICE)
            return
        if status.get("state") in ("loading", "downloading", "stopping"):
            self.send(chat_id, "The Mac's model is still loading. Try again in a minute.")
            return
        if not status.get("current") or status.get("state") in ("error", "stopped", "idle"):
            self.send(chat_id, NOT_LOADED)
            return
        try:
            sid = self._session()
            msgs = self.agent.messages(sid, limit=1)
            baseline = str(msgs[-1]["id"]) if msgs else None
            self.api_call("sendChatAction", {"chat_id": chat_id, "action": "typing"})
            self.agent.prompt(sid, text, files)
        except AgentError as error:
            self.send(chat_id, str(error))
            return
        except LookupError:
            telegram.update(lambda d: d.pop("session_id", None))
            self.send(chat_id, "That conversation is gone on the Mac. Send your message again to start a new one.")
            return
        with self.lock:
            if self.turn is not None and self.turn.is_alive() and self.turn.sid == sid:
                self.turn.more = True
                return
            self.turn = Turn(self, chat_id, sid, baseline)
            self.turn.start()

    def turn_done(self, turn: Turn) -> None:
        with self.lock:
            if self.turn is turn:
                self.turn = None

    def _session(self) -> str:
        sid = telegram.load().get("session_id")
        if sid and self.agent.session_exists(sid):
            return sid
        sid = self.agent.create_session()
        telegram.update(lambda d: d.__setitem__("session_id", sid))
        return sid

    # commands

    def _help(self, chat_id: int, _rest: str) -> None:
        self.send(chat_id, HELP)

    def _new(self, chat_id: int, _rest: str) -> None:
        telegram.update(lambda d: d.pop("session_id", None))
        self.send(chat_id, "Started a new conversation.")

    def _stop(self, chat_id: int, _rest: str) -> None:
        sid = telegram.load().get("session_id")
        if not sid or self.agent is None:
            self.send(chat_id, "Nothing is running.")
            return
        try:
            stopped = self.agent.interrupt(sid)
        except (AgentError, LookupError):
            stopped = False
        if not stopped:
            self.send(chat_id, "Nothing is running.")

    def _status(self, chat_id: int, _rest: str) -> None:
        status = self.control.status() if self.control else None
        if status is None:
            self.send(chat_id, NO_SERVICE)
            return
        model = status.get("current")
        state = (status.get("state") or "") if isinstance(status.get("state"), str) else ""
        lines = [f"Model: {model or 'none loaded'}" + (f" ({state})" if state and state != "ready" else "")]
        if model:
            lines.append("Images: " + ("yes" if status.get("vision") else "no"))
        running = self.turn is not None and self.turn.is_alive()
        lines.append("Working on a reply." if running else "Idle.")
        self.send(chat_id, "\n".join(lines))

    def _models(self, chat_id: int, _rest: str) -> None:
        if self.control is None:
            self.send(chat_id, NO_SERVICE)
            return
        self.models = self.control.installed()
        if not self.models:
            self.send(chat_id, "No models are downloaded on the Mac. Download one in LocalCode on the Mac or "
                               "from the phone app.")
            return
        lines = [f"{i}. {m['name']}" + (f", {m['size_gb']} GB" if m.get("size_gb") else "")
                 + ("  (loaded)" if m["current"] else "") for i, m in enumerate(self.models, 1)]
        self.send(chat_id, "Models on the Mac:\n" + "\n".join(lines) + "\n\nSwitch with /model and a number, "
                           "like /model 2. A reply in progress stops.")

    def _model(self, chat_id: int, rest: str) -> None:
        if self.control is None:
            self.send(chat_id, NO_SERVICE)
            return
        if not rest:
            self.send(chat_id, "Send /models first, then /model and a number from that list.")
            return
        if not self.models:
            self.models = self.control.installed()
        choice = None
        if rest.isdigit() and 1 <= int(rest) <= len(self.models):
            choice = self.models[int(rest) - 1]
        else:
            wanted = rest.lower()
            choice = next((m for m in self.models if wanted in (str(m.get("alias") or "").lower(),
                                                                  m["filename"].lower(), m["name"].lower())), None)
        if choice is None:
            self.send(chat_id, "That isn't in the list. Send /models to see the models on the Mac.")
            return
        result = self.control.select(choice["group"], choice["filename"])
        if result.get("error"):
            self.send(chat_id, f"Could not switch: {result['error']}")
            return
        if result.get("already_loaded"):
            self.send(chat_id, f"{choice['name']} is already loaded.")
            return
        self.send(chat_id, f"Loading {choice['name']}. This can take a minute; I'll say when it's ready.")
        threading.Thread(target=self._wait_loaded, args=(chat_id, choice), daemon=True).start()

    def _wait_loaded(self, chat_id: int, choice: dict) -> None:
        deadline = self.clock() + 900
        while not self.stopping.is_set() and self.clock() < deadline:
            status = self.control.status() or {}
            state = status.get("state")
            if status.get("current") == choice.get("alias") and state in ("ready", None):
                self.send(chat_id, f"{choice['name']} is ready.")
                return
            if state == "error":
                self.send(chat_id, f"{choice['name']} did not load: {status.get('detail') or 'see the Mac'}. "
                                   "Send /models to pick another.")
                return
            self.stopping.wait(3)

    def _callback(self, query: dict, cfg: dict) -> None:
        sender = (query.get("from") or {}).get("id")
        if not cfg.get("user_id") or sender != cfg.get("user_id"):
            self.api_call("answerCallbackQuery", {"callback_query_id": query.get("id"), "text": PRIVATE})
            return
        data = str(query.get("data") or "")
        parts = data.split(":")
        message = query.get("message") or {}
        if len(parts) != 3 or parts[0] != "p" or parts[2] not in ("once", "always", "reject"):
            self.api_call("answerCallbackQuery", {"callback_query_id": query.get("id")})
            return
        target = self.pending.pop(parts[1], None)
        label = {"once": "Allowed once.", "always": "Always allowed.", "reject": "Denied."}[parts[2]]
        if target is None or self.agent is None:
            outcome = "That request is no longer waiting."
        else:
            try:
                self.agent.reply_permission(target[0], target[1], parts[2])
                outcome = label
            except LookupError:
                outcome = "That request is no longer waiting."
            except AgentError as error:
                outcome = str(error)
        self.api_call("answerCallbackQuery", {"callback_query_id": query.get("id"), "text": outcome})
        if message.get("message_id") is not None:
            self.api_call("editMessageText", {"chat_id": (message.get("chat") or {}).get("id"),
                                              "message_id": message["message_id"],
                                              "text": f"{message.get('text') or ''}\n\n{outcome}".strip()})


def start(*, ui_bin: Path, workspace: Path, env_provider, port_provider, log, stopping: threading.Event) -> threading.Thread:
    """Run the bridge in a thread for `localcode serve`."""
    agent = Agent(AgentServer(ui_bin, env_provider, workspace, log), workspace)
    bridge = Bridge(agent=agent, control=Control(port_provider), log=log, stopping=stopping)

    def run() -> None:
        try:
            bridge.run()
        except Exception as error:  # noqa: BLE001
            log(f"telegram: stopped after an error: {type(error).__name__}")

    thread = threading.Thread(target=run, daemon=True, name="telegram")
    thread.start()
    return thread


__all__ = ["Agent", "AgentServer", "Bridge", "Control", "split_text", "start"]
