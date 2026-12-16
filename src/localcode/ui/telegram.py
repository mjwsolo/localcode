"""Telegram: chat with this Mac's LocalCode from Telegram.

  `localcode telegram setup`  the user makes a bot with @BotFather and pastes its token here (never echoed or
                              logged); LocalCode checks it with getMe, keeps it owner-only in ~/.localcode/telegram.json
                              and shows a six-digit code. Sending `/pair <code>` to the bot from Telegram makes that
                              account the only one the bot answers. Everyone else is told "This LocalCode is private."
  `localcode telegram status` whether it is set up and paired
  `localcode telegram off`    forget the token and the paired account

`localcode serve` runs the bridge (telegram_bridge.py) while Experimental features are on: it long-polls the Bot API
over HTTPS (outbound only, no webhook, no open port) and talks to a LocalCode agent server of its own on 127.0.0.1.
The phone app's Settings use the same functions through the supervisor's /telegram routes.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path

API = "https://api.telegram.org"
TEXT_LIMIT = 4096
PAIR_CODE_TTL_S = 3600.0
PAIR_MISSES = 5            # wrong codes before the code is replaced
PRIVATE = "This LocalCode is private."
EXPERIMENTAL_OFF = "Telegram is an experimental feature. Turn on Experimental features in /settings first."
TOKEN_RE = re.compile(r"^\d{5,15}:[A-Za-z0-9_-]{30,64}$")


# ── where it is kept ─────────────────────────────────────────────────


def config_path() -> Path:
    from localcode.paths import global_state_dir
    return global_state_dir() / "telegram.json"


def load() -> dict:
    try:
        data = json.loads(config_path().read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(data: dict) -> None:
    from localcode.paths import write_private
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write_private(tmp, json.dumps(data, indent=1))
    os.replace(tmp, path)


@contextmanager
def _locked():
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def update(change) -> dict:
    """Read, change (a function that edits the dict in place) and write under a lock: the supervisor, the CLI and
    the bridge all write this file."""
    with _locked():
        data = load()
        change(data)
        _write(data)
        return data


def forget() -> bool:
    with _locked():
        existed = config_path().exists()
        config_path().unlink(missing_ok=True)
        return existed


def experimental_enabled() -> bool:
    from localcode.hf_community import enabled
    return enabled()


def set_experimental(on: bool) -> None:
    """The same switch as Experimental features in /settings (cli.json experimental.enabled)."""
    from localcode.hf_community import config_dir
    path = config_dir() / "cli.json"
    try:
        cli = json.loads(path.read_text())
    except (OSError, ValueError):
        cli = {}
    if not isinstance(cli, dict):
        cli = {}
    section = cli.get("experimental") if isinstance(cli.get("experimental"), dict) else {}
    cli["experimental"] = {**section, "enabled": on}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cli, indent=2))
    os.replace(tmp, path)


# ── the Bot API ──────────────────────────────────────────────────────


class TelegramError(Exception):
    """Telegram answered with an error. Never carries the token."""

    def __init__(self, code: int, description: str, retry_after: float | None = None) -> None:
        super().__init__(description)
        self.code = code
        self.description = description
        self.retry_after = retry_after


class NetworkError(Exception):
    """Telegram could not be reached."""


def scrub(text: str, token: str | None) -> str:
    """Anything that might quote a request URL, with the token taken out."""
    text = str(text)
    if token:
        text = text.replace(token, "[token]")
    return re.sub(r"bot\d{5,15}:[A-Za-z0-9_-]+", "bot[token]", text)


def _multipart(fields: dict, files: dict) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = bytearray()
    for name, value in fields.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n").encode()
        out += (value if isinstance(value, str) else json.dumps(value)).encode() + b"\r\n"
    for name, (filename, data, mime) in files.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n"
                f"Content-Type: {mime}\r\n\r\n").encode()
        out += data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


class BotAPI:
    """The few Bot API calls LocalCode needs, over HTTPS with the standard library."""

    def __init__(self, token: str, *, base: str = API, opener=None) -> None:
        self._token = token
        self._base = base
        self._open = opener or urllib.request.build_opener().open

    def call(self, method: str, params: dict | None = None, *, files: dict | None = None, timeout: float = 30.0):
        url = f"{self._base}/bot{self._token}/{method}"
        if files:
            body, ctype = _multipart(params or {}, files)
        else:
            body, ctype = json.dumps(params or {}).encode(), "application/json"
        request = urllib.request.Request(url, data=body, headers={"Content-Type": ctype}, method="POST")
        try:
            with self._open(request, timeout=timeout) as response:
                answer = json.loads(response.read())
        except urllib.error.HTTPError as error:
            try:
                answer = json.loads(error.read())
            except Exception:  # noqa: BLE001
                raise TelegramError(error.code, f"HTTP {error.code}") from None
        except (urllib.error.URLError, OSError, ValueError) as error:
            reason = getattr(error, "reason", error)
            raise NetworkError(scrub(str(reason), self._token)) from None
        if not isinstance(answer, dict):
            raise TelegramError(0, "unexpected answer")
        if not answer.get("ok"):
            retry = (answer.get("parameters") or {}).get("retry_after")
            raise TelegramError(int(answer.get("error_code") or 0),
                                scrub(str(answer.get("description") or "error"), self._token),
                                float(retry) if retry else None)
        return answer.get("result")

    def download(self, file_path: str, *, timeout: float = 60.0, limit: int = 20 * 1024 * 1024) -> bytes:
        request = urllib.request.Request(f"{self._base}/file/bot{self._token}/{file_path}")
        try:
            with self._open(request, timeout=timeout) as response:
                data = response.read(limit + 1)
        except (urllib.error.URLError, OSError) as error:
            raise NetworkError(scrub(str(getattr(error, "reason", error)), self._token)) from None
        if len(data) > limit:
            raise TelegramError(0, "file too large")
        return data


# ── setup and pairing (CLI and supervisor routes) ────────────────────


class SetupError(Exception):
    """A setup problem to show the user as is."""


def new_pair_code() -> str:
    return f"{secrets.randbelow(10**6):06d}"


def _fresh_code(data: dict, now: float) -> None:
    data["pair_code"] = new_pair_code()
    data["pair_created"] = now
    data["pair_misses"] = 0


def setup(token: str, *, api_factory=BotAPI, now=time.time) -> dict:
    """Check a bot token with getMe and keep it. Returns {bot_username, pair_code}. A new token forgets the
    previously paired account and the chat's session."""
    token = (token or "").strip()
    if not TOKEN_RE.match(token):
        raise SetupError("That doesn't look like a bot token. Copy the whole token @BotFather sent "
                         "(numbers, a colon, then letters).")
    try:
        me = api_factory(token).call("getMe", timeout=15)
    except TelegramError as error:
        if error.code in (401, 404):
            raise SetupError("Telegram did not accept that token. Check it in @BotFather and paste it again.") from None
        raise SetupError(f"Telegram answered with an error: {error.description}") from None
    except NetworkError:
        raise SetupError("Could not reach Telegram. Check this Mac's internet connection and try again.") from None
    if not isinstance(me, dict) or not me.get("is_bot") or not me.get("username"):
        raise SetupError("That token does not belong to a bot.")

    def change(data: dict) -> None:
        same = data.get("token") == token
        if not same:
            data.clear()
        data.update(token=token, bot_username=str(me["username"]), bot_id=me.get("id"))
        if not data.get("user_id"):
            _fresh_code(data, now())

    data = update(change)
    return {"bot_username": data["bot_username"], "pair_code": data.get("pair_code") if not data.get("user_id") else None}


def status_info(*, now=time.time) -> dict:
    """{configured, bot_username, paired, pair_code?}. While not paired, a code that expired or took too many wrong
    tries is replaced, so the code shown always works. Never includes the token."""
    data = load()
    if not data.get("token"):
        return {"configured": False, "bot_username": None, "paired": False}
    if data.get("user_id"):
        return {"configured": True, "bot_username": data.get("bot_username"), "paired": True}

    def change(d: dict) -> None:
        if not d.get("user_id") and (not d.get("pair_code") or code_expired(d, now())):
            _fresh_code(d, now())

    data = update(change)
    return {"configured": True, "bot_username": data.get("bot_username"), "paired": bool(data.get("user_id")),
            **({} if data.get("user_id") else {"pair_code": data.get("pair_code")})}


def code_expired(data: dict, now: float) -> bool:
    return (now - float(data.get("pair_created") or 0) > PAIR_CODE_TTL_S
            or int(data.get("pair_misses") or 0) >= PAIR_MISSES)


def try_pair(code: str, user_id: int, chat_id: int, *, now=time.time) -> str:
    """"paired", "wrong", "expired" or "taken" (already paired to someone)."""
    result = {"value": "wrong"}

    def change(data: dict) -> None:
        if data.get("user_id"):
            result["value"] = "taken"
            return
        if not data.get("pair_code") or code_expired(data, now()):
            result["value"] = "expired"
            return
        if secrets.compare_digest(str(data["pair_code"]), code.strip()):
            data.update(user_id=user_id, chat_id=chat_id, paired_at=now())
            for key in ("pair_code", "pair_created", "pair_misses"):
                data.pop(key, None)
            result["value"] = "paired"
        else:
            data["pair_misses"] = int(data.get("pair_misses") or 0) + 1

    update(change)
    return result["value"]


# ── `localcode telegram` ─────────────────────────────────────────────

HELP = """usage: localcode telegram <setup | status | off>

Chat with this Mac's LocalCode from Telegram (an experimental feature).

  setup    connect a Telegram bot you create with @BotFather, then pair your
           Telegram account with a six-digit code
  status   whether a bot is connected and paired
  off      forget the bot token and the paired account

The bot answers while `localcode serve` runs on this Mac.
"""


def _serving() -> bool:
    try:
        from localcode.ui.serve import _serve_pids
        return bool(_serve_pids())
    except Exception:  # noqa: BLE001
        return False


def cmd_setup(*, ask=input, secret=None, out=print, api_factory=BotAPI, wait_s: float = 600.0,
              sleep=time.sleep, interactive=None) -> int:
    import getpass
    secret = secret or getpass.getpass
    interactive = sys.stdin.isatty() if interactive is None else interactive
    if not experimental_enabled():
        if not interactive:
            out(EXPERIMENTAL_OFF)
            return 1
        answer = ask("Telegram is an experimental feature. Turn on Experimental features now? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            out(EXPERIMENTAL_OFF)
            return 1
        set_experimental(True)
        out("Experimental features are on.")
    out("1. In Telegram, open @BotFather, send /newbot and follow the steps.")
    out("2. BotFather sends you a token. Paste it here (it stays hidden).")
    token = secret("Bot token: ")
    try:
        result = setup(token, api_factory=api_factory)
    except SetupError as error:
        out(str(error))
        return 1
    bot = result["bot_username"]
    if not result.get("pair_code"):
        out(f"Connected to @{bot}. Your Telegram account is already paired.")
        return 0
    out(f"Connected to @{bot}.")
    out(f"3. In Telegram, open @{bot} and send:  /pair {result['pair_code']}")
    out("   The code works for one hour.")
    if not _serving():
        out("LocalCode answers in Telegram while it serves on this Mac. Start it with: localcode serve --install")
    if not interactive or not _serving():
        return 0
    out("Waiting for your message in Telegram (Ctrl-C to stop waiting)...")
    deadline = time.monotonic() + wait_s
    try:
        while time.monotonic() < deadline:
            if load().get("user_id"):
                out("Paired. Send a message to the bot to talk to LocalCode.")
                return 0
            sleep(2)
    except KeyboardInterrupt:
        out("")
    out("Not paired yet. The code still works; check it any time with `localcode telegram status`.")
    return 0


def cmd_status(*, out=print) -> int:
    info = status_info()
    if not info["configured"]:
        out("Telegram: not set up (run `localcode telegram setup`)")
        return 0
    out(f"Telegram bot: @{info['bot_username']}")
    if info["paired"]:
        out("Paired: yes, with one Telegram account")
    else:
        out(f"Paired: not yet. In Telegram, send @{info['bot_username']} this:  /pair {info['pair_code']}")
    if not experimental_enabled():
        out("Experimental features are off, so the bot is not answering. Turn them on in /settings.")
    elif not _serving():
        out("LocalCode is not serving on this Mac, so the bot is not answering. Start it with: localcode serve --install")
    else:
        out("Answering: yes")
    return 0


def cmd_off(*, out=print) -> int:
    if forget():
        out("Telegram is off: the bot token and the paired account are forgotten. "
            "You can delete the bot in @BotFather with /deletebot.")
    else:
        out("Telegram is not set up; nothing to turn off.")
    return 0


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(HELP, end="")
        return 0 if argv else 2
    if argv[0] == "setup":
        return cmd_setup()
    if argv[0] == "status":
        return cmd_status()
    if argv[0] == "off":
        return cmd_off()
    print(HELP, end="", file=sys.stderr)
    return 2
