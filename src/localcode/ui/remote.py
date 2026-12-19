"""`localcode remote pair | devices | signout`: manage the phones and computers that
may use this Mac's LocalCode, through the host's control socket.

`localcode serve` runs `localcode-ui host`, which listens on <run dir>/host.sock
(owner-only) for newline-delimited JSON:

  {"op":"state"}                      -> {port, addresses, devices, requests, problem?}
  {"op":"pair"}                       -> {link, qr, expiresIn}
  {"op":"approve","digits":"123456"}  -> {result: approved | wrong | denied}
  {"op":"deny","id":...}              -> {ok}
  {"op":"revoke"}                     -> {ok}
  {"op":"revoke-device","id":...}     -> {ok}

Pairing has the same security as /remote in a LocalCode window: the phone shows
six digits and a person types them here. Works over `ssh -t`.
"""
from __future__ import annotations

import json
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

from localcode.ui import run_dir

NOT_SERVING = "LocalCode isn't serving on this Mac. Run: localcode serve --install"

PROBLEMS = {
    "no-tailscale": "Tailscale isn't running on this Mac. Install it from tailscale.com/download, sign in, "
                    "and LocalCode picks it up within a minute.",
    "no-tailscale-cli": "Tailscale's command line tool isn't available. In the Tailscale app, open Settings "
                        "and install the CLI integration, then try again.",
    "network-overlap": "This Mac's Wi-Fi or Ethernet network uses the same addresses as Tailscale, so phone "
                       "access stays off here. Switch to another network.",
}


class HostError(Exception):
    """The host answered with an error, or not at all."""


class HostUnavailable(HostError):
    """No host is listening: LocalCode is not serving on this Mac."""

    def __init__(self) -> None:
        super().__init__(NOT_SERVING)


def socket_path() -> Path:
    return run_dir() / "host.sock"


def request(message: dict, *, timeout: float = 10.0, path: Path | None = None) -> dict:
    """Send one JSON request to the host and return its JSON answer. An answer
    carrying "error" raises HostError, except a state answer: while sharing is
    not on, state reports why in "error" beside the usual fields."""
    path = path or socket_path()
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        try:
            sock.connect(str(path))
        except (FileNotFoundError, ConnectionRefusedError):
            raise HostUnavailable() from None
        sock.sendall(json.dumps(message).encode() + b"\n")
        data = b""
        while b"\n" not in data:
            chunk = sock.recv(65536)
            if not chunk:
                break
            data += chunk
    except HostUnavailable:
        raise
    except OSError as error:
        raise HostError(f"LocalCode's phone access did not answer ({error}). "
                        "Check it with `localcode serve --status`.") from None
    finally:
        sock.close()
    try:
        answer = json.loads(data.split(b"\n", 1)[0])
    except ValueError:
        raise HostError("LocalCode's phone access sent an answer this version cannot read. "
                        "Update LocalCode with `uv tool install --reinstall localcode`.") from None
    if not isinstance(answer, dict):
        raise HostError("LocalCode's phone access sent an unexpected answer.")
    if answer.get("error") and message.get("op") != "state":
        raise HostError(str(answer["error"]))
    return answer


def problem_text(problem: str) -> str:
    return PROBLEMS.get(problem, f"Phone access cannot start ({problem}).")


def not_sharing(state: dict) -> str | None:
    """Why phone access is not on yet, or None when it is."""
    if state.get("problem"):
        return problem_text(state["problem"])
    if not state.get("port"):
        detail = state.get("error")
        return f"Phone access is still starting ({detail})." if detail else "Phone access is still starting."
    return None


def urls(state: dict) -> list[str]:
    """The addresses to open on a paired phone, http://host:port/."""
    port = state.get("port")
    out = []
    for address in state.get("addresses") or []:
        host = address.get("host") if isinstance(address, dict) else None
        if host and port:
            out.append(f"http://[{host}]:{port}/" if ":" in host else f"http://{host}:{port}/")
    return out


def when(stamp) -> str:
    """A device time (milliseconds since 1970, as the host keeps it) for people."""
    try:
        value = float(stamp)
    except (TypeError, ValueError):
        return "never"
    if value <= 0:
        return "never"
    if value > 1e11:
        value /= 1000
    moment = datetime.fromtimestamp(value)
    today = datetime.now().date()
    if moment.date() == today:
        return f"today at {moment:%H:%M}"
    if (today - moment.date()).days == 1:
        return f"yesterday at {moment:%H:%M}"
    return f"{moment:%d %b %Y}"


def _fail(message: str) -> int:
    print(f"localcode: {message}", file=sys.stderr)
    return 1


def _state() -> dict:
    return request({"op": "state"})


def pair(*, ask=input, sleep=time.sleep, clock=time.monotonic, out=print) -> int:
    try:
        state = _state()
    except HostError as error:
        return _fail(str(error))
    if state.get("problem"):
        return _fail(problem_text(state["problem"]))
    if not state.get("port"):
        return _fail(f"{not_sharing(state)} Try again in a minute; `localcode serve --status` shows its state.")
    before = {r.get("id") for r in state.get("requests") or [] if isinstance(r, dict)}
    try:
        code = request({"op": "pair"})
    except HostError as error:
        return _fail(str(error))
    try:
        expires = float(code.get("expiresIn") or 300)
    except (TypeError, ValueError):
        expires = 300.0
    if code.get("qr"):
        out(code["qr"])
    out("Point your phone's camera at the code, or open this link on the phone:")
    out(f"  {code.get('link')}")
    out(f"The link works once, for {max(1, round(expires / 60))} minutes. "
        "The phone needs Tailscale, signed in to the same account as this Mac.")
    out("Waiting for your phone...")

    pending = None
    deadline = clock() + expires
    try:
        while pending is None:
            if clock() >= deadline:
                return _fail("the link expired before a phone opened it. Run `localcode remote pair` again.")
            sleep(1.0)
            try:
                state = _state()
            except HostError as error:
                return _fail(str(error))
            fresh = [r for r in state.get("requests") or [] if isinstance(r, dict) and r.get("id") not in before]
            pending = fresh[0] if fresh else None

        out("")
        out(f"{pending.get('name') or 'A device'} at {pending.get('address') or 'an unknown address'} "
            "asks to use LocalCode on this Mac.")
        out("Only allow it if you just opened the link yourself: it will be able to do anything you can do "
            "in LocalCode, including running commands on this Mac.")
        while True:
            typed = ask("Type the six digits shown on your phone (or d to deny): ").strip()
            if typed.lower() in {"d", "deny", "n", "no"}:
                request({"op": "deny", "id": pending.get("id")})
                pending = None
                out("Denied. That device was not paired.")
                return 1
            digits = "".join(ch for ch in typed if not ch.isspace())
            if len(digits) != 6 or not digits.isdigit():
                out("That is not six digits. Look at your phone and type the six digits it shows.")
                continue
            result = request({"op": "approve", "digits": digits}).get("result")
            if result == "approved":
                name = pending.get("name") or "The device"
                pending = None
                out(f"Paired. {name} can now use LocalCode on this Mac.")
                addresses = urls(_state())
                if addresses:
                    out(f"Bookmark {addresses[0]} on it (in Safari: Share, then Add to Home Screen).")
                return 0
            if result == "wrong":
                out("Those digits don't match. Check the phone and try again.")
                continue
            pending = None
            return _fail("the pairing was refused (too many wrong tries, or it expired). "
                         "Run `localcode remote pair` again.")
    except HostError as error:
        return _fail(str(error))
    except (KeyboardInterrupt, EOFError):
        out("")
        if pending is not None:
            try:
                request({"op": "deny", "id": pending.get("id")}, timeout=3)
            except HostError:
                pass
        out("Cancelled. No device was paired.")
        return 130


def devices(*, out=print) -> int:
    try:
        state = _state()
    except HostError as error:
        return _fail(str(error))
    found = state.get("devices") or []
    if not found:
        out("No paired devices. Pair one with `localcode remote pair`.")
        return 0
    width = max(len(str(d.get("name") or "unnamed")) for d in found)
    out(f"{'Device'.ljust(width)}  Last used")
    for device in found:
        out(f"{str(device.get('name') or 'unnamed').ljust(width)}  {when(device.get('lastSeen'))}")
    return 0


def signout(name: str = "", *, ask=input, out=print) -> int:
    """Sign out the named device, or every one. A name two devices share asks which."""
    try:
        found = _state().get("devices") or []
    except HostError as error:
        return _fail(str(error))
    if not found:
        out("No paired devices to sign out.")
        return 0
    everyone = not name
    if name:
        found = [d for d in found if str(d.get("name") or "unnamed").casefold() == name.casefold()]
        if not found:
            return _fail(f"no paired device is called {name!r}. `localcode remote devices` lists them.")
    try:
        if name and len(found) > 1:
            for number, device in enumerate(found, 1):
                out(f"{number}. {device.get('name') or 'unnamed'}, last used {when(device.get('lastSeen'))}")
            pick = ask(f"Which one? [1-{len(found)}] ").strip()
            if not pick.isdecimal() or not 1 <= int(pick) <= len(found):
                out("Nothing changed.")
                return 1
            found = [found[int(pick) - 1]]
        names = ", ".join(str(d.get("name") or "unnamed") for d in found)
        answer = ask(f"Sign out every paired device ({names})? They will need to pair again. [y/N] " if everyone
                     else f"Sign out {names}? It will need to pair again. [y/N] ")
    except (KeyboardInterrupt, EOFError):
        out("")
        answer = ""
    if answer.strip().lower() not in {"y", "yes"}:
        out("Nothing changed.")
        return 1
    try:
        ok = request({"op": "revoke"} if everyone else {"op": "revoke-device", "id": found[0].get("id")}).get("ok")
    except HostError as error:
        if str(error).startswith("unknown op"):
            return _fail("the LocalCode serving this Mac is an older version. Restart it, then try again.")
        return _fail(str(error))
    if not ok:
        return _fail("could not save the sign-out. Try again, or check `localcode serve --status`.")
    out("Signed out every paired device." if everyone else f"Signed out {names}.")
    return 0


HELP = """usage: localcode remote <pair | devices | signout>

Use this Mac's LocalCode from your phone or another computer (needs
`localcode serve`, and Tailscale on both devices).

  pair      show a code for your phone, then type the six digits it shows
  devices   list the paired devices and when they were last used
  signout   sign out every paired device, or one: signout "My iPhone"
"""


def main(argv: list[str]) -> int:
    command = argv[0] if argv else ""
    if command in {"", "-h", "--help", "help"}:
        print(HELP, end="")
        return 0 if command else 2
    if command == "signout":
        return signout(" ".join(argv[1:]).strip())
    if len(argv) > 1:
        print(HELP, end="", file=sys.stderr)
        return 2
    handler = {"pair": pair, "devices": devices}.get(command)
    if handler is None:
        print(f"localcode: unknown remote command {command!r}\n", file=sys.stderr)
        print(HELP, end="", file=sys.stderr)
        return 2
    return handler()
