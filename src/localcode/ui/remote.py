"""`localcode remote [link | devices | signout | allow]`: show the address for this Mac's
LocalCode on a phone, and manage the devices that use it, through the host's control socket.

`localcode serve` runs `localcode-ui host`, which listens on <run dir>/host.sock
(owner-only) for newline-delimited JSON:

  {"op":"state"}                -> {port, addresses, devices, signedOut, problem?}
  {"op":"link"}                 -> {link, qr}
  {"op":"signout","id":...}     -> {ok}   (a device id from state.devices; out until allowed)
  {"op":"allow","node":...}     -> {ok}   (a node from state.signedOut)
  {"op":"revoke"}               -> {ok}   (signs out every device)

There is no pairing: any device signed in to the same Tailscale account as this
Mac gets in. Works over `ssh -t`.
"""
from __future__ import annotations

import json
import socket
import sys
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
                        "Update LocalCode with `pip install -U localcode`.") from None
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
    """The addresses to open on a phone, http://host:port/."""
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


def link(*, out=print) -> int:
    try:
        state = _state()
    except HostError as error:
        return _fail(str(error))
    why = not_sharing(state)
    if why:
        return _fail(f"{why} Try again in a minute; `localcode serve --status` shows its state.")
    try:
        answer = request({"op": "link"})
    except HostError as error:
        return _fail(str(error))
    if answer.get("qr"):
        out(answer["qr"])
    out(f"  {answer.get('link')}")
    out("Open this on a phone or computer signed in to the same Tailscale account as this Mac. "
        "No pairing needed.")
    return 0


def _listing(state: dict) -> list[tuple[str, dict]]:
    """One numbered list: signed-in devices, then signed-out ones."""
    rows = [("in", d) for d in state.get("devices") or [] if isinstance(d, dict)]
    rows += [("out", d) for d in state.get("signedOut") or [] if isinstance(d, dict)]
    return rows


def devices(*, out=print) -> int:
    try:
        state = _state()
    except HostError as error:
        return _fail(str(error))
    rows = _listing(state)
    if not rows:
        out("No devices have used LocalCode on this Mac yet. Run `localcode remote` for the address to open.")
        return 0
    for number, (kind, device) in enumerate(rows, 1):
        name = str(device.get("name") or "unnamed")
        if kind == "in":
            out(f"{number}. {name}, last seen {when(device.get('lastSeen'))}")
        else:
            out(f"{number}. {name}, signed out {when(device.get('at'))} (allow it again with "
                f"`localcode remote allow {number}`)")
    return 0


def _pick(argument: str, rows: list[tuple[str, dict]], kind: str) -> dict | None:
    try:
        number = int(argument)
    except ValueError:
        return None
    if not 1 <= number <= len(rows) or rows[number - 1][0] != kind:
        return None
    return rows[number - 1][1]


def signout(argument: str = "all", *, ask=input, out=print) -> int:
    try:
        state = _state()
    except HostError as error:
        return _fail(str(error))
    rows = _listing(state)
    signed_in = [d for kind, d in rows if kind == "in"]
    if argument != "all":
        device = _pick(argument, rows, "in")
        if device is None:
            return _fail(f"{argument!r} is not a signed-in device. Run `localcode remote devices` for the numbers.")
        try:
            ok = request({"op": "signout", "id": device.get("id")}).get("ok")
        except HostError as error:
            return _fail(str(error))
        if not ok:
            return _fail("could not sign that device out. Try again, or check `localcode serve --status`.")
        out(f"Signed out {device.get('name') or 'the device'}. It stays out until you run "
            f"`localcode remote allow {argument}`.")
        return 0
    if not signed_in:
        out("No devices are signed in.")
        return 0
    names = ", ".join(str(d.get("name") or "unnamed") for d in signed_in)
    try:
        answer = ask(f"Sign out every device ({names})? [y/N] ")
    except (KeyboardInterrupt, EOFError):
        out("")
        answer = ""
    if answer.strip().lower() not in {"y", "yes"}:
        out("Nothing changed.")
        return 1
    try:
        ok = request({"op": "revoke"}).get("ok")
    except HostError as error:
        return _fail(str(error))
    if not ok:
        return _fail("could not sign the devices out. Try again, or check `localcode serve --status`.")
    out("Signed out every device.")
    return 0


def allow(argument: str = "", *, out=print) -> int:
    try:
        rows = _listing(_state())
    except HostError as error:
        return _fail(str(error))
    device = _pick(argument, rows, "out")
    if device is None:
        return _fail("say which signed-out device to allow, by the number from `localcode remote devices`.")
    try:
        ok = request({"op": "allow", "node": device.get("node")}).get("ok")
    except HostError as error:
        return _fail(str(error))
    if not ok:
        return _fail("could not allow that device. Try again, or check `localcode serve --status`.")
    out(f"Allowed {device.get('name') or 'the device'} again.")
    return 0


HELP = """usage: localcode remote [link | devices | signout [N|all] | allow N]

Use this Mac's LocalCode from your phone or another computer (needs
`localcode serve`, and Tailscale on both devices, signed in to the same account).
Nothing to pair: any device on that account gets in.

  link        show the address and a QR code to open on a phone (the default)
  devices     list the devices and when they were last seen
  signout     sign out device N, or all of them (the default); they stay out until allowed
  allow N     let a signed-out device N in again
"""


def main(argv: list[str]) -> int:
    command = argv[0] if argv else "link"
    if command in {"-h", "--help", "help"}:
        print(HELP, end="")
        return 0
    rest = argv[1:]
    if command in {"link", "pair", "devices"} and not rest:
        return {"link": link, "pair": link, "devices": devices}[command]()
    if command == "signout" and len(rest) <= 1:
        return signout(*rest)
    if command == "allow" and len(rest) == 1:
        return allow(rest[0])
    if command not in {"link", "pair", "devices", "signout", "allow"}:
        print(f"localcode: unknown remote command {command!r}\n", file=sys.stderr)
    print(HELP, end="", file=sys.stderr)
    return 2
