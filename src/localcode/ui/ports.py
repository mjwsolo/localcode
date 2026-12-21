"""Reject an existing localcode instance, then choose unused local ports."""
from __future__ import annotations

import errno
import json
import os
import socket
import tempfile
import urllib.request
from localcode.ui.http import local_urlopen

from localcode.ui import run_dir
from localcode.ui.auth import control_headers, read_auth_file


def preferred_port() -> int | None:
    try:
        value = json.loads((run_dir() / "server-port.json").read_text())["port"]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("Invalid server port preference; reset it with localcode api --port auto") from exc
    if value is not None and (type(value) is not int or not 1024 <= value <= 65535):
        raise RuntimeError("Saved server port must be between 1024 and 65535")
    return value


def save_port(value: int | None) -> None:
    """Save a preference for the next launch; never interrupt a live server."""
    if value is not None and (type(value) is not int or not 1024 <= value <= 65535):
        raise ValueError("Port must be an integer between 1024 and 65535, or null for automatic")
    directory = run_dir()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(prefix=".server-port-", dir=directory)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump({"port": value}, stream)
        os.replace(name, directory / "server-port.json")
    finally:
        if os.path.exists(name):
            os.unlink(name)


IDENTITY_FILE = "supervisor.json"


def write_identity(directory, port: int, nonce: str) -> None:
    """Record, owner-readable only, which control port this session's supervisor
    listens on and the nonce its token-less /whoami answers with."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = directory / (IDENTITY_FILE + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump({"control_port": port, "pid": os.getpid(), "nonce": nonce}, stream)
    os.replace(tmp, directory / IDENTITY_FILE)


def read_identity() -> dict | None:
    try:
        data = json.loads((run_dir() / IDENTITY_FILE).read_text())
        if type(data["control_port"]) is int and isinstance(data["nonce"], str) and data["nonce"]:
            return data
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _is_supervisor(port: int, identity: dict) -> bool:
    """Ask the port, without any secret, whether it is the supervisor the
    identity file describes. Nothing else knows the nonce."""
    try:
        with local_urlopen(f"http://127.0.0.1:{port}/whoami", timeout=1.5) as response:
            who = json.load(response)
        return (who.get("service") == "localcode-supervisor" and who.get("nonce") == identity["nonce"]
                and who.get("pid") == identity.get("pid"))
    except (OSError, ValueError, AttributeError):
        return False


def _status(port: int) -> dict:
    """/status of a supervisor on this port, authenticated with the session
    token the supervisor left in the run directory. Only called once the port
    has proved it is that supervisor: the token never goes to another service."""
    auth = read_auth_file(run_dir())
    req = urllib.request.Request(f"http://127.0.0.1:{port}/status",
                                 headers=control_headers(auth[0] if auth else ""))
    # It is LocalCode, so wait for it: a busy Mac answering late read as "not running" and a second one was started.
    with local_urlopen(req, timeout=15) as response:
        return json.load(response)


def loaded_model(status: dict) -> str | None:
    """The model that can answer now. /status keeps naming the last model after a failed switch, a crash
    or a stop (so it can be started again), and during a switch it still names the old one."""
    if not status.get("current") or not status.get("server_running", True):
        return None
    return None if status.get("state") in ("loading", "stopping") else status["current"]


_bind_errors: list[OSError] = []


def available(port: int) -> bool:
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                _bind_errors.append(error)   # denied or unsupported, not just "taken"
                return False
    return lingering(port)


def lingering(port: int) -> bool:
    """Nothing listens on the port; only connections closed in the last 30 s hold it (TIME_WAIT).
    SO_REUSEADDR binds then, but also beside a service on *:port, so ask for an answer first."""
    with socket.socket() as client:
        client.settimeout(0.5)
        if client.connect_ex(("127.0.0.1", port)) != errno.ECONNREFUSED:
            return False
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _listening_pids(ports) -> dict[int, int]:
    """Port -> pid of the process listening on it, for the given TCP ports.
    One read-only lsof call; empty when lsof is missing or fails."""
    import subprocess
    wanted = set(ports)
    try:
        out = subprocess.run(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN", "-Fpn"], capture_output=True,
                             text=True, timeout=5, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    found: dict[int, int] = {}
    pid = None
    for line in out.splitlines():
        if line.startswith("p"):
            try:
                pid = int(line[1:])
            except ValueError:
                pid = None
        elif line.startswith("n") and pid is not None:
            try:
                port = int(line.rsplit(":", 1)[1])
            except (IndexError, ValueError):
                continue
            if port in wanted:
                found.setdefault(port, pid)
    return found


def _process_owner_and_argv(pid: int) -> tuple[int, str] | None:
    """(uid, command line) of a process, read-only via ps."""
    import subprocess
    try:
        out = subprocess.run(["ps", "-o", "uid=,command=", "-p", str(pid)], capture_output=True,
                             text=True, timeout=5, check=False).stdout.strip()
        uid, command = out.split(None, 1)
        return int(uid), command
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _is_legacy_supervisor(port: int, pid: int | None) -> bool:
    """A supervisor from an earlier installation (no identity file): the process
    listening on the port is this user's and was started the way the launcher
    starts a supervisor, ``python -m localcode.ui.supervisor ... --control-port <port>``."""
    if pid is None:
        return False
    info = _process_owner_and_argv(pid)
    if info is None or info[0] != os.getuid():
        return False
    argv = info[1].split()
    if "localcode.ui.supervisor" not in argv:
        return False
    try:
        return argv[argv.index("--control-port") + 1] == str(port)
    except (ValueError, IndexError):
        return False


def _checked_status(port: int) -> tuple[int, dict] | None:
    try:
        status = _status(port)
        int(status["port"])
        return port, status
    except (OSError, ValueError, KeyError, TypeError):
        return None


def find_running(control_ports=range(8323, 8400)) -> tuple[int, dict] | None:
    """The control port and /status of a supervisor already running for this user, if any.

    The control token only goes to a port that proved it is that supervisor:
    the port the identity file records, after its token-less /whoami returns
    the recorded nonce. Without an identity file (a supervisor from an earlier
    installation), a port qualifies only when the process listening on it is
    this user's LocalCode supervisor for that port. Other services never see
    the token."""
    identity = read_identity()
    if identity is not None:
        port = identity["control_port"]
        if port in control_ports and not available(port) and _is_supervisor(port, identity):
            return _checked_status(port)
    busy = [port for port in control_ports if not available(port)]
    if not busy:
        return None
    pids = _listening_pids(busy)
    for port in busy:
        if _is_legacy_supervisor(port, pids.get(port)):
            found = _checked_status(port)
            if found is not None:
                return found
    return None


def choose_ports(model_ports=range(8123, 8200), control_ports=range(8323, 8400)) -> tuple[int, int]:
    _bind_errors.clear()
    preferred = preferred_port()
    if preferred is not None:
        if not available(preferred):
            raise RuntimeError(f"Configured model port {preferred} is in use; close that service or change server-port.json in {run_dir()}")
        model_ports = (preferred,)
    if find_running(control_ports) is not None:
        raise RuntimeError("localcode is already running in another terminal; a second window attaches to its model server.")
    control = next((port for port in control_ports if port != preferred and available(port)), None)
    model = next((port for port in model_ports if port != control and available(port)), None)
    if model is None or control is None:
        if _bind_errors:
            raise RuntimeError(f"Cannot bind a local port: {_bind_errors[0]}")
        raise RuntimeError("No free local model/control port pair")
    return model, control

if __name__ == "__main__":
    try:
        print(*choose_ports())
    except RuntimeError as error:
        print(str(error))
        raise SystemExit(1)
