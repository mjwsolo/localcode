"""`localcode serve`: this Mac serves LocalCode by itself, for a phone or another computer.

  the model supervisor (started here, or the one a LocalCode window already runs)
  →  `localcode-ui host`: the UI server plus the Tailscale-only phone proxy, with no
     terminal, and a control socket at <run dir>/host.sock (see remote.py)

serve holds a window lease on the supervisor for as long as it runs, exactly like
a terminal window: a window opened and closed on this Mac never stops the served
model, and a window started while serve runs joins the same model. The host child
is restarted when it exits unexpectedly. Nothing is ever downloaded here: with no
model on disk the host still starts, and the phone app picks and downloads one.

`localcode serve --install` keeps it running in the background through a
LaunchAgent (survives logout, reboot and crashes); --uninstall removes it,
--status shows what it is doing.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import plistlib
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from localcode.ui import run_dir, ui_binary_path

LABEL = "com.localcode.serve"
HOST_SOCKET = "host.sock"
BACKOFF_START_S = 1.0
BACKOFF_MAX_S = 30.0
STABLE_S = 60.0            # a host that ran this long restarts from the shortest backoff again
RETRY_SUPERVISOR_S = 30.0  # when no model service can be started or joined yet
POLL_S = 2.0               # how often the model service and host state are checked
# launchd starts agents with a bare PATH; the host looks for the Tailscale command
# line tool, which Homebrew and the Tailscale app install in these places.
AGENT_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


def log_path() -> Path:
    from localcode.paths import global_state_dir
    return global_state_dir() / "logs" / "serve.log"


class Log:
    """One timestamped line per state change, appended to serve.log. Echoed to the
    terminal when serve runs in one (under launchd stderr already is the log)."""

    def __init__(self, path: Path, *, echo: bool | None = None) -> None:
        self.path = path
        self.echo = sys.stderr.isatty() if echo is None else echo
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {message}"
        try:
            with self.path.open("a") as f:
                f.write(line + "\n")
        except OSError:
            pass
        if self.echo:
            print(f"localcode serve: {message}", file=sys.stderr, flush=True)


# ── which model to serve ─────────────────────────────────────────────


def last_used_alias() -> str | None:
    """The model the runtime last used (its own recent-models list), if any."""
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    try:
        data = json.loads((state / "localcode-agent" / "model.json").read_text())
    except (OSError, ValueError):
        return None
    for entry in (data.get("recent") or []) if isinstance(data, dict) else []:
        if isinstance(entry, dict) and entry.get("providerID") == "localcode":
            model = entry.get("modelID")
            return model if isinstance(model, str) and model and model != "__pending__" else None
    return None


def _on_disk(filename: str, models_dir: Path) -> bool:
    from localcode.model_files import find_model
    from localcode.split_gguf import resolve_model_path
    if find_model(filename, models_dir) is not None:
        return True
    return resolve_model_path(models_dir, filename.removesuffix(".gguf")).is_file()


def choose_model(models_dir: Path, log=lambda _m: None) -> str | None:
    """The last-used model when it is on disk, else the best model already on disk
    for this Mac, else None. Never downloads anything."""
    from localcode.ui.launch import _model_alias
    last = last_used_alias()
    if last:
        try:
            alias = _model_alias(last, models_dir)
        except OSError as error:
            log(f"could not use the last model {last}: {error}")
            alias = None
        if alias:
            return alias
    from localcode.models_catalog import CHOICES, best_fitting
    installed = [c for c in CHOICES if _on_disk(c.filename, models_dir)]
    best = best_fitting(installed) if installed else None
    if best is None:
        return None
    try:
        return _model_alias(best.key, models_dir)
    except OSError as error:
        log(f"could not use {best.key}: {error}")
        return None


# ── the serve loop ───────────────────────────────────────────────────


@dataclass
class Session:
    """The model service serve is using: one it started (owned) or joined."""
    ctrl: int
    config_path: Path
    owned: bool
    model: str | None = None
    process: subprocess.Popen | None = None
    log_file: object = None


class Server:
    """Keeps a model service and the headless host running until stop()."""

    def __init__(self, workspace: Path, log: Log, *, ui_bin: Path, llama_server: Path, models_dir: Path,
                 clock=time.monotonic) -> None:
        self.workspace = workspace
        self.log = log
        self.ui_bin = ui_bin
        self.llama_server = llama_server
        self.models_dir = models_dir
        self.clock = clock
        self.stopping = threading.Event()
        self.session: Session | None = None
        self.host: subprocess.Popen | None = None
        self.host_started = 0.0
        self.backoff = BACKOFF_START_S
        self.skip_model = False      # a model failed to load: serve without one so the phone can pick another
        self._said: str | None = None
        self._status_misses = 0
        self._host_state: tuple | None = None
        self.retry_s = RETRY_SUPERVISOR_S

    def say_once(self, message: str) -> None:
        if message != self._said:
            self._said = message
            self.log(message)

    # model service

    def connect(self) -> bool:
        """Join the running model service or start one. False to retry later."""
        from localcode import __version__
        from localcode.ui import launch
        from localcode.ui.ports import find_running
        rd = run_dir()
        rd.mkdir(parents=True, exist_ok=True)
        running = find_running()
        if running is not None:
            ctrl, status = running
            if status.get("version") != __version__:
                self.say_once("a LocalCode window from an earlier installation is running; "
                              f"serving starts when it closes (this is {__version__})")
                return False
            config_path = rd / f"serve-{os.getpid()}.json"
            try:
                current = launch.attached_config(ctrl, status, config_path)
            except (OSError, KeyError, TypeError, ValueError) as error:
                self.say_once(f"could not join the running model service: {error}")
                return False
            lease, body = launch._window_lease(ctrl, "attach")
            if lease != 200:
                config_path.unlink(missing_ok=True)
                self.say_once(f"the running model service did not accept serve: {body.get('error') or lease}")
                return False
            self.session = Session(ctrl, config_path, owned=False, model=current)
            self.log(f"joined the model service a LocalCode window started (model: {current or 'none'})")
            return True

        alias = None if self.skip_model else choose_model(self.models_dir, self.log)
        if alias:
            self.log(f"loading {alias}")
        else:
            self.log("starting with no model loaded; pick or download one from the phone app")
        try:
            process, port, ctrl, sup_log = launch.start_supervisor(self.llama_server, self.models_dir, alias)
        except RuntimeError as error:
            self.say_once(f"could not start the model service: {error}")
            return False
        config_path = rd / "serve.json"
        if not launch.owned_config(process, alias, port, ctrl, self.models_dir, config_path):
            launch._shutdown_supervisor(process)
            sup_log.close()
            if alias:
                self.log(f"{alias} did not load (see {rd / 'supervisor.log'}); serving without a model")
                self.skip_model = True
                self.retry_s = 1.0
            return False
        self.session = Session(ctrl, config_path, owned=True, model=alias, process=process, log_file=sup_log)
        self.log(f"model service ready (model: {alias or 'none'})")
        return True

    def session_alive(self) -> bool:
        s = self.session
        if s is None:
            return False
        if s.process is not None and s.process.poll() is not None:
            return False
        from localcode.ui.launch import _get_json
        status = _get_json(f"http://127.0.0.1:{s.ctrl}/status", timeout=2)
        if status is None:
            self._status_misses += 1
            # A joined service has no process to watch: three missed checks in a row means gone.
            return s.owned or self._status_misses < 3
        self._status_misses = 0
        current = status.get("current") or None
        if current != s.model:
            s.model = current
            self.log(f"model is now {current or 'none'}")
        return True

    def release_session(self) -> None:
        s, self.session = self.session, None
        if s is None:
            return
        from localcode.ui import launch
        if s.owned and s.process is not None:
            if launch._release_supervisor(s.process, s.ctrl):
                self.log("stopped the model service")
            else:
                self.log("left the model running for the LocalCode windows still using it")
        else:
            launch._other_windows(s.ctrl)
        if s.log_file is not None:
            s.log_file.close()
        s.config_path.unlink(missing_ok=True)

    # host

    def host_env(self) -> dict[str, str]:
        from localcode.ui.launch import runtime_env
        assert self.session is not None
        env = runtime_env(self.session.config_path, self.session.ctrl)
        env["PWD"] = str(self.workspace)
        # Where the host writes host.sock and keeps its remote-access state.
        env["LOCALCODE_AGENT_RUN_DIR"] = str(run_dir())
        return env

    def agent_env(self) -> dict[str, str] | None:
        """The host's environment, for the Telegram bridge's own agent server; None while no model service runs."""
        try:
            return self.host_env() if self.session is not None else None
        except (AssertionError, AttributeError):
            return None

    def control_port(self) -> int | None:
        session = self.session
        return session.ctrl if session is not None else None

    def start_host(self) -> None:
        argv = [str(self.ui_bin), "host", "--dir", str(self.workspace)]
        out = self.log.path.open("ab")
        try:
            self.host = subprocess.Popen(argv, cwd=str(self.workspace), env=self.host_env(),
                                         stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        finally:
            out.close()
        self.host_started = self.clock()
        self.log(f"phone access starting (host pid {self.host.pid}, workspace {self.workspace})")

    def stop_host(self) -> None:
        host, self.host = self.host, None
        if host is None or host.poll() is not None:
            return
        host.terminate()
        try:
            host.wait(timeout=10)
        except subprocess.TimeoutExpired:
            host.kill()
            host.wait(timeout=5)

    def watch_host_state(self) -> None:
        """Log when the phone addresses, signed-in devices or a Tailscale problem change."""
        from localcode.ui import remote
        try:
            state = remote.request({"op": "state"}, timeout=2)
        except remote.HostError:
            return
        why = remote.not_sharing(state)
        key = (why, tuple(remote.urls(state)), len(state.get("devices") or []))
        if key != self._host_state:
            self._host_state = key
            if why:
                self.log(f"phone access is not on: {why}")
            else:
                where = ", ".join(key[1]) or "no Tailscale address yet"
                self.log(f"phone access at {where}; {key[2]} signed-in device(s)")

    # main loop

    def run(self) -> int:
        last_state_check = 0.0
        while not self.stopping.is_set():
            if self.session is None:
                self.stop_host()
                self.retry_s = RETRY_SUPERVISOR_S
                if not self.connect():
                    self.stopping.wait(self.retry_s)
                    continue
                self._said = None
            if self.host is None:
                self.start_host()
            elif (code := self.host.poll()) is not None:
                if self.stopping.wait(0.2):
                    break
                ran = self.clock() - self.host_started
                if ran >= STABLE_S:
                    self.backoff = BACKOFF_START_S
                self.log(f"phone access stopped unexpectedly (exit {code}); restarting in {self.backoff:g} s")
                self.host = None
                delay, self.backoff = self.backoff, min(self.backoff * 2, BACKOFF_MAX_S)
                if self.stopping.wait(delay):
                    break
                continue
            if not self.session_alive():
                self.log("the model service stopped; starting it again")
                self.stop_host()
                self.release_session()
                continue
            now = self.clock()
            if now - last_state_check >= 10:
                last_state_check = now
                self.watch_host_state()
            self.stopping.wait(POLL_S)
        self.shutdown()
        return 0

    def shutdown(self) -> None:
        self.log("stopping")
        self.stop_host()
        self.release_session()
        self.log("stopped")


def _serve_lock(log: Log):
    """One `localcode serve` per user. In a terminal a second one exits; under
    launchd it waits for the first to stop."""
    rd = run_dir()
    rd.mkdir(parents=True, exist_ok=True)
    handle = (rd / "serve.lock").open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except BlockingIOError:
        if sys.stdin.isatty():
            handle.close()
            return None
        log("another `localcode serve` is running; waiting for it to stop")
        fcntl.flock(handle, fcntl.LOCK_EX)
        return handle


def default_workspace() -> Path:
    """Where a phone's chats work unless told otherwise: ~/LocalCode, never the whole home folder.

    The home folder holds Desktop, Documents and Downloads, which macOS guards: an agent listing or searching
    there makes the Mac show "python wants to access your Downloads folder" on a screen nobody is watching.
    The phone can still move a chat into any folder with /cd, deliberately."""
    folder = Path.home() / "LocalCode"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def serve(workspace: Path) -> int:
    from localcode.ui.launch import _llama_server, _models_dir
    log = Log(log_path())
    ui_bin = ui_binary_path()
    if ui_bin is None:
        log("the UI binary is missing from this install; reinstall with `pip install -U localcode`")
        return 1
    llama_server = _llama_server()
    if llama_server is None:
        log("the bundled llama-server is missing (broken install); reinstall with `pip install -U localcode`")
        return 1
    if not workspace.is_dir():
        log(f"workspace folder not found: {workspace}")
        return 1
    lock = _serve_lock(log)
    if lock is None:
        print("localcode: LocalCode is already serving on this Mac. See `localcode serve --status`.",
              file=sys.stderr)
        return 1
    server = Server(workspace, log, ui_bin=ui_bin, llama_server=llama_server, models_dir=_models_dir())

    def on_signal(signum, _frame):
        server.stopping.set()

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, on_signal)
    log(f"serving LocalCode (pid {os.getpid()}, log {log.path})")
    from localcode.ui import telegram_bridge
    # Answers in Telegram while Experimental features are on and a bot is set up (`localcode telegram setup`).
    telegram_bridge.start(ui_bin=ui_bin, workspace=workspace, env_provider=server.agent_env,
                          port_provider=server.control_port, log=log, stopping=server.stopping)
    try:
        return server.run()
    finally:
        lock.close()


# ── the LaunchAgent ──────────────────────────────────────────────────


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def program_arguments(workspace: Path | None = None) -> list[str]:
    """This install's own interpreter, so the agent runs the same LocalCode."""
    args = [sys.executable, "-m", "localcode", "serve"]
    if workspace is not None:
        args += ["--dir", str(workspace)]
    return args


def plist_dict(workspace: Path | None = None, *, log: Path | None = None) -> dict:
    log = log or log_path()
    return {
        "Label": LABEL,
        "ProgramArguments": program_arguments(workspace),
        "RunAtLoad": True,
        # Restarted after a crash; not after a clean stop (exit 0 on SIGTERM).
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 10,
        # The model does GPU work for a person waiting on a phone: not background priority.
        "ProcessType": "Interactive",
        "WorkingDirectory": str(Path.home()),
        "EnvironmentVariables": {"PATH": AGENT_PATH},
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
    }


def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, check=False)


def _domains() -> tuple[str, str]:
    # gui/<uid> exists only while someone is logged in at the screen. Over SSH to a Mac nobody
    # is logged in to, the service goes in user/<uid> instead, which needs no desktop session.
    return f"gui/{os.getuid()}", f"user/{os.getuid()}"


def _target(domain: str | None = None) -> str:
    return f"{domain or _domains()[0]}/{LABEL}"


def _loaded_targets() -> list[str]:
    return [_target(d) for d in _domains() if _launchctl("print", _target(d)).returncode == 0]


def agent_state() -> tuple[bool, int | None]:
    """(loaded in launchd, pid when running)."""
    targets = _loaded_targets()
    if not targets:
        return False, None
    result = _launchctl("print", targets[0])
    pid = None
    for line in result.stdout.splitlines():
        line = line.strip()
        if line.startswith("pid = "):
            try:
                pid = int(line.split("=", 1)[1])
            except ValueError:
                pid = None
            break
    return True, pid


def _importable_without_path() -> bool:
    """launchd starts the interpreter without this shell's PYTHONPATH."""
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    try:
        return subprocess.run([sys.executable, "-c", "import localcode.ui.serve"], env=env,
                              capture_output=True, timeout=60, check=False).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


# The serving process itself (`python -m localcode serve` or the `localcode serve` script), never a shell whose
# command line merely mentions it (cron's own `sh -c`, an SSH command).
SERVE_PATTERN = "^([^ ]*python[0-9.]* (-m localcode|[^ ]*/localcode)|[^ ]*/localcode) serve( |$)"
CRON_TAG = "# localcode serve (added by `localcode serve --install`)"


def _cron_lines(workspace: Path | None, log: Path) -> list[str]:
    import shlex
    cmd = " ".join(shlex.quote(a) for a in program_arguments(workspace))
    env = f"PATH={AGENT_PATH}"
    out = f">> {shlex.quote(str(log))} 2>&1"
    # At boot with nobody logged in, and every minute if it has stopped (crash, or a clean stop by someone else).
    return [f"@reboot {env} {cmd} {out} {CRON_TAG}",
            f"* * * * * /usr/bin/pgrep -qf '{SERVE_PATTERN}' || {env} {cmd} {out} {CRON_TAG}"]


def _crontab_read() -> list[str]:
    result = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=False)
    return result.stdout.splitlines() if result.returncode == 0 else []


def _crontab_write(lines: list[str]) -> bool:
    text = "\n".join(lines) + "\n" if lines else ""
    result = subprocess.run(["crontab", "-"] if lines else ["crontab", "-r"], input=text, capture_output=True,
                            text=True, check=False)
    return result.returncode == 0 or not lines


def cron_installed() -> bool:
    return any(CRON_TAG in line for line in _crontab_read())


def _serve_pids() -> list[int]:
    result = subprocess.run(["/usr/bin/pgrep", "-f", SERVE_PATTERN], capture_output=True, text=True,
                            check=False)
    return [int(p) for p in result.stdout.split() if p.isdigit() and int(p) != os.getpid()]


def _install_cron(workspace: Path | None, log: Path) -> bool:
    kept = [line for line in _crontab_read() if CRON_TAG not in line]
    if not _crontab_write(kept + _cron_lines(workspace, log)):
        return False
    if not _serve_pids():
        with open(log, "ab") as out:
            subprocess.Popen(program_arguments(workspace), stdout=out, stderr=out, stdin=subprocess.DEVNULL,
                             start_new_session=True, env={**os.environ, "PATH": AGENT_PATH})
    return True


def install(workspace: Path | None) -> int:
    if not _importable_without_path():
        print(f"localcode: {sys.executable} cannot import LocalCode on its own (a development checkout?). "
              "Install LocalCode with `pip install -U localcode` and run this again.", file=sys.stderr)
        return 1
    path = plist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path()
    log.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".plist.tmp")
    tmp.write_bytes(plistlib.dumps(plist_dict(workspace, log=log)))
    os.replace(tmp, path)
    loaded, _pid = agent_state()
    for target in _loaded_targets():
        _launchctl("bootout", target)
    gui, _user = _domains()
    result = None
    headless = False
    for _ in range(10):   # bootout finishes asynchronously; bootstrap fails until it has
        result = _launchctl("bootstrap", gui, str(path))
        if result.returncode == 0:
            break
        if "125" in (result.stderr + result.stdout) or "Domain does not support" in (result.stderr + result.stdout):
            break
        time.sleep(0.5)
    if result is None or result.returncode != 0:
        # Nobody is logged in at this Mac's screen (a server reached over SSH): macOS keeps login services for
        # desktop sessions, so the user's own cron starts LocalCode at boot and every minute it is not running.
        # No administrator password, no automatic login.
        if not _install_cron(workspace, log):
            detail = (result.stderr or result.stdout).strip() if result else ""
            print(f"localcode: could not start the background service: {detail}", file=sys.stderr)
            return 1
        headless = True
    else:
        # A desktop session runs it through launchd; drop any boot entries from an earlier headless install.
        kept = [line for line in _crontab_read() if CRON_TAG not in line]
        if cron_installed():
            _crontab_write(kept)
    print(f"{'Updated' if loaded else 'Installed'} the LocalCode background service.")
    print("It starts now, after every login and after a crash, and keeps the model ready for your phone.")
    print("While it shares, this Mac does not go to sleep on its own, also on battery. "
          "Stop it with `localcode serve --uninstall`.")
    if headless:
        print("Nobody is logged in at this Mac's screen, so it runs without a desktop session: it starts at boot "
              "and comes back within a minute if it stops. No password or automatic login needed.")
    print(f"Workspace: {_home_relative(workspace or Path.home())}")
    print(f"Service file: {_home_relative(path)}")
    print(f"Log: {_home_relative(log)}")
    print("Next: open the address `localcode remote` shows on your phone. Check on it with `localcode serve --status`.")
    return 0


def uninstall() -> int:
    path = plist_path()
    loaded, _pid = agent_state()
    for target in _loaded_targets():
        _launchctl("bootout", target)
    existed = path.exists()
    path.unlink(missing_ok=True)
    if cron_installed():
        _crontab_write([line for line in _crontab_read() if CRON_TAG not in line])
        existed = True
        for pid in _serve_pids():
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    if not loaded and not existed:
        print("The LocalCode background service is not installed; nothing to remove.")
        return 0
    print("Stopped and removed the LocalCode background service. Signed-in devices are kept; "
          "sign them out with `localcode remote signout`.")
    return 0


def _home_relative(path: Path) -> str:
    try:
        return "~/" + str(path.relative_to(Path.home()))
    except ValueError:
        return str(path)


def status() -> int:
    from localcode.ui import remote
    from localcode.ui.ports import find_running
    installed = plist_path().exists() or cron_installed()
    loaded, pid = agent_state()
    if pid is None and cron_installed():
        pid = next(iter(_serve_pids()), None)
    if installed and pid:
        print(f"Background service: installed, running (pid {pid})")
    elif installed:
        print("Background service: installed, not running" + ("" if loaded else " (not loaded; run `localcode serve --install`)"))
    else:
        print("Background service: not installed (run `localcode serve --install`)")
    running = find_running()
    if running is None:
        print("Model: the model service is not running")
    else:
        print(f"Model: {running[1].get('current') or 'none loaded'}")
    try:
        state = remote.request({"op": "state"}, timeout=3)
    except remote.HostUnavailable:
        print("Phone access: not running")
        print(f"Log: {_home_relative(log_path())}")
        return 0
    except remote.HostError as error:
        print(f"Phone access: {error}")
        return 1
    why = remote.not_sharing(state)
    if why:
        print(f"Phone access: off. {why}")
    else:
        addresses = remote.urls(state)
        print("Phone address: " + (", ".join(addresses) if addresses else "waiting for a Tailscale address"))
        print(f"Port: {state.get('port')}")
    devices = state.get("devices") or []
    if devices:
        print("Devices:")
        for device in devices:
            print(f"  {device.get('name') or 'unnamed'}, last used {remote.when(device.get('lastSeen'))}")
    else:
        print("Devices: none yet (`localcode remote` shows the address to open)")
    print(f"Log: {_home_relative(log_path())}")
    return 0


HELP = """usage: localcode serve [--dir FOLDER] [--install | --uninstall | --status]

Serve LocalCode from this Mac so you can use it from your phone or another
computer, through Tailscale. Without options it runs in this terminal until
Ctrl-C. `localcode remote` shows the address to open.

  --dir FOLDER   the folder the agent works in (default: your home folder)
  --install      keep serving in the background: starts now, at every login and
                 after a crash (a LaunchAgent)
  --uninstall    stop the background service and remove it
  --status       whether it is installed and running, the model, the phone
                 address and the devices
"""


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="localcode serve", add_help=False)
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("--dir", dest="directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--install", action="store_true")
    group.add_argument("--uninstall", action="store_true")
    group.add_argument("--status", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        print(HELP, end="", file=sys.stderr)
        return 2
    if args.help:
        print(HELP, end="")
        return 0
    workspace = Path(args.directory).expanduser().resolve() if args.directory else None
    if workspace is not None and not workspace.is_dir():
        print(f"localcode: folder not found: {args.directory}", file=sys.stderr)
        return 1
    if args.uninstall:
        return uninstall()
    if args.status:
        return status()
    if args.install:
        return install(workspace)
    return serve(workspace or default_workspace())
