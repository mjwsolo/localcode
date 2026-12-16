"""Optional plugins LocalCode installs only when the user asks (Settings > Plugins).

Each one is pinned: a fixed URL, size and sha256, so what installs is exactly what
was reviewed. Nothing here downloads on its own; `install` needs `confirmed=True`,
which the UI sends only after showing the download size.

Computer use is Cua Driver (trycua/cua, MIT): a signed, notarized macOS app that
reads apps' accessibility trees, takes screenshots and clicks and types. It lives in
/Applications/CuaDriver.app because macOS ties the Accessibility and Screen Recording
permissions to that app, not to LocalCode or the terminal. Its telemetry and update
check are on by default upstream; LocalCode turns both off at install and in the
environment of every launch.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
from dataclasses import dataclass
from pathlib import Path

CUA_VERSION = "0.73.7"
CUA_TEAM_ID = "YCK386LBJ7"
CUA_BUNDLE_ID = "com.trycua.driver"

# Every launch of the driver gets these. DO_NOT_TRACK alone already turns telemetry off
# (cua-driver telemetry status: "disabled (source: do_not_track)").
CUA_ENV = {
    "CUA_DRIVER_RS_TELEMETRY_ENABLED": "false",
    "DO_NOT_TRACK": "1",
    "CUA_DRIVER_RS_UPDATE_CHECK": "false",
}


@dataclass(frozen=True)
class Addon:
    key: str
    name: str
    summary: str
    url: str
    size_bytes: int
    sha256: str
    version: str


COMPUTER_USE = Addon(
    key="computer-use",
    name="Computer use",
    summary="Experimental. Uses your Mac's apps, asking first.",
    url=(f"https://github.com/trycua/cua/releases/download/cua-driver-rs-v{CUA_VERSION}/"
         f"cua-driver-rs-{CUA_VERSION}-darwin-arm64.tar.gz"),
    size_bytes=72058283,
    sha256="6606a4c3fc9915f704f72d930ec4282851ebf0478a9ae786371d180e96e3f417",
    version=CUA_VERSION,
)

ADDONS = {a.key: a for a in (COMPUTER_USE,)}

APP_DIR = Path("/Applications/CuaDriver.app")


def addons_dir() -> Path:
    return Path.home() / ".local" / "share" / "localcode" / "plugins"


def _marker(addon: Addon) -> Path:
    return addons_dir() / addon.key / "installed.json"


def _read_marker(addon: Addon) -> dict:
    try:
        data = json.loads(_marker(addon).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def driver_binary(app: Path | None = None) -> Path:
    return (app or APP_DIR) / "Contents" / "MacOS" / "cua-driver"


def app_version(app: Path) -> str:
    try:
        out = subprocess.run(["/usr/libexec/PlistBuddy", "-c", "Print CFBundleShortVersionString",
                              str(app / "Contents" / "Info.plist")], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def signed_by_cua(app: Path) -> bool:
    """The app's signature is intact and it is Cua's Developer ID (team YCK386LBJ7)."""
    try:
        ok = subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)],
                            capture_output=True, timeout=120).returncode == 0
        info = subprocess.run(["codesign", "-dv", str(app)], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    text = info.stderr + info.stdout
    return ok and f"TeamIdentifier={CUA_TEAM_ID}" in text and f"Identifier={CUA_BUNDLE_ID}" in text


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# LocalCode's own secrets in its environment: the session's control token and model server key
# (ui/launch TOKEN_ENV and KEY_ENV), the remote-control secrets and anything else LocalCode
# names that way. A third-party driver has no use for them.
_SECRET_ENV_WORDS = ("TOKEN", "KEY", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH")


def _localcode_secret(name: str) -> bool:
    upper = name.upper()
    return (upper.startswith(("LOCALCODE_", "OPENCODE_"))
            and any(word in upper for word in _SECRET_ENV_WORDS))


def driver_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not _localcode_secret(k)}
    return {**env, **CUA_ENV}


def _driver(args: list[str], timeout: float = 30) -> subprocess.CompletedProcess | None:
    binary = driver_binary()
    if not binary.is_file():
        return None
    try:
        return subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=timeout, env=driver_env())
    except (OSError, subprocess.SubprocessError):
        return None


def permissions() -> dict:
    """{"accessibility": bool|None, "screen_recording": bool|None}; None = could not tell."""
    out = _driver(["permissions", "status", "--json"], timeout=30)
    try:
        data = json.loads(out.stdout) if out and out.stdout.strip() else {}
    except ValueError:
        data = {}
    perms = data.get("permissions") if isinstance(data.get("permissions"), dict) else data

    def flag(*names):
        for n in names:
            v = perms.get(n)
            if isinstance(v, bool):
                return v
            if isinstance(v, str):
                return v.lower() in ("granted", "true", "yes", "ok")
        return None
    return {"accessibility": flag("accessibility", "accessibility_granted"),
            "screen_recording": flag("screen_recording", "screenRecording", "screen_recording_granted")}


def screen_session() -> str:
    """Who is signed in at this Mac's screen: "self", "other" (another account), "none" (the login window, as on a
    Mac serving with nobody logged in) or "unknown". Computer use drives the apps of the signed-in session, so it
    can only work in "self"."""
    try:
        owner = os.stat("/dev/console").st_uid
    except OSError:
        return "unknown"
    return session_kind(owner, os.getuid())


def session_kind(console_uid: int, uid: int) -> str:
    if console_uid == 0:
        return "none"
    return "self" if console_uid == uid else "other"


SESSION_DETAIL = {
    "none": "Nobody is signed in at this Mac's screen. Computer use needs a signed-in session: sign in at the Mac, then try again.",
    "other": "Another account is signed in at this Mac's screen. Computer use works only in your own signed-in session: switch to your account at the Mac.",
}


def installed(addon: Addon = COMPUTER_USE) -> bool:
    # Opted in through LocalCode (the marker), not merely present: a Cua Driver someone
    # installed for another agent is not LocalCode's to use until they turn it on here.
    return APP_DIR.is_dir() and driver_binary().is_file() and bool(_read_marker(addon))


def enabled(addon: Addon = COMPUTER_USE) -> bool:
    """Installed and switched on. Off by default: an install from before the switch existed stays off."""
    return installed(addon) and _read_marker(addon).get("enabled") is True


def set_enabled(addon: Addon, on: bool) -> dict:
    if not installed(addon):
        raise ValueError(f"Install {addon.name} first.")
    m = _marker(addon)
    m.write_text(json.dumps({**_read_marker(addon), "enabled": bool(on)}))
    return status(addon, check_permissions=False)


def status(addon: Addon = COMPUTER_USE, *, check_permissions: bool = True) -> dict:
    row = {"key": addon.key, "name": addon.name, "summary": addon.summary,
           "download_mb": (addon.size_bytes + 999_999) // 1_000_000, "installed": False,
           "version": "", "ours": False, "enabled": False, "experimental": True, "permissions": None, "detail": ""}
    if not installed(addon):
        row["detail"] = "Runs only on this Mac. Sends nothing anywhere."
        return row
    row.update(installed=True, version=app_version(APP_DIR), ours=_read_marker(addon).get("ours") is True,
               enabled=enabled(addon))
    if not row["enabled"]:
        row["detail"] = "Off."
        return row
    session = screen_session()
    row["session"] = session
    if session in SESSION_DETAIL:
        # The permission check runs in a session nobody can see; its answer would mislead.
        row["detail"] = SESSION_DETAIL[session]
        return row
    if check_permissions:
        perms = permissions()
        row["permissions"] = perms
        missing = [label for key, label in (("accessibility", "Accessibility"), ("screen_recording", "Screen Recording"))
                   if perms.get(key) is not True]
        row["detail"] = ("Ready." if not missing else f"Needs {' and '.join(missing)} permission")
    return row


def _disable_phone_home() -> None:
    """Persist telemetry and update checks off too, for runs that miss CUA_ENV."""
    _driver(["telemetry", "disable"])
    _driver(["config", "set", "update_check_enabled", "false"])


def install(addon: Addon, *, confirmed: bool, progress=None, cancel: threading.Event | None = None) -> dict:
    """Download, verify (sha256 + Cua's signature), place in /Applications, turn phone-home off."""
    if addon.key != COMPUTER_USE.key:
        raise ValueError("Unknown plugin.")
    if installed(addon) and app_version(APP_DIR) == addon.version:
        _disable_phone_home()
        return status(addon)
    if not confirmed:
        raise ValueError(f"{addon.name} downloads {(addon.size_bytes + 999_999) // 1_000_000} MB. Confirm to install.")
    if APP_DIR.exists() and _read_marker(addon).get("ours") is not True:
        # Someone installed Cua Driver themselves (no marker, or one saying it is theirs): use
        # theirs at whatever version it is, never replace or remove it.
        if not signed_by_cua(APP_DIR):
            raise ValueError("/Applications/CuaDriver.app is not Cua's signed app. Remove it and try again.")
        _disable_phone_home()
        _write_marker(addon, ours=False)
        return status(addon)
    if not os.access("/Applications", os.W_OK):
        raise ValueError("LocalCode cannot add apps to /Applications on this Mac account.")
    from localcode import transfer
    from localcode.bootstrap import DownloadCancelled
    work = addons_dir() / addon.key
    work.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(work).free < addon.size_bytes * 3:
        raise ValueError("Free some disk space and try again.")
    archive = work / Path(addon.url).name
    transfer.download(addon.url, archive, progress=progress, cancel=cancel)
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled()
    if archive.stat().st_size != addon.size_bytes or _sha256(archive) != addon.sha256:
        archive.unlink(missing_ok=True)
        raise ValueError("The download did not match its checksum. Try again.")
    staging = work / "staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    _safe_extract(archive, staging)
    found = [p for p in staging.rglob("CuaDriver.app") if p.is_dir()]
    if len(found) != 1 or not signed_by_cua(found[0]) or app_version(found[0]) != addon.version:
        shutil.rmtree(staging, ignore_errors=True)
        raise ValueError("The downloaded app is not Cua's signed release. Nothing was installed.")
    if APP_DIR.exists():
        if _read_marker(addon).get("ours") is not True:   # appeared during the download
            shutil.rmtree(staging, ignore_errors=True)
            raise ValueError("/Applications/CuaDriver.app was not installed by LocalCode, so it was left as it is.")
        shutil.rmtree(APP_DIR)   # our own older copy
    subprocess.run(["ditto", str(found[0]), str(APP_DIR)], check=True, capture_output=True, timeout=300)
    shutil.rmtree(staging, ignore_errors=True)
    archive.unlink(missing_ok=True)
    _disable_phone_home()
    _write_marker(addon, ours=True)
    return status(addon)


def _safe_extract(archive: Path, dest: Path) -> None:
    """Extract only inside `dest`. Python's "data" filter where it exists (3.10.12+); before that
    the same rules by hand: no absolute paths, no "..", no devices, links must stay inside."""
    root = dest.resolve()

    def inside(path: Path) -> bool:
        return path == root or root in path.parents

    with tarfile.open(archive) as tar:
        try:
            tar.extractall(dest, filter="data")
            return
        except TypeError:
            pass
        for m in tar.getmembers():
            target = (dest / m.name).resolve()
            if Path(m.name).is_absolute() or ".." in Path(m.name).parts or not inside(target):
                raise ValueError("The download contains a file outside its folder. Nothing was installed.")
            if not (m.isfile() or m.isdir() or m.issym() or m.islnk()):
                raise ValueError("The download contains a special file. Nothing was installed.")
            if m.issym() and not inside((target.parent / m.linkname).resolve()):
                raise ValueError("The download links outside its folder. Nothing was installed.")
            if m.islnk() and not inside((dest / m.linkname).resolve()):
                raise ValueError("The download links outside its folder. Nothing was installed.")
        tar.extractall(dest)  # noqa: S202 - every member checked above


def _write_marker(addon: Addon, *, ours: bool) -> None:
    # Installing is the person asking to use it, so a fresh install starts on.
    m = _marker(addon)
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps({"version": addon.version, "sha256": addon.sha256, "ours": ours, "enabled": True}))


def remove(addon: Addon) -> dict:
    """Stop the driver and remove what LocalCode installed. A Cua Driver the user installed stays."""
    marker = _read_marker(addon)
    _driver(["stop"], timeout=15)
    if marker.get("ours") and APP_DIR.exists():
        shutil.rmtree(APP_DIR)
    shutil.rmtree(addons_dir() / addon.key, ignore_errors=True)
    return status(addon, check_permissions=False)


# ---- wiring into the agent's config (ui/launch.write_config) ----------------------------

SERVER = "computer"
# Read-only tools run without asking; every action asks. Every other driver tool
# (scripts, clipboard, kill_app, config, recording) stays hidden:
# ~60 tool schemas would crowd a local model's context.
READ_TOOLS = ("list_apps", "list_windows", "get_window_state", "get_desktop_state", "get_screen_size", "zoom", "check_permissions", "get_browser_state", "verify_state")
ACTION_TOOLS = ("launch_app", "click", "double_click", "right_click", "type_text", "set_value",
                "press_key", "hotkey", "scroll", "drag", "invoke_menu",
                "browser_prepare", "browser_navigate", "browser_click", "browser_type", "browser_select")


def computer_active() -> bool:
    from localcode.hf_community import enabled as experimental_enabled
    return experimental_enabled() and enabled()


def mcp_server(*, register: bool = False) -> dict | None:
    """The MCP entry for the agent config, or None unless the plugin is installed and on."""
    if not register and not enabled():
        return None
    # Register a dormant endpoint so the runtime can connect without a restart.
    # Through computer_mcp, which passes calls to `cua-driver mcp` but sends the model a short tool list.
    # PYTHONPATH: the folder holding this package, so the proxy runs from the same LocalCode as the app.
    return {"type": "local", "command": [sys.executable, "-m", "localcode.computer_mcp"],
            "environment": {**CUA_ENV, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)}, "disabled": not computer_active()}


def permission_rules() -> list[dict]:
    rules = [{"action": f"{SERVER}_*", "resource": "*", "effect": "deny"}]
    rules += [{"action": f"{SERVER}_{t}", "resource": "*", "effect": "allow"} for t in ("inspect", "get_browser_state")]
    rules += [{"action": f"{SERVER}_{t}", "resource": "*", "effect": "ask"} for t in ("act", "launch_app", "browser")]
    return rules


def open_permission_guide() -> bool:
    """Cua Driver's own guide: a small window that walks through both System Settings switches.
    It never grants anything itself; the person flips the switches."""
    binary = driver_binary()
    if not binary.is_file():
        return False
    subprocess.Popen([str(binary), "permissions", "grant"], env=driver_env(), stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    return True


class Manager:
    """One install or removal at a time, on a background thread; the UI polls `listing`."""

    def __init__(self):
        self.lock = threading.Lock()
        self.operation: dict = {}          # {"key", "phase": "download"|"install"|"remove", "detail"}
        self.error: dict[str, str] = {}
        self.cancel = threading.Event()

    def listing(self) -> dict:
        rows = []
        for a in ADDONS.values():
            try:
                row = status(a)
            except Exception as exc:  # noqa: BLE001 - one broken plugin must not hide the list
                row = {"key": a.key, "name": a.name, "summary": a.summary, "installed": False,
                       "detail": f"Could not read its state ({type(exc).__name__})."}
            op = self.operation if self.operation.get("key") == a.key else {}
            row.update(busy=bool(op), phase=op.get("phase", ""), progress=op.get("detail", ""),
                       error=self.error.get(a.key, ""))
            rows.append(row)
        return {"plugins": rows}

    def start(self, body: object, action: str) -> dict:
        if not isinstance(body, dict) or body.get("key") not in ADDONS:
            return {"error": "Unknown plugin."}
        addon = ADDONS[body["key"]]
        if action == "install" and body.get("confirm") is not True:
            return {"error": f"{addon.name} downloads {(addon.size_bytes + 999_999) // 1_000_000} MB. Confirm to install."}
        if not self.lock.acquire(blocking=False):
            return {"error": "Another plugin change is in progress. Try again shortly."}
        self.cancel.clear()
        self.error.pop(addon.key, None)
        self.operation = {"key": addon.key, "phase": "download" if action == "install" else "remove",
                          "detail": "Starting…"}
        threading.Thread(target=self._run, args=(addon, action), daemon=True).start()
        return {"ok": True}

    def _run(self, addon: Addon, action: str) -> None:
        def progress(message):
            self.operation = {**self.operation, "detail": str(message)}
        try:
            if action == "install":
                install(addon, confirmed=True, progress=progress, cancel=self.cancel)
            else:
                remove(addon)
        except Exception as exc:  # noqa: BLE001 - shown in the plugin row
            from localcode.bootstrap import DownloadCancelled
            self.error[addon.key] = "Cancelled." if isinstance(exc, DownloadCancelled) else str(exc) or type(exc).__name__
        finally:
            self.operation = {}
            self.lock.release()
