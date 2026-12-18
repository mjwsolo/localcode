"""Optional per-app restrictions for the local Computer Use bridge."""

from __future__ import annotations

import ctypes as ct
import json
import re
import subprocess


def window_owner(window):
    cg = ct.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    cf = ct.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    ptr, num = ct.c_void_p, ct.c_long

    def bind(library, name, result, *args):
        fn = getattr(library, name)
        fn.restype, fn.argtypes = result, args
        return fn

    info = bind(cg, "CGWindowListCopyWindowInfo", ptr, ct.c_uint32, ct.c_uint32)
    count = bind(cf, "CFArrayGetCount", num, ptr)
    at = bind(cf, "CFArrayGetValueAtIndex", ptr, ptr, num)
    value = bind(cf, "CFDictionaryGetValue", ptr, ptr, ptr)
    get = bind(cf, "CFNumberGetValue", ct.c_bool, ptr, num, ptr)
    release = bind(cf, "CFRelease", None, ptr)
    items = info(8, window)
    if items:
        try:
            if count(items) == 1:
                key = ptr.in_dll(cg, "kCGWindowOwnerPID")
                raw = value(at(items, 0), key)
                pid = ct.c_int()
                if raw and get(raw, 9, ct.byref(pid)):
                    return pid.value
        finally:
            release(items)
    return None


def bundle_for_pid(pid: int) -> str | None:
    result = subprocess.run(
        ["/usr/bin/lsappinfo", "info", "-only", "bundleid", str(pid)],
        capture_output=True,
        text=True,
        timeout=2,
        env={"PATH": "/usr/bin:/bin"},
    )
    match = re.fullmatch(r'"CFBundleIdentifier"="([a-zA-Z0-9.-]+)"', result.stdout.strip())
    return match[1] if match and result.returncode == 0 else None


def refusal(message: dict, snapshots: dict) -> str | None:
    """Recheck on every call, including automatic stale-token retries."""
    from localcode.hf_community import config_dir

    if message.get("method") != "tools/call":
        return None
    path = config_dir() / "computer-apps.json"
    try:
        raw = path.read_text()
    except FileNotFoundError:
        return "Missing app policy target." if path.is_symlink() else None
    except (OSError, UnicodeError):
        return "Cannot read computer-apps.json."
    try:
        policy = json.loads(raw)
        if not isinstance(policy, dict) or not policy or set(policy) - {"allow", "deny"}:
            raise ValueError
        for ids in policy.values():
            if not isinstance(ids, list) or any(
                not isinstance(v, str) or not re.fullmatch(r"[a-zA-Z0-9.-]+", v) for v in ids
            ):
                raise ValueError
    except (ValueError, RecursionError):
        return "Invalid computer-apps.json. Check the allow and deny lists."

    params = message.get("params") or {}
    name = params.get("name")
    args = params.get("arguments", {})
    if not isinstance(args, dict):
        return "Invalid app target."
    if name == "get_desktop_state":
        return "Whole-screen capture is unavailable with app restrictions. Read an allowed window instead."
    if name in {"get_screen_size", "check_permissions"} and not args:
        return None
    if name == "launch_app":
        if set(args) != {"bundle_id"}:
            return "Launch by bundle_id only when app restrictions are active."
        bundle = args["bundle_id"]
    else:
        pid = args.get("pid")
        if (
            type(pid) is not int
            or not 0 < pid <= 2147483647
            or "app" in args
            or "bundle_id" in args
        ):
            return "App restrictions require a specific pid. Launch by bundle_id to get one."
        try:
            if name != "list_windows":
                window = args.get("window_id")
                if type(window) is not int or not 0 < window < 2**32 or window_owner(window) != pid:
                    return "Cannot verify this window belongs to the specified app."
                if "element_token" in args:
                    token = str(args["element_token"]).partition(":")[0]
                    if snapshots.get(token) != str(window):
                        return "Read this window again before using its element token."
            bundle = bundle_for_pid(pid)
        except (OSError, subprocess.SubprocessError, AttributeError, ValueError):
            return "Cannot verify the target app."
    if not isinstance(bundle, str) or not re.fullmatch(r"[a-zA-Z0-9.-]+", bundle):
        return "Cannot identify the target app."
    key = bundle.lower()
    if key in {v.lower() for v in policy.get("deny", [])} or (
        "allow" in policy and key not in {v.lower() for v in policy["allow"]}
    ):
        return f"Computer Use is blocked for {bundle}."
    return None
