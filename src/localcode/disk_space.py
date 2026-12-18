"""Free disk space as macOS counts it for a download.

``shutil.disk_usage().free`` leaves out space macOS frees on demand (purgeable
caches, local Time Machine snapshots, iCloud files it can evict), so a Mac with
plenty of room could be told a model does not fit. Finder and the App Store use
NSURLVolumeAvailableCapacityForImportantUsageKey, which counts that space; this
reads the same value through the Objective-C runtime (ctypes, no extra
dependency) and falls back to ``disk_usage`` on any failure.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import shutil
import sys
from functools import lru_cache
from pathlib import Path


def _existing(path: Path) -> Path:
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


@lru_cache(maxsize=1)
def _runtime():
    if sys.platform != "darwin":
        return None
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc") or "/usr/lib/libobjc.A.dylib")
    foundation = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
    objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
    key = ctypes.c_void_p.in_dll(foundation, "NSURLVolumeAvailableCapacityForImportantUsageKey").value
    if not key:
        return None
    send = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    vp = ctypes.c_void_p
    return {
        "objc": objc, "key": key,
        # objc_msgSend must be called through a prototype matching each method (arm64 ABI).
        "obj_str": ctypes.CFUNCTYPE(vp, vp, vp, ctypes.c_char_p)(send),
        "obj_obj": ctypes.CFUNCTYPE(vp, vp, vp, vp)(send),
        "get_value": ctypes.CFUNCTYPE(ctypes.c_bool, vp, vp, ctypes.POINTER(vp), vp, vp)(send),
        "longlong": ctypes.CFUNCTYPE(ctypes.c_longlong, vp, vp)(send),
    }


def _important_usage(path: Path) -> int | None:
    rt = _runtime()
    if rt is None:
        return None
    objc = rt["objc"]
    sel = objc.sel_registerName
    pool = objc.objc_autoreleasePoolPush()
    try:
        string = rt["obj_str"](objc.objc_getClass(b"NSString"), sel(b"stringWithUTF8String:"),
                               str(path).encode())
        url = rt["obj_obj"](objc.objc_getClass(b"NSURL"), sel(b"fileURLWithPath:"), string) if string else None
        if not url:
            return None
        value = ctypes.c_void_p()
        if not rt["get_value"](url, sel(b"getResourceValue:forKey:error:"), ctypes.byref(value), rt["key"], None):
            return None
        if not value.value:
            return None
        n = int(rt["longlong"](value.value, sel(b"longLongValue")))
        return n if n > 0 else None
    finally:
        objc.objc_autoreleasePoolPop(pool)


def free_bytes(path) -> int:
    """Bytes a download into ``path`` can use: macOS's figure for important data
    (it includes space the system frees on demand), else plain free space."""
    where = _existing(Path(path))
    plain = shutil.disk_usage(where).free
    try:
        important = _important_usage(where)
    except Exception:  # noqa: BLE001 - any runtime failure: the plain figure
        important = None
    return max(plain, important or 0)


def usage(path) -> tuple[int, int]:
    """(free as in free_bytes, capacity) of the volume holding ``path``."""
    where = _existing(Path(path))
    return free_bytes(where), shutil.disk_usage(where).total
