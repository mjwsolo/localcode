"""Where llama-server keeps chat states between requests, and how much room it gets.

llama-server parks a slot's state (its KV cache, context checkpoints and draft
state) in a prompt cache when another chat takes the slot, and loads it back
when that chat returns, so the chat is not re-read. A 20K-token chat on a
16 GB Mac is about 1.4 GB of state and 6 minutes of re-reading at 57 t/s.

Two tiers, both sized at every launch from this Mac, never from literals:

- RAM (--cache-ram): half of the memory still spare once this launch's own
  footprint (weights, KV at the launched context, checkpoints) and the macOS
  reserve are taken from what is free now. When that cannot hold even a short
  prompt's state it is 0: a RAM cache that makes the Mac swap costs more than
  it saves. On a 16 GB Mac running a 27B model it is 0.
- Disk (upstream --cache-disk plus patch 0025): states that do not fit in RAM,
  are evicted from it, or are in a slot when the server stops are written to
  files and restored when a request shares their prefix, also after a restart,
  a model switch or a crash-free stop. It may hold a share of the free space
  above a floor that is always left free (--cache-disk-max-size); the server
  checks the floor again before every write (--cache-disk-keep-free-mib, patch
  0025) and deletes the least recently used states to stay under both. With
  --cache-ram 0 the disk tier holds every state (patch 0025).

The files hold processed chat content. They live only in LocalCode's data dir
(XDG_DATA_HOME aware), in an owner-only folder keyed by the exact model file and
launch command, with owner-only files; they are never in a project folder and
never leave the Mac. A different model or launch uses a different folder; the
folders of older launches are deleted.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path

MIB = 1024 * 1024

# The RAM tier gets this share of the memory left spare after the launch and the macOS reserve; the
# rest stays free for the apps the user opens later.
RAM_SPARE_SHARE = 0.5
# The disk tier may hold this share of the free space above the floor (it grows back as states are
# deleted and shrinks as the disk fills; the server re-checks before every write). One long chat is
# several GB, so on a nearly full disk a smaller share could not hold even the chat in use.
DISK_FREE_SHARE = 0.5
# On a roomy disk it stops growing at this share of the volume ...
DISK_MAX_SHARE = 0.05
# ... unless this share of what is free above a tenth of the volume is more.
DISK_ROOMY_SHARE = 0.25
# Free space always left on the volume (macOS updates and swap need room): a share of its size, but
# no more than the fixed amount. That need does not grow with the disk: a tenth of a 2 TB disk is
# 186 GiB, which turned the tier off on Macs with plenty of room for it.
DISK_KEEP_FREE_SHARE = 0.10
DISK_KEEP_FREE_MAX = 20 * 1024 * MIB
# Below this the tier is off: it could not hold one ordinary chat.
DISK_MIN_MIB = 512
# Cache folders kept: the current launch and the one before it (switching between two models).
KEEP_LAUNCHES = 2

# --cache-disk-mib is the flag of the pre-upstream disk tier; still stripped from old commands.
FLAGS = ("--cache-ram", "--cache-disk", "--cache-disk-max-size", "--cache-disk-mib", "--cache-disk-keep-free-mib")


def cache_root() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    # XDG requires an absolute path. Never write chat states into the working tree.
    data = Path(base) if Path(base).is_absolute() else Path.home() / ".local" / "share"
    return data / "localcode-agent" / "prompt-cache"


def ram_tier_mib(free_bytes: int, footprint_bytes: int, reserve_bytes: int, min_state_bytes: int) -> int:
    """--cache-ram: a share of the memory spare after this launch. 0 when that would not hold one
    short prompt's state, so a small Mac never swaps for the cache (the disk tier holds the states)."""
    spare = free_bytes - footprint_bytes - reserve_bytes
    share = int(spare * RAM_SPARE_SHARE)
    if share <= 0 or share < min_state_bytes:
        return 0
    return share // MIB


def disk_tier_mib(free_bytes: int, capacity_bytes: int, own_bytes: int = 0) -> tuple[int, int]:
    """(--cache-disk-max-size, --cache-disk-keep-free-mib) for a volume with ``free_bytes`` free of
    ``capacity_bytes``, where the tier already holds ``own_bytes`` (counted as reusable)."""
    keep_free = min(int(capacity_bytes * DISK_KEEP_FREE_SHARE), DISK_KEEP_FREE_MAX)
    room = max(0, free_bytes + own_bytes - keep_free)
    roomy = max(0, free_bytes + own_bytes - int(capacity_bytes * DISK_KEEP_FREE_SHARE))
    limit = max(min(int(room * DISK_FREE_SHARE), int(capacity_bytes * DISK_MAX_SHARE)),
                int(roomy * DISK_ROOMY_SHARE))
    return limit // MIB, keep_free // MIB


def resume_status(cmd: list[str]) -> dict:
    """Whether the server started with ``cmd`` can save chats for a fast resume now and, when it cannot,
    why: ``low_disk`` (with the free space it needs) or ``unavailable`` (this server or folder cannot).
    The disk can fill after the launch: the server then skips saves, so that is measured here too."""
    if "--cache-disk" in cmd:
        d = Path(cmd[cmd.index("--cache-disk") + 1])
        on = {"on": True, "limit_mib": int(cmd[cmd.index("--cache-disk-max-size") + 1])}
        keep_free = int(cmd[cmd.index("--cache-disk-keep-free-mib") + 1])
        try:
            free = disk_space(d)[0]
            room = (free + dir_bytes(d)) // MIB - keep_free
        except OSError:
            return on
        if room >= DISK_MIN_MIB:
            return on
        return {"on": False, "reason": "low_disk", "free_mib": free // MIB,
                "needs_free_mib": keep_free + DISK_MIN_MIB}
    try:
        free, capacity = disk_space(cache_root())
    except OSError:
        return {"on": False, "reason": "unavailable"}
    limit, keep_free = disk_tier_mib(free, capacity)
    if limit < DISK_MIN_MIB:
        return {"on": False, "reason": "low_disk", "free_mib": free // MIB,
                "needs_free_mib": keep_free + int(DISK_MIN_MIB / DISK_FREE_SHARE)}
    return {"on": False, "reason": "unavailable"}


def free_ram_bytes() -> int | None:
    """Memory macOS could hand to a new program now (free, inactive, purgeable, speculative)."""
    try:
        from localcode.ui.load_failure import free_memory_gb
        gb = free_memory_gb()
    except Exception:  # noqa: BLE001
        return None
    return None if gb is None else int(gb * 1e9)


def _existing(path: Path) -> Path:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def disk_space(path: Path) -> tuple[int, int]:
    """(free, capacity) bytes of the volume that holds ``path``. Free is what the server sees when it
    checks the floor before a write: space macOS could still purge does not count, or this would
    allow a tier whose every save the server then refuses."""
    usage = shutil.disk_usage(_existing(path))
    return usage.free, usage.total


def dir_bytes(path: Path) -> int:
    try:
        return sum(p.stat().st_size for p in path.iterdir() if p.is_file())
    except OSError:
        return 0


_probed: dict[tuple, bool] = {}


def server_has_disk_tier(server_bin: str) -> bool:
    """Whether this llama-server build has the disk tier with LocalCode's free-space floor (upstream
    --cache-disk plus patch 0025). Any other binary would refuse the flags or, without the patch,
    ignore the disk tier at --cache-ram 0, so it only gets the RAM tier."""
    import subprocess
    try:
        st = os.stat(server_bin)
    except OSError:
        return False
    key = (server_bin, st.st_size, st.st_mtime_ns)
    if key not in _probed:
        try:
            out = subprocess.run([server_bin, "--help"], capture_output=True, text=True, timeout=30)
            text = out.stdout + out.stderr
            _probed[key] = "--cache-disk-keep-free-mib" in text and "--cache-disk-max-size" in text
        except (OSError, subprocess.SubprocessError):
            _probed[key] = False
    return _probed[key]


def launch_dir(signature: str) -> Path:
    return cache_root() / hashlib.sha256(signature.encode()).hexdigest()[:24]


def strip(cmd: list[str]) -> list[str]:
    """The command without any prompt cache flag."""
    out: list[str] = []
    i = 0
    while i < len(cmd):
        if cmd[i] in FLAGS:
            i += 2
            continue
        out.append(cmd[i])
        i += 1
    return out


def prune(keep: Path) -> None:
    """Delete the cache folders of older launches, keeping ``keep`` and the most recent others."""
    root = cache_root()
    try:
        others = [d for d in root.iterdir() if d != keep and re.fullmatch(r"[a-f0-9]{24}", d.name)
                  and not d.is_symlink() and d.is_dir()]
        others.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    except OSError:
        return
    for d in others[max(0, KEEP_LAUNCHES - 1):]:
        shutil.rmtree(d, ignore_errors=True)


def apply(cmd: list[str], *, footprint_bytes: int, ram_total_bytes: int, reserve_bytes: int,
          min_state_bytes: int, signature: str | None = None) -> list[str]:
    """Set both tiers on ``cmd`` (replacing earlier values), measured now. With ``signature`` (the
    launch signature, see ui.warmup) the disk tier is on, in that launch's own folder."""
    cmd[:] = strip(cmd)
    free = free_ram_bytes()
    if free is None:
        free = min(ram_total_bytes, footprint_bytes + reserve_bytes + ram_total_bytes // 8)  # cap at 1/16 when unknown
    cmd += ["--cache-ram", str(ram_tier_mib(free, footprint_bytes, reserve_bytes, min_state_bytes))]
    if not signature or not cmd:
        return cmd
    root = cache_root()
    d = launch_dir(signature)
    try:
        if root.is_symlink() or d.is_symlink():
            return cmd
        prune(d)   # before measuring: old launches' files must not be what keeps the tier off
        free_disk, capacity = disk_space(d)
        limit, keep_free = disk_tier_mib(free_disk, capacity, dir_bytes(d))
        if limit < DISK_MIN_MIB or not server_has_disk_tier(cmd[0]):
            return cmd
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        root.chmod(0o700)
        d.mkdir(mode=0o700, exist_ok=True)
        d.chmod(0o700)
        os.utime(d)
    except OSError:
        return cmd
    cmd += ["--cache-disk", str(d), "--cache-disk-max-size", str(limit),
            "--cache-disk-keep-free-mib", str(keep_free)]
    return cmd
