"""The Mac's state around a bench arm, and the rule that drops contaminated pairs.

Recorded before and after every arm: power source and charge, the CPU speed limit macOS reports (below 100 means
it is throttling for heat), system swap in use, other processes that run models on the GPU, and the RAM tier
(physical, or emulated when a smaller tier is asked for). Every value can be unknown (None); unknown never counts
as clean. Read only from pmset, sysctl and ps on this machine; nothing is sent anywhere.
"""
from __future__ import annotations

import os
import re
import subprocess

GPU_ENGINES = re.compile(r"(^|/)(llama-server|llama-cli|ollama|ollama_llama_server|lms|LM Studio|mlx_lm|mlx-lm|uzu|"
                         r"koboldcpp|jan|whisper-server|diffusion)(\s|$)", re.I)
TIERS = (16, 24, 32, 48, 64, 128)


def _out(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def physical_ram_gb() -> int | None:
    raw = _out(["sysctl", "-n", "hw.memsize"]).strip()
    return round(int(raw) / 1024 ** 3) if raw.isdigit() else None


def tier_of(ram_gb: int | None) -> int | None:
    if not ram_gb:
        return None
    fits = [t for t in TIERS if t <= ram_gb + 1]
    return fits[-1] if fits else TIERS[0]


def gpu_processes(exclude: set[int] | None = None) -> list[str]:
    """Names of other model engines running now (ours are excluded by pid)."""
    found = []
    args = {}
    for line in _out(["ps", "-axo", "pid=,args="]).splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            args[int(parts[0])] = parts[1]
    for line in _out(["ps", "-axo", "pid=,comm="]).splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid, comm = int(parts[0]), parts[1]
        if pid == os.getpid() or (exclude and pid in exclude):
            continue
        if GPU_ENGINES.search(comm) and not _idle_daemon(comm, args.get(pid, "")):
            found.append(os.path.basename(comm))
    return sorted(found)


def _idle_daemon(comm: str, args: str) -> bool:
    """`ollama serve` holds no model: Ollama loads each model in its own `ollama runner` process."""
    return os.path.basename(comm).lower() == "ollama" and " runner" not in f" {args}"


def snapshot(ram_gb: int | None = None, exclude: set[int] | None = None) -> dict:
    batt = _out(["pmset", "-g", "batt"])
    therm = _out(["pmset", "-g", "therm"])
    swap = _out(["sysctl", "-n", "vm.swapusage"])
    m = re.search(r"(\d+)%", batt)
    lim = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm)
    sw = re.search(r"used\s*=\s*([\d.]+)([MG])", swap)
    phys = physical_ram_gb()
    tier = tier_of(ram_gb or phys)
    return {
        "power_source": "battery" if "'Battery Power'" in batt else "ac" if "'AC Power'" in batt else None,
        "charge_pct": int(m.group(1)) if m else None,
        "cpu_speed_limit_pct": int(lim.group(1)) if lim else None,
        "swap_used_mb": round(float(sw.group(1)) * (1024 if sw.group(2) == "G" else 1)) if sw else None,
        "other_gpu_processes": gpu_processes(exclude),
        "ram_tier_gb": tier,
        "tier_emulated": bool(ram_gb) and tier != tier_of(phys),
    }


def contamination(before: dict, after: dict, max_swap_growth_mb: int = 1024, own_engines: int = 0) -> list[str]:
    """Reasons an arm's timings cannot be trusted. Empty means clean.

    own_engines: engines that belong to the run itself (1 when measuring a server that was already running)."""
    why = []
    for label, s in (("before", before), ("after", after)):
        if len(s.get("other_gpu_processes") or []) > own_engines:
            why.append(f"other model engines running {label}: {', '.join(s['other_gpu_processes'])}")
        lim = s.get("cpu_speed_limit_pct")
        if lim is not None and lim < 100:
            why.append(f"CPU speed limited to {lim}% {label} (heat)")
    if before.get("power_source") != after.get("power_source"):
        why.append(f"power source changed during the arm ({before.get('power_source')} -> {after.get('power_source')})")
    b, a = before.get("swap_used_mb"), after.get("swap_used_mb")
    if b is not None and a is not None and a - b > max_swap_growth_mb:
        why.append(f"swap grew {a - b} MB")
    return why


def pair_contamination(a: dict, b: dict, own_engines: int = 0) -> list[str]:
    """Reasons a pair of arms (each {'before', 'after'}) cannot be compared."""
    why = contamination(a["before"], a["after"], own_engines=own_engines) + contamination(b["before"], b["after"], own_engines=own_engines)
    if a["before"].get("power_source") != b["before"].get("power_source"):
        why.append("the two arms ran on different power sources")
    if a["before"].get("power_source") is None:
        why.append("power source unknown")
    return why
