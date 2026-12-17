"""Run bench arms through Inspect AI, interleaved A B B A, with the Mac's state recorded in every log.

An arm is one configuration (a model, or the same model with a launcher setting such as the drafter off). Each arm
is one `inspect eval` per task with `--epochs`, written to its own folder under the run's log folder. The Mac's state
before the arm goes into the log's eval metadata and the state after is added to the same log when the arm ends,
so the Inspect log stays the single source of truth. Nothing here scores anything: that is the tasks' scorers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from . import macstate


@dataclass
class Arm:
    label: str                       # "A" or "B"
    model: str                       # installed GGUF name or catalog group key (localcode/<model>)
    env: dict[str, str] = field(default_factory=dict)
    note: str = ""


def abba(a: Arm, b: Arm, pairs: int) -> list[Arm]:
    """A B B A A B B A ...: each pair has one of each, and order effects cancel over two pairs."""
    out: list[Arm] = []
    for i in range(pairs):
        out += [a, b] if i % 2 == 0 else [b, a]
    return out


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")[:60]


def _task(name: str, args: dict):
    """The Task object for `localcode_evals/<name>` built with `args` (same as `inspect eval ... -T`)."""
    import localcode_evals._registry as registry
    return getattr(registry, name.split("/")[-1])(**args)


def run_arms(order: list[Arm], tasks: list[tuple[str, dict]], epochs: int, log_dir: Path, ram_gb: int | None = None,
             own_engines: int = 0, display: str = "plain", max_samples: int | None = None,
             position_offset: int = 0) -> list[dict]:
    """Run every arm in `order`; returns one record per arm with its logs and Mac state."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.log import write_eval_log

    from localcode_evals.agent import stop_runtime

    log_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, arm in enumerate(order, position_offset):
        folder = log_dir / f"{i:02d}-{arm.label}-{_slug(arm.model)}"   # one sub-folder per task inside
        before = macstate.snapshot(ram_gb)
        logs = []
        for task_name, args in tasks:
            task_args = {**args}
            if ram_gb:
                task_args["ram_gb"] = ram_gb
            env = {**(task_args.pop("env", None) or {}), **arm.env}
            if env:
                task_args["env"] = env
            meta = {"bench_arm": arm.label, "bench_position": i, "bench_model": arm.model, "bench_env": arm.env,
                    "bench_note": arm.note, "mac_before": before}
            logs += inspect_eval(_task(task_name, task_args), model=f"localcode/{arm.model}", epochs=epochs,
                                 log_dir=str(folder / _slug(task_name.split("/")[-1] + ("-" + args["families"] if args.get("families") else ""))),
                                 metadata=meta, display=display, max_samples=max_samples, fail_on_error=False)
        stop_runtime()                      # free the model before the next arm and before measuring
        after = macstate.snapshot(ram_gb)
        why = macstate.contamination(before, after, own_engines=own_engines)
        for log in logs:
            log.eval.metadata = {**(log.eval.metadata or {}), "mac_after": after, "contamination": why}
            write_eval_log(log, log.location)
        records.append({"position": i, "arm": arm.label, "model": arm.model, "env": arm.env, "folder": str(folder),
                        "logs": [str(log.location) for log in logs], "mac_before": before, "mac_after": after, "contamination": why})
        print(f"arm {i} ({arm.label}, {arm.model}) done: {', '.join(why) if why else 'clean'}", flush=True)
    return records
