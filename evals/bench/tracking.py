"""Log a bench run to a local MLflow tracking store, the dashboard for comparing runs.

The Inspect logs stay the source of truth; MLflow gets a summary and the .eval files as artifacts. One MLflow run
per configuration: model x quant x tier x build (and drafter, for the inference bench). Compare engine builds or
drafter settings with MLflow's own comparison view.

Default store: a dedicated one for the bench, sqlite at ~/.cache/localcode-bench/mlflow/mlflow.db with artifacts
beside it. It is never the trace store of anyone's own LocalCode use, and the bench never reads one. View it with
`mlflow ui --backend-store-uri sqlite:///$HOME/.cache/localcode-bench/mlflow/mlflow.db --port 5056`. MLflow's
telemetry is switched off before it is imported; nothing leaves the machine.
"""
from __future__ import annotations

import math
import os
from collections import defaultdict
from pathlib import Path

from . import report

STORE = Path.home() / ".cache" / "localcode-bench" / "mlflow"
DEFAULT_URI = f"sqlite:///{STORE / 'mlflow.db'}"


def _quiet_mlflow():
    for k, v in {"MLFLOW_DISABLE_TELEMETRY": "true", "DO_NOT_TRACK": "true", "MLFLOW_DISABLE_AGENT_HINT": "1",
                 "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "false"}.items():
        os.environ[k] = v
    import mlflow
    return mlflow


def _experiment(mlflow, name: str, uri: str) -> str:
    client = mlflow.MlflowClient(uri)
    e = client.get_experiment_by_name(name)
    if e:
        return e.experiment_id
    kwargs = {}
    if uri.startswith("sqlite:///"):
        # Artifacts beside the database.
        art = Path(uri[len("sqlite:///"):]).parent / "mlartifacts" / name.replace(" ", "-")
        art.mkdir(parents=True, exist_ok=True)
        kwargs["artifact_location"] = art.as_uri()
    return client.create_experiment(name, **kwargs)


def metrics_for(rows: list[report.Row]) -> dict[str, float]:
    s = report.summarize(rows)
    out = {}
    est = s["success"]
    if est is not None:
        out.update(success=est.mean, success_ci_low=est.low, success_ci_high=est.high, success_se=est.se)
    if s["pass3"] is not None:
        out["pass_hat_3"] = s["pass3"]
    for k in ("time_per_success_s", "wasted_s", "time_per_success_incl_failures_s"):
        if s[k] is not None:
            out[k] = s[k]
    for k, v in (s["rates"] or {}).items():
        if v is not None and k != "calls":
            out[f"per100_{k}" if k in report.RATE_KEYS or k == "process" else k] = v
    for k, v in s["speed"].items():
        if v is not None:
            out[k] = v
    out["trials"] = s["trials"]; out["tasks"] = s["tasks"]
    return {k: float(v) for k, v in out.items() if isinstance(v, (int, float)) and math.isfinite(v)}


def log_run(rows: list[report.Row], uri: str = DEFAULT_URI, experiment: str | None = None, run_label: str = "") -> list[str]:
    """One MLflow run per (task, arm, model, build). Returns the run ids."""
    mlflow = _quiet_mlflow()
    if uri.startswith("sqlite:///"):
        Path(uri[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    ids = []
    groups = defaultdict(list)
    for r in rows:
        groups[(r.task, r.arm, r.model, r.build or "unknown")].append(r)
    for (task, arm, model, build), rs in sorted(groups.items()):
        exp = experiment or ("localcode-inference" if task in ("engine_speed", "fresh_codegen") else "localcode-bench")
        exp_id = _experiment(mlflow, exp, uri)
        first = rs[0]
        mac = first.mac_before or {}
        env = (first.runtime or {}).get("env") or {}
        drafter = first.drafter or ("off" if str(env.get("LOCALCODE_LLAMA_CPP_MTP_DRAFT", "")) == "0" else "default")
        params = {"task": task, "arm": arm, "model": model, "quant": report.quant_of(model), "build": build,
                  "tier_gb": mac.get("ram_tier_gb"), "tier_emulated": bool((first.runtime or {}).get("ram_gb")) or mac.get("tier_emulated"),
                  "context": (first.runtime or {}).get("context"), "drafter": drafter, "epochs": max(r.epoch for r in rs),
                  "power_source": mac.get("power_source"), "charge_pct": mac.get("charge_pct"),
                  "cpu_speed_limit_pct": mac.get("cpu_speed_limit_pct"), "other_gpu_processes": ",".join(mac.get("other_gpu_processes") or []) or "none",
                  "label": run_label}
        with mlflow.start_run(experiment_id=exp_id, run_name=f"{task} {arm} {model} {build}") as run:
            mlflow.log_params({k: ("" if v is None else str(v))[:500] for k, v in params.items()})
            mlflow.log_metrics(metrics_for(rs))
            for log in sorted({r.log for r in rs}):
                mlflow.log_artifact(log, artifact_path="inspect-logs")
            ids.append(run.info.run_id)
    return ids
