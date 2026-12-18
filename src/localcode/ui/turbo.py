"""Explicit, per-load DFlash2 opt-in for the shared UI server."""
from __future__ import annotations

import hashlib
import logging
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

from localcode import disk_space, transfer
from localcode.bootstrap import DownloadCancelled
from localcode.split_gguf import shard_paths

CPU_SPLIT = "Turbo is off for this size. Part of it runs on the CPU, and the helper would make replies slower."


@dataclass(frozen=True)
class Draft:
    family: str
    architecture: str
    base_layers: int
    repo: str
    revision: str
    size: int
    digest: str

    @property
    def filename(self) -> str:
        return self.family + "-DFlash2-Q4_K_M.gguf"

    def path(self, root: Path) -> Path:
        # Keep the helper out of the model picker.
        return root / ("dflash-" + self.filename)


DRAFTS = (
    Draft("Qwen4-35B-A3B", "qwen4exp", 40, "gufo-org/Qwen4-35B-A3B-DFlash2-GGUF",
          "66d7eb473e4a26ce6331e7cf78a2551b439e341a", 240356608,
          "a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac"),
    Draft("Qwen3.8-27B", "qwen35", 64, "z-lab/Qwen3.8-27B-DFlash2-GGUF",
          "2d9571f8ce46e151f61c6499c99dee6079e1d610", 1143006816,
          "1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd"),
)


def match(path: Path) -> Draft | None:
    # Allow quant variants of the base releases, never a similarly named fine-tune.
    for draft in DRAFTS:
        if re.fullmatch(re.escape(draft.family) + r"-(?:UD-|GSQ-RCO-)?(?:I?Q[1-8](?:_[0-9A-Z]+)*|BF16|F16)(?:-00001-of-\d{5})?\.gguf", path.name):
            return draft
    return None


def split_on_cpu(target: Path, ram_gb: float) -> bool:
    """True when this Mac loads the model with some experts on the CPU (localcode.placement).
    A helper there makes replies slower: every drafted token runs more experts on the CPU."""
    try:
        from localcode.ui.server_cmd import launch_plan
        return launch_plan(str(target), ram_gb).where == "split"
    except Exception:  # noqa: BLE001 - unreadable headers load on the GPU, as server_command does
        return False


def resident_bytes(target: Path) -> int:
    """Bytes the model keeps in memory: tables read from disk on demand do not count."""
    try:
        from localcode.placement import layout_for_file
        lay = layout_for_file(target)
        if lay is not None:
            return lay.resident
    except Exception:  # noqa: BLE001
        pass
    return sum(p.stat().st_size for p in shard_paths(target))


def prepare(command: list[str], draft: Path, meta: dict, target: Path) -> None:
    if "--n-cpu-moe" in command:
        raise ValueError("Turbo is off for this size: part of it runs on the CPU.")
    spec = match(target)
    # Some quants omit the optional MTP layer. Match the transformer depth.
    mtp = meta.get("n_mtp_layers", 0)
    if (not spec or meta.get("architecture") != spec.architecture or mtp not in (0, 1)
            or meta.get("n_layers") != spec.base_layers + mtp):
        raise ValueError("Model metadata does not match the Turbo helper.")
    if "--lookup-cache-dynamic" in command or ("--spec-type" in command and
            command[command.index("--spec-type") + 1] not in ("draft-mtp", "draft-mtp,ngram-mod")):
        raise ValueError("Disable custom speculation settings before trying Turbo.")
    if "--model-draft" in command and "--spec-type" not in command:
        raise ValueError("Disable the custom draft model before trying Turbo.")
    for flag in ("--model-draft", "--spec-type", "--spec-draft-n-max"):
        if flag in command:
            i = command.index(flag)
            del command[i:i+2]
    # Both pinned drafters declare an eight-position block in the bundled server.
    command.extend(["--model-draft", str(draft), "--spec-type", "draft-dflash2,ngram-mod",
                    "--spec-draft-n-max", "7"])


def verified(path: Path, spec: Draft) -> bool:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != spec.size:
        return False
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest() == spec.digest


def install(spec: Draft, root: Path, progress, cancel: threading.Event, *, allow_download: bool) -> Path:
    dest = spec.path(root)
    if dest.exists() or dest.is_symlink():
        if verified(dest, spec):
            return dest
        raise ValueError(f"Invalid helper. Move {dest.name} out of the models folder and retry.")
    if not allow_download:
        raise ValueError("Refresh Turbo to review the helper download.")
    if disk_space.free_bytes(root) < spec.size:
        raise ValueError("Free space in the models folder and try again.")
    staged = dest.with_suffix(".pending")
    url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{spec.filename}"
    transfer.download(url, staged, progress=progress, cancel=cancel)
    if not verified(staged, spec):
        staged.unlink(missing_ok=True)
        raise ValueError("Helper verification failed. Retry the download.")
    if cancel.is_set():
        raise DownloadCancelled()
    staged.replace(dest)
    return dest


class Turbo:
    def __init__(self, supervisor):
        self.sup = supervisor
        self.enabled = False
        self.operation = ("", "")
        self.cancel = threading.Event()

    def status(self):
        s = self.sup
        phase, detail = self.operation
        ready = bool(s.current and s.state["state"] == "ready" and s.proc and s.proc.poll() is None)
        model = s.current if ready or phase else None
        spec = match(s._model_path(model)) if model else None
        split = bool(spec and split_on_cpu(s._model_path(model), s.ram_gb))
        if not phase and not ready:
            detail = "Load Qwen4 35B A3B or Qwen3.8 27B first."
        elif not phase and not spec:
            detail = "Turbo supports Qwen4 35B A3B and Qwen3.8 27B."
        elif not phase and split:
            detail = CPU_SPLIT
        elif not detail:
            detail = "Turbo is on for this model." if self.enabled else "A small helper proposes tokens. Your model checks them."
        size = 0
        if spec and not self.enabled and not spec.path(s.models_dir).is_file():
            size = (spec.size + 999999) // 1000000
        return dict(model=model, enabled=self.enabled and ready, supported=bool(spec and ready and not split),
                    phase=phase, busy=bool(phase), detail=detail, download_mb=size,
                    choose=not phase and not spec and s.state["state"] not in ("loading", "downloading", "stopping"))

    def change(self, body):
        s = self.sup
        if not isinstance(body, dict) or type(body.get("enabled")) is not bool or not body.get("model"):
            return {"error": "A model and a boolean enabled setting are required."}
        if not s.lock.acquire(blocking=False):
            return {"error": "A model operation is in progress. Try again shortly."}
        queued = False
        try:
            status = self.status()
            alias, enabled = body["model"], body["enabled"]
            if enabled and alias == status["model"] and status["detail"] == CPU_SPLIT:
                return {"error": CPU_SPLIT}
            if not status["supported"] or alias != s.current or self.enabled == enabled:
                return {"error": "Model or Turbo state changed. Refresh and try again."}
            if s.bench_status().get("state") == "running" or s.progress().get("phase") != "idle":
                return {"error": "Wait for the current request or benchmark to finish."}
            target = s._model_path(alias)
            spec = match(target)
            if not spec:
                return {"error": "Unsupported model."}
            if enabled and split_on_cpu(target, s.ram_gb):
                return {"error": CPU_SPLIT}
            if enabled:
                total = s.ram_gb * 1024**3
                if resident_bytes(target) + spec.size + max(3 * 1024**3, total * .15) >= total:
                    return {"error": "Insufficient memory for Turbo. Try a smaller quantization."}
                if not spec.path(s.models_dir).is_file() and body.get("download") is not True:
                    return {"error": "A helper download is required. Refresh to review its size."}
            self.cancel.clear()
            self.operation = ("download", "Checking helper…") if enabled else ("reload", "Turning Turbo off…")
            threading.Thread(target=self._worker, args=(alias, target, spec, enabled, body.get("download") is True), daemon=True).start()
            queued = True
            return {"ok": True}
        finally:
            if not queued:
                self.operation = ("", "")
                s.lock.release()

    def _worker(self, alias, target, spec, enabled, allow_download):
        from localcode.ui.server_cmd import server_command
        s = self.sup
        detail = ""
        try:
            def progress(message):
                self.operation = ("download", message)
            if enabled:
                # Validate metadata and user speculation settings before fetching the helper.
                from localcode.runtime import LocalCodeRuntimeGateway
                from localcode.config import load_config
                gateway = LocalCodeRuntimeGateway(load_config().runtime)
                prepare(gateway.llama_server_command(str(target), s.port), spec.path(s.models_dir),
                        gateway._gguf_kv_meta(str(target)) or {}, target)
            draft = install(spec, s.models_dir, progress, self.cancel, allow_download=allow_download) if enabled else None
            cmd = server_command(str(target), s.port, alias, turbo_draft=draft)
            if self.cancel.is_set() or s._closing.is_set():
                raise DownloadCancelled()
            if (s.current != alias or s._model_path(alias) != target or s.bench_status().get("state") == "running"
                    or s.progress().get("phase") != "idle"):
                detail = "Model busy or changed. Retry when idle."
                return
            self.operation = ("reload", "Turning Turbo on…" if enabled else "Turning Turbo off…")
            if self.cancel.is_set() or s._closing.is_set():
                raise DownloadCancelled()
            s.state = dict(state="loading", model=alias, detail=self.operation[1], pct=None)
            try:
                ok = s.start(alias, prepared=cmd)
            except Exception:
                logging.exception("Turbo reload failed")
                ok = False
            if not ok and not s._closing.is_set():
                detail = "Turbo did not start. Turning it off…"
                self.operation = ("reload", detail)
                ok = s.start(alias)
                detail = "Turbo did not start on this model, so it is off."
                enabled = False
            if ok:
                self.enabled = enabled
                s.state = dict(state="ready", model=alias, detail="", pct=None)
            elif not s._closing.is_set():
                raise RuntimeError("Server failed to load")
        except DownloadCancelled:
            detail = "Cancelled. Your model is unchanged."
        except Exception as exc:
            logging.exception("Turbo setup failed")
            detail = str(exc) if isinstance(exc, ValueError) else "Turbo setup failed. Retry or check the server log."
            if s.state["state"] == "loading" and not s._closing.is_set():
                s.stop()
                detail = "Model reload failed. Restart from /server."
                s.state = dict(state="error", model=alias, detail=detail, pct=None)
        finally:
            self.operation = ("", detail)
            s.lock.release()
