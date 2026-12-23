"""localcode's model supervisor for the fork-based front ends (codex, opencode).

Owns the bundled llama-server and exposes a tiny localhost control API that
the in-TUI `/model` picker talks to. The picker itself is NOT reimplemented
here: the catalog comes from localcode's own modules (MODEL_GROUPS, recommend,
hf_quants.fetch_quants, localcode.placement, estimate_decode_tok_s) and downloads flow
through bootstrap.download_model — the same code the Textual picker uses.

    GET  /catalog            level 1: every catalog model, ★ from recommend()
    GET  /quants?group=KEY   level 2: every quant the HF repo ships
    POST /select {"group","filename"}   download if needed, then restart the
                                        server on the SAME port with that gguf
    GET  /status             {"state": idle|downloading|loading|ready|error, ..., "downloads": [unfinished]}
    POST /update {"group","filename"}   download the re-uploaded copy of a community file
    POST /cancel             pause the download in progress (what is downloaded is kept; it does not
                             resume by itself). {"filename", "remove": true} deletes an unfinished one.
    POST /warmup/cancel      stop the prompt warm-up prefill (the user just sent a turn)
    GET  /models_dir         {"path", "free_gb"}
    GET  /progress           prompt-fill progress of the running request (from llama-server /slots)
    GET  /voice/status       {"ready", "recording", "detail"}   (whisper env + STT model)
    POST /voice/start        open the default mic (PortAudio, 16 kHz mono) and start live dictation
    GET  /voice/partial      {"text", "recording"}: what has been heard so far, while recording
    POST /voice/stop         stop, {"text"}: the final transcript (whisper.cpp, local)
    POST /voice/speak {"text"}   read text aloud with macOS `say`
    POST /models_dir {"path"}   change where GGUFs download to (persisted in localcode's config)

The inference port never changes across a switch, so the front end's
base_url stays valid; only the model alias changes.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from localcode.ui.http import local_urlopen
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import localcode
from localcode import bootstrap
from localcode.model_files import model_files, find_model
from localcode.split_gguf import display_alias, is_shard, link_split, parse_shard, resolve_model_path, split_complete, total_bytes
from localcode.fit import comfortable, free_gb
from localcode.hf_quants import fetch_quants
from localcode.models_catalog import (
    MODEL_GROUPS,
    _system_ram_gb,
    choice_for_quant,
    estimate_decode_tok_s,
    footprint_gb,
    installed_drafter_path,
    recommend,
)


# Families whose own GGUF carries the multi-token-prediction head LocalCode drafts with.
_BUILT_IN_MTP_GROUPS = frozenset({"qwen-3.8-27b"})


def _drafting_label(group) -> str:
    """How a family speeds up decoding, shown in /models: "Auto draft" for every kind of drafting (a drafter
    that comes with it, or the model's own MTP head), "No drafter" for none, and nothing for a diffusion model
    (it decodes whole blocks, which is not drafting)."""
    # The sizes list counts the drafter in each size, so this says the same for every model.
    if getattr(group, "drafter", None) is not None:
        return "Auto draft"
    if getattr(group, "community", False) and getattr(group, "sidecars", ()):
        from localcode.hf_community import draft_head_gb
        if draft_head_gb(group):
            return "Auto draft"
    if getattr(group, "architecture", "") == "diffusion_gemma":
        return ""
    if getattr(group, "key", "") in _BUILT_IN_MTP_GROUPS:
        return "Auto draft"
    return "No drafter"

class _CombinedProgress:
    """One percentage over every file of a download: the weights (all parts of a split), then the
    drafter, then the image projector. Each file's own 0-100 % is placed after the files before
    it, weighted by size, and the figure never goes backwards (it used to reach 100 % for the
    weights and start again at 0 % for the next file, which read as a restarted download)."""

    def __init__(self, parts: dict[str, float]):
        self.parts = {k: max(float(v or 0.0), 0.0) for k, v in parts.items()}
        self.best = 0

    def pct(self, part: str, own: int | None) -> int | None:
        total = sum(self.parts.values())
        if own is None:
            return self.best if self.best else None
        if total <= 0 or part not in self.parts:
            self.best = max(self.best, min(100, own))
            return self.best
        before = 0.0
        for key, size in self.parts.items():
            if key == part:
                break
            before += size
        value = int((before + self.parts[part] * min(100, own) / 100) * 100 / total)
        self.best = max(self.best, min(100, value))
        return self.best


def _msg_pct(msg: str) -> int | None:
    if "(" in msg and "%)" in msg:
        try:
            return int(msg.rsplit("(", 1)[1].split("%")[0])
        except ValueError:
            return None
    return None


# A switch that failed while the old model kept serving is shown as an error this long, so the windows
# polling /status (every 1 to 2 s) see why; then the status is ready again and the chat goes on.
NOTICE_AS_ERROR_S = 4.0

QUANT_COLD_WAIT_SEC = 2.5  # max wait for the first-ever quant listing
MIN_SPEED_FRACTION = 0.5  # same rule as tui/screens/model_picker.py
from localcode.ui import run_dir

IMPORT_SOURCES = {"claude": "Claude Code", "codex": "Codex", "cursor": "Cursor"}
from localcode.ui.auth import KEY_ENV, control_token, new_secret, request_allowed, server_headers, server_key, write_auth_file

HERE = run_dir()


VOICE_OPEN_WAIT_S = 8.0   # how long the dictation worker gets to confirm the microphone is open


def log(message: str) -> None:
    """Diagnostics must never paint over the terminal UI."""
    try:
        HERE.mkdir(parents=True, exist_ok=True)
        with (HERE / "supervisor.log").open("a") as stream:
            stream.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
    except OSError:
        pass


def _bandwidth() -> float:
    try:
        from localcode.performance import apple_silicon_bandwidth_gbps
        return apple_silicon_bandwidth_gbps()
    except Exception:  # noqa: BLE001
        return 150.0


def _alias(filename: str) -> str:
    return display_alias(filename)


# A download the user asked for leaves `<file>.intent.json` beside its partial until it finishes: what was being
# fetched, and whether it loads when done. A restarted supervisor resumes those (never a new download), and the
# pickers list them, so a download interrupted by a restart neither disappears nor has to be found again.
INTENT_SUFFIX = ".intent.json"
# Also when only Hugging Face is out of reach (a firewall): that is all the check below can tell.
OFFLINE_DETAIL = "Download paused: Hugging Face cannot be reached. It resumes when it can."
OFFLINE_RETRY_S = 20.0
NETWORK_RETRIES = 3   # tries while online but the download keeps losing its connection


def _online(timeout: float = 5.0) -> bool:
    """Whether Hugging Face can be reached (a plain TCP connect, no request is sent). Behind a proxy the
    proxy is what is connected to: a direct connection is not possible there, and would read as offline."""
    import socket
    from urllib.parse import urlparse
    from urllib.request import getproxies
    target = ("huggingface.co", 443)
    proxy = getproxies().get("https") or getproxies().get("http")
    if proxy:
        parsed = urlparse(proxy if "//" in proxy else f"//{proxy}")
        if parsed.hostname:
            target = (parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    try:
        with socket.create_connection(target, timeout=timeout):
            return True
    except OSError:
        return False


def _network_failure(message: str) -> bool:
    m = (message or "").lower()
    if "secure connection" in m:   # a certificate problem: trying again or waiting to be online does not help
        return False
    return any(w in m for w in ("network error", "timed out", "timeout", "connection", "name resolution",
                                "nodename", "urlopen error", "unreachable", "temporarily", "offline"))


def _plain_reason(message: str) -> str:
    """A short plain reason for a failed extra download, to put after "could not be downloaded: "."""
    short = bootstrap.short_reason(message)
    if short:
        return short
    m = (message or "").lower()
    if _network_failure(m):
        return "no connection"
    if "space" in m or "disk" in m:
        return "not enough free disk space"
    return "something went wrong"


# GET /status is polled by every open window. Its two costly parts, the server.log read behind the
# context budget and the HTTP /health probe, are reused for this long unless the state changes.
STATUS_CACHE_S = 1.0

ALREADY_RUNNING = 75   # exit code: another supervisor holds this user's lock
LOAD_CANCELLED = "Loading was cancelled."


class Supervisor:
    # Assigning any of these is a state change: the cached status parts are recomputed at the next read.
    _STATUS_FIELDS = frozenset({"state", "download", "proc", "current", "ctx", "ctx_total", "slots"})

    def __setattr__(self, name: str, value) -> None:
        object.__setattr__(self, name, value)
        if name in Supervisor._STATUS_FIELDS:
            self._invalidate_status()

    def _invalidate_status(self) -> None:
        object.__setattr__(self, "_status_gen", self.__dict__.get("_status_gen", 0) + 1)

    def _status_part(self, name: str, compute):
        """``compute()``, reused for STATUS_CACHE_S while no state change happened."""
        gen = self.__dict__.get("_status_gen", 0)
        now = time.monotonic()
        cache = self.__dict__.setdefault("_status_cache", {})
        hit = cache.get(name)
        if hit is not None and hit[0] == gen and now - hit[1] < STATUS_CACHE_S:
            return hit[2]
        value = compute()
        cache[name] = (gen, now, value)   # stored under the generation read before computing
        return value

    def __init__(self, server_bin: str, port: int, models_dir: Path, ctx: int) -> None:
        self.server_bin, self.port, self.models_dir, self.ctx = server_bin, port, models_dir, ctx
        self.proc: subprocess.Popen | None = None
        from localcode.addons import Manager
        self.plugins = Manager()
        from localcode.ui.control_queue import ControlQueue
        self.control_queue = ControlQueue()     # changes asked for by other apps (localcode mcp serve)
        self.current: str | None = None           # alias of the loaded model
        self.lock = threading.Lock()
        self._process_lock = threading.RLock()
        self._closing = threading.Event()
        self.speech_lock = threading.Lock()
        self.speech_proc: subprocess.Popen | None = None
        self.windows = WindowLeases()           # the windows using this model (main() names the owner)
        self.state = {"state": "idle", "model": None, "detail": "", "pct": None}
        self.cancel = threading.Event()
        self.active: dict = {}  # {"group": key, "filename": ..} while a download/switch runs
        # A model download runs in the background, apart from the loaded model, so the
        # user keeps working (and can switch to another installed model) meanwhile.
        # {"group", "filename", "model", "state": downloading|done|error|cancelled, "detail", "pct"}
        self.download: dict | None = None
        self.download_cancel = threading.Event()
        self._draft_upgrade: threading.Thread | None = None
        self.ram_gb = _system_ram_gb()
        self.bandwidth = _bandwidth()
        from localcode.ui.log_rotation import rotate
        rotate(HERE / "server.log")   # supervisor.log is rotated by launch.py before it opens it
        self.log = open(HERE / "server.log", "ab", buffering=0)  # noqa: SIM115 (lives with the server)
        self._drop_retired_sidecars()
        # Context budget (ui/context_budget.py): the per-slot context the server
        # really loaded, and how much of it this machine can use at speed.
        self.ctx_total = ctx
        self.slots = 1
        self._bench: dict = {}
        self._bench_lock = threading.Lock()
        self._bench_token = None
        self._bench_intervals = set()
        self._timing = None                    # context_budget.TimingTable for the loaded model
        self._log_offset = 0                   # server.log bytes already fed to it
        self._budget_lock = threading.Lock()
        self._warm_stop = threading.Event()
        self._warm_status = "idle"
        self._context_ready = False
        self._warm_replay = None  # warmup.Replay while the prefix is being pre-read

    # ---- llama-server lifecycle -------------------------------------------
    def _drop_retired_sidecars(self) -> None:
        """Delete drafter files an earlier release downloaded that the catalog
        has since replaced. Only names in models_catalog.RETIRED_SIDECARS."""
        try:
            removed = bootstrap.remove_retired_sidecars(self.models_dir)
        except Exception as e:  # noqa: BLE001
            log(f"supervisor: retired sidecar cleanup skipped: {e}")
            return
        for name in removed:
            log(f"supervisor: removed retired drafter {name} (replaced by a newer catalog drafter)")

    def _server_failure(self) -> dict:
        """Describe an unexpected exit without treating an intentional stop as a crash."""
        process = getattr(self, "proc", None)
        if process is None or getattr(self, "state", {}).get("state") != "ready":
            return {}
        code = process.poll()
        if code is None:
            return {}
        if 128 < code < 160:
            code = 128 - code  # the process guard reports a signal death as 128 + signal
        name = None
        if code < 0:
            try:
                name = signal.Signals(-code).name
            except ValueError:
                name = f"signal {-code}"
        if name == "SIGKILL":
            # Nothing of ours kills a serving model this way: macOS does when memory runs out.
            return {"exit_code": code, "exit_signal": name, "process_id": getattr(process, "pid", None),
                    "detail": "macOS stopped the model, most likely because memory ran out. Close other apps or pick a "
                              "smaller version in /models, or start it again in /server."}
        reason = name or f"exit code {code}"
        verb = "crashed" if code < 0 else "exited unexpectedly"
        return {"exit_code": code, "exit_signal": name,
                "process_id": getattr(process, "pid", None),
                "detail": f"Model server {verb} ({reason}). Open /server to restart it or choose another model in /models."}

    def _busy(self) -> bool:
        """The model server runs and is answering someone, or cannot say that it is not."""
        process = getattr(self, "proc", None)
        return process is not None and process.poll() is None and self.progress().get("phase") != "idle"

    def _operation_failed(self, alias: str, detail: str, process) -> None:
        """End a model operation that failed. While the model that was loaded before it (``process``) still
        serves, the state goes back to ready and the failure is a notice (see server_status); else it is an error."""
        if process is not None and process is getattr(self, "proc", None) and self.current and process.poll() is None:
            self._notice_until = time.monotonic() + NOTICE_AS_ERROR_S
            self.state = {"state": "ready", "model": self.current, "detail": "", "pct": None,
                          "notice": {"model": alias, "detail": detail}}
        else:
            self.state = {"state": "error", "model": alias, "detail": detail, "pct": None}

    def _operation_cancelled(self, process) -> None:
        serving = process is not None and process is getattr(self, "proc", None) and process.poll() is None
        self.state = {"state": "ready" if serving and self.current else "idle", "model": self.current,
                      "detail": "" if serving else "download cancelled", "pct": None}

    def progress(self) -> dict:
        """What the server is doing right now: reading the prompt (with a fraction) or
        generating. Lets the TUI show 'reading context 40%' instead of a bare spinner."""
        failure = self._server_failure()
        if failure:
            return {"phase": "error", **failure}
        # /slots is a task for the server: asking it while the model is unloaded would load it again.
        sleep = self.sleep_state()
        if sleep == "asleep":
            return {"phase": "idle", "sleeping": True}
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/slots", headers=server_headers())
            with local_urlopen(req, timeout=1) as r:
                slots = json.loads(r.read().decode())
        except Exception:  # noqa: BLE001
            # While a request wakes it, /slots waits for the reload.
            return {"phase": "loading", "detail": "Loading the model again"} if sleep == "waking" else {"phase": "unknown"}
        if sleep == "waking":
            self._sleep = "awake"
        slot = next((x for x in slots if x.get("is_processing")), None)
        if slot is None:
            return {"phase": "idle"}
        request = {"request_id": f"{slot.get('id')}:{slot.get('id_task')}",
                   "warmup": getattr(self, "_warm_replay", None) is not None,
                   "context_ready": getattr(self, "_context_ready", False)}
        total = int(slot.get("n_prompt_tokens") or 0)
        cache = int(slot.get("n_prompt_tokens_cache") or 0)
        done = int(slot.get("n_prompt_tokens_processed") or 0)
        nt = slot.get("next_token") or []
        decoded = int((nt[0] if isinstance(nt, list) and nt else nt or {}).get("n_decoded") or 0)
        todo = max(total - cache, 0)
        if decoded > 0 or (todo and done >= todo):
            if slot.get("id") == 0 and not request["warmup"]:
                self._context_ready = True
                request["context_ready"] = True
            return {"phase": "generating", "decoded": decoded, "prompt_tokens": total, **request}
        if todo:
            return {"phase": "reading", "done": done, "todo": todo, "cached": cache, "pct": int(100 * done / todo), **request}
        return {"phase": "reading", "done": 0, "todo": 0, "cached": cache, "pct": 0, **request}

    def vision_info(self) -> dict:
        """What the loaded model could see with, and whether it is on disk. Nothing
        is downloaded here: the user asks via POST /vision/install (the TUI's /vision)."""
        if not self.current:
            return {"vision": False, "vision_available": False, "vision_size_gb": 0.0}
        from localcode.ui.server_cmd import catalog_choice, mmproj_for
        choice = catalog_choice(str(self._model_path(self.current)))
        if getattr(self, "engine", "") == "localcode" and getattr(self, "_engine_blind", False):
            return {"vision": False, "vision_available": False, "vision_size_gb": 0.0}
        ready = mmproj_for(str(self._model_path(self.current))) is not None
        # Downloaded, but the running server started without it.
        on = ready and getattr(self, "_vision_waits", None) != self.current
        # A model found on this Mac has no catalog entry: its projector, when one sits beside it, is all there is.
        available = bool(choice is not None and getattr(choice, "supports_vision", False)) or ready
        return {"vision": on,
                "vision_available": available,
                "vision_size_gb": round(float(getattr(choice, "mmproj_size_gb", 0.0) or 0.0), 2) if available else 0.0}

    def vision_install(self) -> dict:
        """User-requested: download the projector for the loaded model, then restart
        the server with it. Progress is in /status like any download."""
        if not self.current:
            return {"error": "no model loaded"}
        if not self.lock.acquire(blocking=False):
            return {"error": "a model switch is already in progress"}
        if self._busy():
            self.lock.release()
            return {"error": "A reply is in progress. Add image support when it finishes."}
        alias = self.current
        previous_process = getattr(self, "proc", None)
        self.cancel.clear()
        def work() -> None:
            try:
                self.active = {"group": None, "filename": None}
                problem = self.ensure_mmproj(alias)
                if self.cancel.is_set():
                    self._operation_cancelled(previous_process)
                    return
                if problem:
                    self._operation_failed(alias, f"Could not add image support: {problem}.", previous_process)
                    return
                if self._busy():   # a reply started during the download: never cut it off
                    self._vision_waits = alias
                    self._operation_failed(alias, "Image support is downloaded. Add it again when the reply finishes "
                                                  "to turn it on.", previous_process)
                    return
                self.state = {"state": "loading", "model": alias, "detail": "restarting with image support…", "pct": None}
                if self.start(alias):
                    self.state = {"state": "ready", "model": alias, "detail": "", "pct": None}
                else:
                    self.stop()   # no half-loaded server left running behind an error
                    self.state = {"state": "error", "model": alias, "pct": None,
                                  "detail": getattr(self, "load_failure", "")
                                  or "Could not restart the model with image support. Pick it again in /models."}
            except Exception as exc:  # noqa: BLE001
                log(f"supervisor: vision install failed: {type(exc).__name__}: {exc}")
                try:
                    self.stop()
                except Exception:  # noqa: BLE001
                    log("supervisor: could not clean up the model process after the vision install failed")
                self.state = {"state": "error", "model": alias, "pct": None,
                              "detail": "Could not add image support. Pick the model again in /models."}
            finally:
                self.active = {}
                self.lock.release()
        threading.Thread(target=work, daemon=True).start()
        return {"ok": True}

    def bench_start(self, runs: int = 2, sizes=(1024, 8192), *, request_id=None) -> dict:
        """User-requested (/bench): measure the loaded model over its own server.
        Runs on a thread; poll bench_status(). Nothing is loaded or stopped."""
        from localcode import bench
        if not self.current or self.state.get("state") != "ready" or self.proc is None:
            return {"error": "no model is loaded and ready"}
        try:
            runs = int(runs)
            sizes = tuple(int(x) for x in sizes)
        except (TypeError, ValueError):
            return {"error": "bad runs or sizes"}
        if not 1 <= runs <= 5 or not sizes or any(x not in bench.SIZES for x in sizes):
            return {"error": "runs must be 1-5 and sizes among 1K, 8K, 32K"}
        with self._bench_lock:
            if self._bench.get("state") == "running":
                return {"error": "a benchmark is already running", "status": self.bench_status()}
            token = bench.CancelToken()
            self._bench_token = token
            self._bench_request_id = request_id
            self._bench = {"state": "running", "progress": "starting", "model": self.current,
                           "step": 0, "total": len(sizes) * runs, "started_at": time.time()}
        alias, port, ctx, pid = self.current, self.port, self.ctx, self.proc.pid
        load_s = getattr(self, "load_s", None)
        started = self._bench["started_at"]

        def on_step(done: int, total: int) -> None:
            if self._bench_token is token:
                self._bench.update(step=done, total=total)

        def work() -> None:
            self._mark_benchmark(token, True)
            try:
                rep = bench.bench_running(alias, f"http://127.0.0.1:{port}/v1", server_key(), ctx, pid, runs, sizes,
                                          progress=lambda m: self._bench.update(progress=m.strip())
                                          if self._bench_token is token else None,
                                          cancel=token, on_step=on_step, load_s=load_s)
                power = bench.power_warning()
                final = {"state": "done", "model": alias, "report": dict(rep.to_json(), label=bench.short_name(rep.name)),
                         "power": power}
                if rep.status == "ok" and not token.cancelled:
                    data = bench.build_json([rep], runs, [power] if power else [])
                    path = bench.save_results(data)
                    cur = bench.current_row(rep, data, f"{path.name}#0")
                    final["compare"] = bench.compare_with_history(cur, bench.load_history())
                    final["current"] = cur
            except Exception as exc:  # noqa: BLE001
                log(f"supervisor: benchmark failed: {type(exc).__name__}: {exc}")
                final = {"state": "error", "model": alias, "error": "The benchmark could not finish. Try again."}
            finally:
                self._mark_benchmark(token, False)
            with self._bench_lock:
                if self._bench_token is token and not token.cancelled:
                    self._bench = dict(final, started_at=started, finished_at=time.time())
        threading.Thread(target=work, daemon=True).start()
        return {"ok": True}

    def bench_cancel(self) -> dict:
        """User pressed esc in /bench: abort the request in flight and mark the run cancelled."""
        with self._bench_lock:
            if self._bench.get("state") != "running":
                return {"error": "no benchmark is running"}
            self._bench_token.cancel()
            self._bench = {"state": "cancelled", "model": self._bench.get("model"),
                           "started_at": self._bench.get("started_at"), "finished_at": time.time()}
        return {"ok": True}

    def bench_history(self) -> dict:
        from localcode import bench
        return {"runs": bench.load_history()}

    def bench_delete(self, run_id) -> dict:
        from localcode import bench
        if not bench.delete_run(str(run_id)):
            return {"error": "no such saved run"}
        return {"ok": True}

    def bench_status(self) -> dict:
        from localcode import bench
        st = dict(self._bench) or {"state": "idle"}
        st["request_id"] = getattr(self, "_bench_request_id", None)
        # The /models name of the loaded model, for the /bench dialog's text.
        if getattr(self, "current", None):
            st.setdefault("label", bench.short_name(self.current))
        if st.get("state") == "running" and st.get("started_at"):
            st["elapsed_s"] = round(time.time() - st["started_at"], 1)
        return st

    # ---------------------------------------------------------------- import from other agents

    def import_detect(self) -> dict:
        """User-requested (/import): read the user-level configs of other agents now and
        describe what could be brought over. Secret values never leave this process."""
        from localcode import importer
        det = importer.detect()
        plan = {(s.item.kind, s.item.source, s.item.name): s for s in importer.plan(det.items)}
        items = []
        for i, it in enumerate(det.items):
            step = plan[(it.kind, it.source, it.name)]
            row = {"id": str(i), "kind": it.kind, "source": it.source, "label": IMPORT_SOURCES.get(it.source, it.source),
                   "name": it.name, "status": step.status, "final_name": step.final_name,
                   "warnings": list(it.warnings)}
            if step.suggestion:
                row["suggestion"] = step.suggestion
            if it.kind == "mcp":
                spec = it.spec
                row["transport"] = spec.get("type")
                if spec.get("type") == "local":
                    row["command"] = " ".join(importer._quote(a) for a in importer.mask_args([str(c) for c in spec.get("command", [])]))
                    row["env_names"] = sorted(spec.get("environment") or {})
                else:
                    row["url"] = importer.mask_url(str(spec.get("url", "")))
                    row["header_names"] = sorted(spec.get("headers") or {})
            else:
                row.update(description=it.description, size_bytes=it.size, size=importer._human(it.size),
                           tokens=importer.description_tokens(it.description, it.name), has_scripts=it.has_scripts)
            items.append(row)
        return {"items": items, "notes": det.notes}

    def import_apply(self, ids, expected=None) -> dict:
        from localcode import importer
        det = importer.detect()
        try:
            indices = [int(i) for i in ids]
            if any(i < 0 for i in indices):
                return {"error": "unknown item"}
            chosen = [det.items[i] for i in indices]
        except (TypeError, ValueError, IndexError):
            return {"error": "unknown item"}
        if not chosen:
            return {"error": "nothing selected"}
        if expected is not None and [
            {"source": it.source, "name": it.name, "kind": it.kind} for it in chosen
        ] != [expected]:
            return {"error": "Import list changed. Reopen it and try again."}
        steps = importer.plan(chosen)
        for st in steps:
            if st.status == "clash":        # never overwrite: take the suggested free name
                st.status, st.final_name = "new", st.suggestion
        res = importer.apply(steps)
        if res.get("error"):
            return {"error": res["error"]}
        home = str(Path.home())
        bak = res.get("backup")
        if bak and bak.startswith(home):
            bak = "~" + bak[len(home):]
        return {"ok": True, "servers": res["servers"], "skills": res["skills"], "backup": bak}

    def import_hint(self) -> str | None:
        """First-launch pointer to /import. Checks only that other agents' files exist
        (never opens them) and answers once; the answer is remembered in the state dir."""
        from localcode.paths import global_state_dir
        marker = global_state_dir() / "import-hint-shown"
        if marker.exists():
            return None
        home = Path.home()
        found = []
        for label, rels in (("Claude Code", (".claude.json", ".claude/skills")), ("Codex", (".codex/config.toml",)),
                            ("Cursor", (".cursor/mcp.json",))):
            if any(os.path.exists(home / r) for r in rels):
                found.append(label)
        if not found:
            return None
        try:
            marker.write_text("1")
        except OSError:
            return None
        names = found[0] if len(found) == 1 else f"{found[0]} (and {' and '.join(found[1:])})"
        return f"Found settings from {names}. Bring over their MCP servers and skills with Import in /mcps or /skills."

    def _fetch_vision(self, g, filename: str, on_progress, cancel_event=None) -> str:
        """Image support downloads with a vision model, like its drafter: its size was part of the figure the user
        agreed to. Missing it is not fatal: the model runs text-only and /vision can add it later.
        Returns "" or a short plain reason it could not be fetched."""
        if not getattr(g, "mmproj_filename", None):
            return ""
        choice = choice_for_quant(g, filename, 0.0, self._repo_files(g, filename))
        dest = getattr(choice, "mmproj_path", None)
        if dest is None:
            return ""
        if not dest.is_file():
            ok, msg = bootstrap.download_mmproj(choice, on_progress=on_progress, cancel_event=cancel_event)
            if not ok:
                log(f"supervisor: vision projector download failed for {filename}: {msg}")
                return _plain_reason(msg)
        if dest.is_file() and dest.parent != self.models_dir:
            _link_into(dest, self.models_dir / dest.name)
        return ""

    def ensure_mmproj(self, alias: str) -> str:
        """Fetch the model's vision projector (mmproj sidecar). Only called on an
        explicit user request (vision_install). Returns "" when it is on disk, else a short plain reason."""
        try:
            from localcode.ui.server_cmd import catalog_choice
            choice = catalog_choice(str(self._model_path(alias)))
            if choice is None or not getattr(choice, "supports_vision", False):
                return "this model has none"
            dest = choice.mmproj_path
            if dest is None:
                return "this model has none"
            if not dest.is_file():
                def prog(msg: str) -> None:
                    pct = None
                    if "(" in msg and "%)" in msg:
                        try: pct = int(msg.rsplit("(", 1)[1].split("%")[0])
                        except ValueError: pct = None
                    self.state = {"state": "downloading", "model": alias, "detail": f"image support: {msg}", "pct": pct}
                self.state = {"state": "downloading", "model": alias, "detail": "downloading image support…", "pct": None}
                ok, msg = bootstrap.download_mmproj(choice, on_progress=prog, cancel_event=self.cancel)
                if not ok:
                    log(f"supervisor: no vision projector for {alias}: {msg}")
                    return _plain_reason(msg)
            if dest.is_file() and dest.parent != self.models_dir:
                _link_into(dest, self.models_dir / dest.name)
            return ""
        except Exception as e:  # noqa: BLE001
            log(f"supervisor: vision projector step failed: {e}")
            return _plain_reason(str(e))

    def decision(self, body) -> dict:
        from localcode.decision import DecisionError, post, supported, validate_request, validate_response
        data = validate_request(body)
        if self.state.get("state") != "ready" or not self.current or self.proc is None:
            raise DecisionError("Load a decision model before evaluating", 409)
        if not supported(self.current):
            raise DecisionError("This model cannot answer decisions. Load a decision model first.", 409)
        model, process = self.current, self.proc
        result = post(f"http://127.0.0.1:{self.port}/v1/systemone", data, server_headers())
        if self.current != model or self.proc is not process or self.state.get("state") != "ready":
            raise DecisionError("The model changed during the request; evaluate again", 409)
        validate_response(result, data)
        return {**result, "model": model}

    def _model_path(self, alias: str) -> Path:
        """File to load for an alias: ``<alias>.gguf``, or a split quant's first shard.

        The loaded model keeps the absolute path it was loaded from, so a restart,
        vision or warm-up still finds it after the models folder changes."""
        loaded = getattr(self, "_current_path", None)
        if loaded is not None and alias == getattr(self, "current", None) and loaded.is_file():
            return loaded
        return resolve_model_path(self.models_dir, alias)

    def _quant_for(self, g, filename: str):
        return next((q for q in self._quant_rows(g) if q.filename == filename), None)

    def _repo_files(self, g, filename: str) -> tuple:
        """(repo path, bytes) of a community version's files. They can sit in a folder of the repo, and the
        drafter and projector that go with them are looked up from there."""
        if not getattr(g, "community", False):
            return ()
        return tuple(getattr(self._quant_for(g, filename), "shards", ()) or ())

    def _model_ready(self, filename: str, quant=None, found: Path | None = None) -> bool:
        """The file (every shard, at its listed size, for a split) is in the models dir."""
        target = found or self.models_dir / filename
        if not is_shard(filename):
            try:
                return target.is_file() and target.stat().st_size > 0   # an empty file is not a model
            except OSError:
                return False
        from localcode.hf_quants import local_name
        sizes = {local_name(p): n for p, n in (getattr(quant, "shards", None) or ())}
        return split_complete(target, sizes)

    def _upgrade_drafter(self, gguf: Path, cmd: list[str]) -> None:
        """Prepare, from files already on this Mac, the built-in head of the small Qwen 3.8 size for the next
        launch. Nothing is downloaded here: a missing drafter is fetched only when the user agrees to it
        (``with_drafter`` on /select). Never restarts a live model."""
        from localcode import qwen38_head
        if gguf.name != qwen38_head.TARGET:
            return
        if any(flag in cmd for flag in ("--spec-type", "--model-draft", "--lookup-cache-dynamic", "--n-cpu-moe")):
            return
        if self.downloading() or self._closing.is_set():
            return
        worker = getattr(self, "_draft_upgrade", None)
        if worker and worker.is_alive():
            return

        def run():
            try:
                qwen38_head.prepare_local(gguf, self.models_dir, self.ram_gb, cmd, self._closing)
            except Exception as exc:
                log(f"supervisor: skipped optional head preparation ({type(exc).__name__})")

        try:
            self._draft_upgrade = threading.Thread(target=run, daemon=True, name="drafter-upgrade")
            self._draft_upgrade.start()
        except RuntimeError:
            pass  # The supervisor is shutting down.

    def _own_engine(self, cmd: list[str], gguf: Path) -> list[str] | None:
        """LocalCode's own engine for this launch (localcode.engine), or None for llama.cpp."""
        try:
            from localcode import engine
            self.engine_note = ""
            self._engine_on = engine.enabled()
            if not self._engine_on:
                return None
            meta = self._gguf_meta(gguf)
            self.engine_note = engine.problem(cmd, Path(self.models_dir), meta)
            if self.engine_note:
                return None
            self._engine_blind = "--mmproj" in cmd and not engine.model_for(meta).images
            if self._engine_blind:
                self.engine_note = "This model cannot read images on LocalCode's engine yet. To use images, switch the engine off in /settings."
                self.engine_notice = self.engine_note
            return engine.command(cmd, gguf, Path(self.models_dir), meta)
        except Exception as e:  # noqa: BLE001 - choosing the faster engine must never stop a load
            log(f"supervisor: own engine skipped: {type(e).__name__}")
            self.engine_note = "LocalCode's engine could not be checked. The details are in the log."
            return None

    def _engine_switched(self) -> bool:
        """The LocalCode engine switch changed since the loaded model started, in a way that changes what runs it."""
        try:
            from localcode import engine
            on = engine.enabled()
            return on != getattr(self, "_engine_on", on) and (not on or not engine.mac_problem())
        except Exception:  # noqa: BLE001 - without an answer the loaded model stays
            return False

    def engine_reload(self, with_drafter: bool = False) -> dict:
        """Restart the loaded model on the engine /settings now asks for, so nobody has to choose it again.
        ``model`` with its ``state`` when it restarts or already runs where it should; ``waiting`` while a load or a
        reply has to finish first (the caller asks again); ``drafter_gb`` when the engine needs a drafter that is not
        here, fetched once the person agreed (``with_drafter``); else ``message`` says why it stays, "" when nothing
        is loaded."""
        from localcode import engine
        if self.state["state"] in ("loading", "downloading"):
            return {"waiting": "load"}
        group = self._current_group()
        if group is None or self.state["state"] != "ready":
            return {"message": ""}
        if not self._engine_switched():
            return {"model": self.current, "state": "ready"}
        path = self._model_path(self.current)
        if engine.enabled():
            if engine.model_for(self._gguf_meta(path)) is None:
                return {"message": "On. LocalCode's engine does not support the loaded model yet, so it stays on llama.cpp."}
            if not with_drafter and engine.missing_draft(Path(self.models_dir), self._gguf_meta(path)):
                if missing := self._engine_draft(group, path.name):
                    return {"model": self.current, "drafter_gb": missing.size_gb}
                return {"message": "On. This Mac has no memory left for the loaded model's drafter, so it stays on llama.cpp."}
        elif getattr(self, "engine", "") != "localcode":
            return {"message": ""}
        got = self.select(group.key, path.name, **({"with_drafter": True} if with_drafter else {}))
        if got.get("force_required"):
            return {"waiting": "reply"}
        if "error" in got:
            return {"message": f"Saved, but the loaded model was not restarted: {got['error']}"}
        return {"model": got["model"], "state": got.get("state")}

    @staticmethod
    def _gguf_meta(gguf: Path) -> dict | None:
        from localcode.config import load_config
        from localcode.runtime import LocalCodeRuntimeGateway
        return LocalCodeRuntimeGateway(load_config().runtime)._gguf_kv_meta(str(gguf))

    def _engine_draft(self, group, filename: str):
        """The drafter LocalCode's engine would run this installed model with but does not have (engine.Model)."""
        try:
            from localcode import engine
            if not engine.enabled():
                return None
            model = engine.missing_draft(Path(self.models_dir), self._gguf_meta(self.models_dir / filename))
            return model if model and self._drafter_fits(group, filename, model) else None
        except Exception as e:  # noqa: BLE001 - only an offer in the picker depends on it
            log(f"supervisor: engine drafter not offered: {type(e).__name__}")
            return None

    def _engine_ctx_too_small(self, llama_cmd: list[str]) -> bool:
        """LocalCode's engine serves the chat its memory plan holds. One too short to work in is not worth its speed
        where llama.cpp fits a longer one."""
        from localcode.model_config import MIN_USABLE_CTX
        return self.ctx < min(MIN_USABLE_CTX, int(llama_cmd[llama_cmd.index("--ctx-size") + 1]) // max(self.slots, 1))

    def _engine_failed(self, alias: str, what: str) -> None:
        """LocalCode's engine let this model down: llama.cpp runs it instead, and the person is told."""
        self.engine_note = f"LocalCode's engine {what}, so it runs on llama.cpp for now."
        self.engine_notice = f"{alias}: {self.engine_note}"
        log(f"supervisor: {self.engine_notice}")

    def start(self, alias: str, *, prepared: list[str] | None = None, own_engine: bool = True) -> bool:
        """Launch llama-server for ``alias`` and wait while the load progresses.

        There is no fixed deadline: a large or SSD-streamed model and a cold
        Metal shader compile take minutes. The wait ends when the server is
        healthy, the process exits, nothing has progressed for LOAD_STALL_S,
        or the hard cap scaled from the model's size has passed."""
        self.load_failure = ""
        if self._closing.is_set():
            return False
        gguf = self._model_path(alias)
        # localcode's own per-machine server command (RAM-tier context, KV
        # compression, flash-attn, checkpoints) — nothing hardcoded here.
        from localcode.ui.server_cmd import server_command
        cmd = prepared or server_command(str(gguf), self.port, alias)
        if not prepared and self._measure_memory(gguf, cmd):
            cmd = server_command(str(gguf), self.port, alias)   # the window can now use the measurement
        with self._process_lock:
            if self._closing.is_set():
                return False
            self.stop()
            cmd[0] = self.server_bin
            from localcode.ui import warmup
            self._launch_sig = warmup.launch_signature(cmd)   # a saved prefix state is valid for this launch only
            # Prompt cache tiers, sized now that the previous model has let go of its memory; the disk
            # tier lives in a folder of this launch's own (localcode.prompt_cache).
            try:
                from localcode.config import load_config
                from localcode.runtime import LocalCodeRuntimeGateway
                LocalCodeRuntimeGateway(load_config().runtime).apply_prompt_cache(cmd, str(gguf), signature=self._launch_sig)
            except Exception as e:  # noqa: BLE001
                log(f"supervisor: prompt cache left at its launch size: {e}")
            self.ctx = self.ctx_total = int(cmd[cmd.index("--ctx-size") + 1])
            llama_cmd, own = cmd, self._own_engine(cmd, gguf) if own_engine else None
            self.slots = int(cmd[cmd.index("--parallel") + 1]) if "--parallel" in cmd else 1
            cmd = own or cmd
            self.engine = "localcode" if own else "llama.cpp"
            from localcode.ui.auth import redact_command
            self._rotate_server_log()
            self.log.write(f"\n=== {time.ctime()} {' '.join(redact_command(cmd))}\n".encode())
            launch_offset = self.log.tell()
            with self._budget_lock:
                from localcode.ui.context_budget import TimingTable
                self._timing = TimingTable()
                self._log_offset = self.log.tell()
                self._sleep = "awake"
            from localcode.ui.process_guard import spawn_owned
            self.load_s = None
            t_launch = time.monotonic()
            self.proc = spawn_owned(cmd, stdout=self.log, lease_fd=getattr(self, "lease_fd", None))
            process = self.proc
            log(f"supervisor: started model process guard pid {self.proc.pid} for {alias}")
        watch = LoadWatch(self.port, self.log, _size_bytes(gguf))
        while True:
            if self._closing.is_set():
                return False
            if self.cancel.is_set():
                log(f"supervisor: loading {alias} was cancelled")
                with self._process_lock:
                    if self.proc is process:
                        self.stop()
                self.load_failure = LOAD_CANCELLED
                return False
            if process.poll() is not None:
                if own:
                    self._engine_failed(alias, "could not load this model")
                    return self.start(alias, prepared=llama_cmd, own_engine=False)
                self.load_failure = self._explain_load_failure(alias, gguf, launch_offset, stalled=False)
                return False
            if self.healthy():
                self.load_s = round(time.monotonic() - t_launch, 1)
                # Read the model's context and thinking levels before publishing it as loaded:
                # the UI builds the model's entry when the alias first appears in /status and
                # does not rebuild it for a later change to the levels alone.
                self._probe_props(alias)
                if own and self._engine_ctx_too_small(llama_cmd):
                    with self._process_lock:
                        if self.proc is process:
                            self.stop()
                    self._engine_failed(alias, "has room for only a very short chat with this model on this Mac")
                    return self.start(alias, prepared=llama_cmd, own_engine=False)
                self.current = alias
                self._current_path = gguf.absolute()
                self._vision_waits = self._updated_alias = None   # this launch uses the files on disk now
                self._start_warmup(alias)
                self._upgrade_drafter(gguf, cmd)
                return True
            if not watch.progressing():
                log(f"supervisor: {alias} made no load progress for {int(watch.stall_s)} s "
                    f"or passed {int(watch.cap_s)} s; stopping it")
                break
            time.sleep(0.25)
        # Timed out: stop the half-loaded server so the state and the process agree.
        if not self._closing.is_set():
            with self._process_lock:
                if self.proc is process:
                    self.stop()
            if own:
                self._engine_failed(alias, "stopped responding while loading this model")
                return self.start(alias, prepared=llama_cmd, own_engine=False)
            self.load_failure = self._explain_load_failure(alias, gguf, launch_offset, stalled=True)
        return False

    def _rotate_server_log(self) -> None:
        """A long session restarts the server many times: start a fresh server.log once the
        current one passes the limit. Called before a launch, so the offsets taken next
        (the context budget's and the load failure's) count from the new file's start."""
        from localcode.ui.log_rotation import LIMIT, rotate
        try:
            if self.log.tell() <= LIMIT:
                return
        except (OSError, ValueError):
            return
        if rotate(HERE / "server.log", LIMIT):
            old = self.log
            self.log = open(HERE / "server.log", "ab", buffering=0)  # noqa: SIM115 (lives with the server)
            with self._budget_lock:
                self._log_offset = 0
            try:
                old.close()
            except OSError:
                pass

    def _measure_memory(self, gguf: Path, cmd: list[str]) -> bool:
        """Measure the model's memory with the server's fit-params (localcode.mem_profile) the
        first time it loads: about two seconds, no weights loaded. True when a new measurement
        was stored, so the caller rebuilds the launch command with it."""
        try:
            from localcode import mem_profile
            server = Path(self.server_bin)
            args = mem_profile.cache_args_from_cmd(cmd)
            if not mem_profile.supported(server) or mem_profile.cached(gguf, server, args) is not None:
                return False
            self.state = {**self.state, "detail": "Measuring memory…"}
            profile = mem_profile.measure(gguf, server, args)
            if profile is not None:
                log(f"supervisor: measured {gguf.name}: {profile.resident / 1e9:.2f} GB + "
                    f"{profile.per_token / 1024:.1f} KiB per token")
            return profile is not None
        except Exception as exc:  # noqa: BLE001 - a failed measurement keeps the tables
            log(f"supervisor: memory measurement skipped: {type(exc).__name__}")
            return False

    def _explain_load_failure(self, alias: str, gguf: Path, offset: int, *, stalled: bool) -> str:
        """Plain words for a failed load (ui/load_failure.py), from this launch's part of server.log."""
        from localcode.ui.load_failure import explain
        try:
            with open(HERE / "server.log", "rb") as f:
                f.seek(max(offset, 0))
                text = f.read()[-65536:].decode("utf-8", "replace")
        except OSError:
            text = ""
        try:
            from localcode.models_catalog import group_for_filename
            group = group_for_filename(gguf.name)
            name = getattr(group, "display_name", "") or alias or "The model"
            need = _size_bytes(gguf) / 1e9 or None
            return explain(text, name, need, stalled=stalled)
        except Exception:  # noqa: BLE001 - an explanation must never break the failure path
            return ""

    # ---- prompt warm-up (see ui/warmup.py) ----------------------------------
    def _start_warmup(self, alias: str) -> None:
        self._context_ready = False
        from localcode.ui import warmup
        # The own engine keeps its prompt cache on disk itself, so the prefix is already there.
        if not warmup.enabled() or getattr(self, "engine", "") == "localcode":
            self._warm_status = "disabled"
            return
        self._warm_status = "checking"
        self._warm_stop = threading.Event()
        threading.Thread(target=self._warmup_worker, args=(alias, self._warm_stop), daemon=True).start()

    def _warmup_worker(self, alias: str, stop: threading.Event) -> None:
        from localcode.ui import warmup
        port = self.port
        baseline: int | None = None
        model_path = self._model_path(alias)
        try:
            toks = warmup.load(alias, model_path)
            if stop.is_set():
                return
            self._warm_status = "warming" if toks else "cold"
            signature = getattr(self, "_launch_sig", "")
            restore_failed = False
            if toks and signature and warmup.state_matches(alias, signature, toks):
                # The prefix-only state saved after an earlier replay: one read from disk instead
                # of prefilling thousands of tokens. Only into an empty, idle slot (see slot_is_fresh).
                t0 = time.time()
                try:
                    if not stop.is_set() and warmup.slot_is_fresh(port):
                        ms = warmup.restore_state(port, alias, toks)
                        if not stop.is_set():
                            self._warm_status = "warm"
                            self._context_ready = True
                        log(f"warmup: restored {len(toks)} tokens for {alias} from disk in {time.time() - t0:.1f}s "
                            f"(server restore_ms={ms:.0f})")
                        toks = None   # nothing left to replay
                except Exception as e:  # noqa: BLE001
                    log(f"warmup: restore failed for {alias}, replaying instead: {e}")
                    warmup.drop_state(alias)
                    restore_failed = True
            if toks and self._turn_came_first(warmup.slots(port), restore_failed):
                # The server would run the replay after that turn and cut its context back to the prefix.
                self._warm_status = "interrupted"
                log(f"warmup: no replay for {alias}, a request came first")
                toks = None
            if toks:
                t0 = time.time()
                rp = warmup.Replay(port)
                self._warm_replay = rp
                try:
                    tm = rp.run(toks)
                    if not stop.is_set():
                        self._warm_status = "warm"
                        self._context_ready = True
                    log(f"warmup: replayed {len(toks)} tokens for {alias} in {time.time() - t0:.1f}s "
                        f"(server prompt_ms={tm.get('prompt_ms')}, cache_n={tm.get('cache_n')})")
                    # Keep the prefix-only state for the next load of this model.
                    if signature and not stop.is_set() and not rp.cancelled:
                        try:
                            t1 = time.time()
                            size = warmup.save_state(port, alias, toks, signature)
                            log(f"warmup: saved the prefix state for {alias} ({size / 1e6:.0f} MB, {time.time() - t1:.1f}s)")
                        except Exception as e:  # noqa: BLE001
                            log(f"warmup: prefix state not saved for {alias}: {e}")
                except Exception as e:  # noqa: BLE001
                    if rp.cancelled or stop.is_set():
                        if not stop.is_set():
                            self._warm_status = "interrupted"
                        log(f"warmup: replay cancelled after {time.time() - t0:.1f}s (user turn started)")
                    else:
                        log(f"warmup: replay failed for {alias}, forgetting it: {e}")
                        self._warm_status = "failed"
                        warmup.forget(alias)
                finally:
                    if self._warm_replay is rp:
                        self._warm_replay = None
                if stop.is_set():
                    return
                for s in warmup.slots(port) or []:
                    try:
                        baseline = max(baseline or -1, int(s.get("id_task") if s.get("id_task") is not None else -1))
                    except (TypeError, ValueError):
                        pass
        except Exception as e:  # noqa: BLE001
            if not stop.is_set():
                self._warm_status = "failed"
            log(f"warmup: skipped: {e}")
        # Capture this session's first turn so the next load of this model is warm.
        tracker = warmup.CaptureTracker(baseline_task=baseline)
        deadline = time.time() + warmup.CAPTURE_WINDOW_S
        while not stop.is_set() and time.time() < deadline:
            # Asking an idle-unloaded server for its slots would load the model again.
            snap = None if self.sleep_state() == "asleep" else warmup.slots(port)
            if snap is not None:
                slot_id = tracker.observe(snap, time.time())
                if slot_id is not None:
                    try:
                        new = warmup.capture(port, slot_id)
                        merged = warmup.merge_tokens(warmup.load(alias, model_path), new)
                        warmup.store(alias, merged, model_path)
                        log(f"warmup: captured {len(new)} tokens for {alias}, stored {len(merged)}")
                    except Exception as e:  # noqa: BLE001
                        log(f"warmup: capture failed for {alias}: {e}")
                    return
            stop.wait(0.5)

    @staticmethod
    def _turn_came_first(slots, restore_failed: bool) -> bool:
        """A request runs or already filled slot 0 (a failed restore can leave its own tokens there)."""
        return any(s.get("is_processing") or (not restore_failed and s.get("id") == 0 and int(s.get("n_prompt_tokens") or 0))
                   for s in slots or [])

    def cancel_warmup(self) -> dict:
        """The user submitted a turn: stop pre-reading so their request is next."""
        rp = self._warm_replay
        if rp is not None:
            rp.cancel()
            return {"ok": True, "cancelled": True}
        return {"ok": True, "cancelled": False}

    def shutdown(self) -> None:
        """Permanently forbid new model workers before stopping the current one."""
        self._closing.set()
        self.cancel.set()
        if getattr(self, "download_cancel", None) is not None:
            self.download_cancel.set()
        self.stop()

    def stop(self) -> None:
        with self._process_lock:
            self._warm_stop.set()
            self.cancel_warmup()
            if self.proc and self.proc.poll() is None:
                log(f"supervisor: stopping model service pid {self.proc.pid}")
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            owner_pipe = getattr(self.proc, "stdin", None)
            if owner_pipe is not None:
                owner_pipe.close()
            self.proc = None

    def _probe_props(self, alias: str | None = None) -> None:
        """The context the server really gives each request. With --parallel N the
        flag's --ctx-size is split N ways; /props reports the per-slot figure."""
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/props", headers=server_headers())
            with local_urlopen(req, timeout=3) as r:
                props = json.loads(r.read().decode())
            n_ctx = int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)
            slots = int(props.get("total_slots") or 0)
        except Exception:  # noqa: BLE001
            props, n_ctx, slots = {}, 0, 0
        self.thinking = self._thinking_from_props(props, alias or getattr(self, "current", None))
        if slots > 0:
            self.slots = slots
        if n_ctx > 0:
            self.ctx = n_ctx
        elif self.slots > 1:
            self.ctx = max(1, self.ctx_total // self.slots)
        log(f"supervisor: context per slot {self.ctx} (total {self.ctx_total}, slots {self.slots})")

    def _thinking_from_props(self, props: dict, alias: str | None) -> dict:
        """The loaded model's thinking levels (ui/thinking_levels.py), for the UI's /thinking."""
        from localcode.ui.server_cmd import catalog_choice
        from localcode.ui.thinking_levels import thinking_levels
        control = ""
        try:
            path = str(self._model_path(alias)) if alias else ""
            choice = catalog_choice(path) if path else None
            if choice is not None:
                control = choice.reasoning_control or "server"
            from localcode.reasoning_capabilities import ReasoningControl, reasoning_capabilities
            if path and reasoning_capabilities(Path(path).name).control is ReasoningControl.NONE:
                control = "none"
        except Exception:  # noqa: BLE001
            pass
        return thinking_levels(props.get("chat_template_caps"), control, str(props.get("chat_template") or ""))

    def thinking_info(self) -> dict:
        if not self.current:
            return {}
        return {"thinking": getattr(self, "thinking", None) or {"control": "none", "levels": [], "off": True}}

    def _read_timings(self):
        if self._timing is None:
            return
        try:
            with open(HERE / "server.log", "rb") as f:
                f.seek(self._log_offset)
                chunk = f.read()
            self._log_offset += len(chunk)
            self._note_sleep(chunk)
            if chunk and not getattr(self, "_bench_intervals", None):
                self._timing.feed(chunk.decode("utf-8", "replace"))
        except OSError:
            pass

    SLEEP_MARK = b"entering sleeping state"
    WAKE_MARK = b"exiting sleeping state"

    def _note_sleep(self, chunk: bytes) -> None:
        """Follow the server's idle unload (--sleep-idle-seconds) from its log: "asleep" once it
        freed the model, "waking" once a request asked for it again, until the reload answers."""
        asleep, waking = chunk.rfind(self.SLEEP_MARK), chunk.rfind(self.WAKE_MARK)
        if asleep > waking:
            self._sleep = "asleep"
        elif waking >= 0:
            self._sleep = "waking"

    def sleep_state(self) -> str:
        """"awake", "asleep" (model memory freed while idle) or "waking" (loading it again)."""
        lock = getattr(self, "_budget_lock", None)
        if getattr(self, "_timing", None) is not None and lock is not None and lock.acquire(timeout=0.5):
            try:
                self._read_timings()
            finally:
                lock.release()
        return getattr(self, "_sleep", "awake")

    def _mark_benchmark(self, token, starting):
        # Drain both boundaries under the same lock as status polling. A cancelled
        # worker can overlap its replacement, so track both until they exit.
        with self._budget_lock:
            self._read_timings()
            if starting:
                self._bench_intervals.add(token)
            else:
                self._bench_intervals.discard(token)

    def context_info(self) -> dict:
        """Return per-slot context and the timing-based budget for real work (reused for
        STATUS_CACHE_S between state changes: every /status poll would read server.log)."""
        return dict(self._status_part("context", self._context_info))

    def _context_info(self) -> dict:
        from localcode.ui import context_budget as cb
        if not self.ctx:
            # No context yet (no model loaded): there is no budget to speak of (it would read as "1 tokens").
            return {"ctx": self.ctx, "ctx_total": self.ctx_total, "slots": self.slots}
        with self._budget_lock:
            self._read_timings()
            reserve = cb.step_reserve(self.ctx, cb.reply_reserve(self.ctx), cb.TOOL_RESULT_MAX_BYTES)
            return {"ctx": self.ctx, "ctx_total": self.ctx_total, "slots": self.slots,
                    "budget": cb.budget(self.ctx, reserve)}

    def healthy(self) -> bool:
        try:
            with local_urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1) as r:
                return r.status == 200
        except Exception:  # noqa: BLE001
            return False

    def working(self) -> bool:
        """A model download, or an agent turn on the model server (not the warm-up replay)."""
        if self.downloading() or self.state.get("state") == "downloading":
            return True
        process = getattr(self, "proc", None)
        if process is None or process.poll() is not None:
            return False
        p = self.progress()
        if p.get("phase") == "unknown":
            # It answers between batches, so a long read can be late: what it was doing goes on.
            return getattr(self, "_was_working", False)
        self._was_working = p.get("phase") in ("reading", "generating") and not p.get("warmup")
        return self._was_working

    def keep_awake_loop(self) -> None:
        """Hold the Mac awake while working() (ui/keep_awake.py); never while idle."""
        from localcode.ui.keep_awake import POLL_S, KeepAwake
        awake = KeepAwake()
        try:
            while not self._closing.wait(POLL_S):
                try:
                    awake.update(self.working())
                except Exception:  # noqa: BLE001 - never let this thread die holding the Mac awake
                    awake.release()
        finally:
            awake.release()

    def crash_watchdog(self, interval: float = 1.0, cooldown: float = 120.0) -> None:
        """Restart the loaded model once after an unexpected exit.

        A crash mid-reply otherwise leaves every open chat retrying a dead server. One
        automatic restart lets the runtime's retry succeed; a second crash within the
        cooldown stays an error so a model that keeps crashing does not loop.
        """
        last_restart = float("-inf")
        while not self._closing.is_set():
            time.sleep(interval)
            failure = self._server_failure()
            alias = getattr(self, "current", None)
            if not failure or not alias:
                continue
            if failure.get("exit_signal") == "SIGKILL" or time.monotonic() - last_restart < cooldown:
                # Out of memory, where the same launch would end the same way, or crashed again soon after the
                # automatic restart: stay stopped and say so, instead of restarting while reporting "ready".
                if self.lock.acquire(blocking=False):
                    try:
                        if self._server_failure():
                            log(f"supervisor: {failure['detail'].split('. ')[0]}; not restarting")
                            self.state = {"state": "error", "model": alias, "pct": None, "detail": failure["detail"]}
                    finally:
                        self.lock.release()
                continue
            if not self.lock.acquire(blocking=False):
                continue
            try:
                if not self._server_failure():
                    continue
                last_restart = time.monotonic()
                self.cancel.clear()
                log(f"supervisor: {failure['detail'].split('. ')[0]}; restarting {alias} once")
                self.state = {"state": "loading", "model": alias, "detail": "restarting after a crash", "pct": None}
                crashed_own = getattr(self, "engine", "") == "localcode"
                if crashed_own:   # the same launch could end the same way; llama.cpp also runs every model it does
                    self._engine_failed(alias, "crashed on this model")
                if self.start(alias, **({"own_engine": False} if crashed_own else {})):
                    self.state = {"state": "ready", "model": alias, "detail": "", "pct": None}
                    log(f"supervisor: {alias} restarted after a crash")
                else:
                    self.stop()   # state says error, so no half-loaded process may keep running
                    self.state = {"state": "error", "model": alias, "pct": None,
                                  "detail": LOAD_CANCELLED if getattr(self, "load_failure", "") == LOAD_CANCELLED else
                                  "Model server crashed and could not restart. Open /server to retry or choose another model."}
            except Exception as exc:  # noqa: BLE001
                # The watchdog must outlive any failure: a dead thread would leave the
                # state at "loading" forever, and /server refuses to act while loading.
                log(f"supervisor: restart after a crash failed: {type(exc).__name__}: {exc}")
                try:
                    self.stop()
                except Exception:  # noqa: BLE001
                    log("supervisor: could not clean up the model process after a failed restart")
                self.state = {"state": "error", "model": alias, "pct": None,
                              "detail": "Could not restart the model after it crashed. Open /server to try again, or pick another model in /models."}
            finally:
                self.lock.release()

    def server_status(self) -> dict:
        """Report current liveness, not just the last successful model load."""
        state = dict(self.state)
        process = self.proc
        running = process is not None and process.poll() is None
        ready = running and state["state"] == "ready" and self._status_part("health", self.healthy)
        failure = self._server_failure()
        if failure:
            state.update(state="error", **failure)
        elif state["state"] == "ready" and not ready:
            state.update(state="error", detail="Model server is unavailable. If it stays that way, stop and start it in /server.")
        elif ready and state.get("notice") and time.monotonic() < getattr(self, "_notice_until", 0.0):
            state.update(state="error", **state["notice"])
        sleep = self.sleep_state() if running else "awake"
        return dict(state, server_running=running, server_ready=ready,
                    sleeping=sleep == "asleep", waking=sleep == "waking",
                    version=localcode.__version__, process_id=getattr(process, "pid", None),
                    engine=getattr(self, "engine", "") if running else "",
                    engine_note=getattr(self, "engine_note", ""), engine_notice=getattr(self, "engine_notice", ""),
                    warmup=getattr(self, "_warm_status", "idle"))

    def server_action(self, action: str, *, force: bool = False) -> dict:
        """Queue an explicit lifecycle action; retain session and selected model."""
        if action not in ("start", "stop"):
            return {"error": "Unknown server action"}
        if not self.lock.acquire(blocking=False):
            return {"error": "A model operation is in progress; wait and refresh /server"}
        queued = False
        previous = dict(self.state)
        try:
            if self.state["state"] in ("loading", "downloading", "stopping"):
                return {"error": "A model operation is in progress; wait and refresh /server"}
            running = self.proc is not None and self.proc.poll() is None
            if action == "stop":
                if running and not force:
                    phase = self.progress().get("phase")
                    if phase != "idle":
                        return {"error": "A request is active." if phase in ("reading", "generating", "prefill") else "Server activity could not be checked.",
                                "force_required": True, "phase": phase}
                if not running:
                    self.state = {"state": "stopped", "model": self.current, "detail": "Model server stopped. Use /server to start it.", "pct": None}
                    return {"ok": True, "state": "stopped"}
                self.state = {"state": "stopping", "model": self.current, "detail": "Stopping model server…", "pct": None}
            else:
                if running:
                    return {"error": "Model server is already running. Stop it first to restart."}
                if not self.current:
                    return {"error": "No previous model. Pick a model in /models first."}
                if not _safe_filename(self.current + ".gguf") or not self._model_path(self.current).is_file():
                    return {"error": "The previous model file is missing. Pick another in /models."}
                self.cancel.clear()
                self.state = {"state": "loading", "model": self.current, "detail": "Reloading model…", "pct": None}
            threading.Thread(target=self._server_action_worker, args=(action, force), daemon=True).start()
            queued = True
            return {"ok": True, "state": self.state["state"]}
        except Exception:
            self.state = previous
            log("Could not start server lifecycle worker")
            return {"error": "Could not begin the operation. Refresh /server and retry."}
        finally:
            if not queued:
                self.lock.release()

    def _server_action_worker(self, action: str, force: bool = False) -> None:
        try:
            if action == "stop":
                # Recheck immediately before stopping, including other API clients.
                if not force and self.proc is not None and self.proc.poll() is None and self.progress().get("phase") != "idle":
                    self.state = {"state": "ready", "model": self.current, "detail": "Stop cancelled: a request started. Cancel it and retry.", "pct": None}
                    return
                self.stop()
                self.state = {"state": "stopped", "model": self.current, "detail": "Model server stopped. Use /server to start it.", "pct": None}
            elif self.start(self.current):
                self.state = {"state": "ready", "model": self.current, "detail": "", "pct": None}
            else:
                self.stop()
                self.state = {"state": "error", "model": self.current, "detail": getattr(self, "load_failure", "") or "Could not load the model. Try again from /server, or pick another model in /models.", "pct": None}
        except Exception as exc:
            log(f"Server {action} failed: {exc}")
            try:
                self.stop()
            except Exception:
                log("Could not clean up model process after lifecycle failure")
            self.state = {"state": "error", "model": self.current, "detail": "Could not finish that model step. Open /server and try again.", "pct": None}
        finally:
            self.lock.release()

    # ---- catalog ------------------------------------------------------------
    def _rec_repo(self) -> str | None:
        try:
            return recommend(self.ram_gb).hf_repo
        except Exception:  # noqa: BLE001
            return None

    def _current_repo(self) -> str | None:
        if not self.current:
            return None
        from localcode.models_catalog import group_for_filename
        g = group_for_filename(self.current + ".gguf")
        return g.hf_repo if g else None

    def _installed_models(self) -> dict[str, Path]:
        # The picker polls frequently. Avoid recursively rescanning external
        # caches on every poll while noticing removals immediately.
        cached = getattr(self, "_model_file_cache", None)
        now = time.monotonic()
        if cached and cached[0] == self.models_dir and now - cached[1] < 3:
            return {name: path for name, path in cached[2].items() if path.is_file()}
        files = model_files(self.models_dir)
        self._model_file_cache = (self.models_dir, now, files)
        return files

    def catalog(self) -> dict:
        from localcode.models_catalog import group_for_filename
        installed: dict[str, int] = {}
        dirs: dict[str, set[Path]] = {}
        community: dict[str, object] = {}
        unknown: list[Path] = []
        for file in self._installed_models().values():
            if not file.is_file() or file.name.lower().startswith("mmproj"):
                continue
            group = group_for_filename(file.name)
            if group:
                installed[group.key] = installed.get(group.key, 0) + 1
                dirs.setdefault(group.key, set()).add(file.parent)
                if getattr(group, "community", False):
                    community[group.key] = group
            else:
                unknown.append(file)
        rec, cur = self._rec_repo(), self._current_repo()
        process = getattr(self, "proc", None)
        loaded = process is not None and process.poll() is None and self.state["state"] == "ready"
        groups = []
        from localcode import hf_community
        from localcode.models_catalog import HIDDEN_GROUP_KEYS
        # Three sections: official models (the makers' own, the catalog), community models (curated
        # picks plus any community model already downloaded) and any model (Hugging Face search).
        shown = sorted(community.values(), key=lambda g: g.display_name.lower())
        for g in [*MODEL_GROUPS, *shown]:
            if g.key in HIDDEN_GROUP_KEYS and g.hf_repo != cur:
                continue
            is_community = bool(getattr(g, "community", False))
            chosen = hf_community.pick(g.hf_repo) if is_community else None
            groups.append({
                "community": is_community,
                "section": "community" if is_community or getattr(g, "section", "official") == "community" else "official",
                "key": g.key, "display_name": chosen[1] if chosen else g.display_name,
                "drafting": _drafting_label(g),
                "maker": chosen[2] if chosen else g.maker,
                "license": g.license, "hf_repo": g.hf_repo,
                "recommended": g.hf_repo == rec, "current": g.hf_repo == cur,
                "loaded": loaded and g.hf_repo == cur,
                "installed_count": installed.get(g.key, 0),
                # A model not downloaded yet gets image support with it; "download" is left for one already on
                # disk without it (added with /vision).
                **({"vision": "included", "vision_size_gb": 0.0} if getattr(g, "mmproj_filename", None) and not installed.get(g.key)
                   else self._group_vision(g, dirs.get(g.key, set()))),
                "downloading": self.downloading() and self.download.get("group") == g.key,
                "pct": self.download.get("pct") if self.downloading() and self.download.get("group") == g.key else None,
            })
        groups += self._local_groups(unknown, loaded)
        # Curated community picks not downloaded yet: listed from the pick alone (no network); their
        # sizes are fetched when the user opens one.
        listed = {g["hf_repo"].lower() for g in groups}
        for repo, name, maker, vision in hf_community.PICKS:
            if repo.lower() in listed:
                continue
            key = hf_community.KEY_PREFIX + repo
            groups.append({
                "community": True, "section": "community", "key": key, "display_name": name, "maker": maker,
                "license": "", "hf_repo": repo, "recommended": False, "current": False, "loaded": False,
                "installed_count": 0, "vision": "included" if vision else "none", "vision_size_gb": 0.0,
                "downloading": self.downloading() and self.download.get("group") == key,
                "pct": self.download.get("pct") if self.downloading() and self.download.get("group") == key else None,
            })
        # Unfinished downloads (running, waiting for the network, or paused): their group says so, and one the
        # list would not show (a Hugging Face search result) is added, so a started download is never lost.
        downloads = self.unfinished_downloads()
        by_key = {g["key"]: g for g in groups}
        for d in downloads:
            row = by_key.get(d["key"])
            if row is None:
                hf = d["key"].startswith(hf_community.KEY_PREFIX)
                row = {"community": hf, "section": "community" if hf else "official", "key": d["key"],
                       "display_name": d["display_name"], "maker": "", "license": "",
                       "hf_repo": d["key"][len(hf_community.KEY_PREFIX):] if hf else "",
                       "recommended": False, "current": False, "loaded": False, "installed_count": 0,
                       "vision": "none", "vision_size_gb": 0.0, "downloading": False, "pct": None}
                groups.append(row)
                by_key[d["key"]] = row
            row["download"] = d
            if d["running"]:
                row["downloading"], row["pct"] = True, d["pct"]
            elif not row.get("downloading"):
                row["paused"], row["pct"] = True, d["pct"]
        return {"ram_gb": self.ram_gb, "current": self.current, "groups": groups, "downloads": downloads,
                "models_dir": str(self.models_dir), "experimental": True}

    def _local_groups(self, files: list[Path], loaded: bool) -> list[dict]:
        """Model files no catalog entry or community download knows (copied in by the user, downloaded
        by an older LocalCode, kept by another app): listed from their own headers, as installed."""
        from localcode import local_models
        found = []
        for file in files:
            try:
                m = local_models.describe(file)
            except Exception as exc:  # noqa: BLE001 - one odd file must never break the picker
                log(f"Could not read a local model header: {type(exc).__name__}")
                continue
            if m is not None:
                found.append((m, local_models.group(m)))
        names: dict[str, int] = {}
        for m, _ in found:
            names[m.display_name.lower()] = names.get(m.display_name.lower(), 0) + 1
        out = []
        for m, g in sorted(found, key=lambda pair: (pair[0].display_name.lower(), pair[0].filename)):
            name = m.display_name if names[m.display_name.lower()] == 1 else f"{m.display_name} ({m.label})"
            current = _alias(m.filename) == self.current
            out.append({
                "community": True, "section": "community", "local": True,
                "key": m.key, "display_name": name, "maker": m.maker,
                "license": m.license, "hf_repo": "", "filename": m.filename,
                "architecture": m.architecture, "context_length": m.context_length, "tools": m.tools,
                **({"unsupported": m.unsupported} if m.unsupported else {}),
                "recommended": False, "current": current, "loaded": loaded and current,
                "installed_count": 1,
                # Its projector, when one belongs to it, is already beside it: nothing to download.
                "vision": "ready" if g.mmproj_filename else "none",
                "vision_size_gb": round(float(g.mmproj_size_gb or 0.0), 2),
                "downloading": False, "pct": None,
            })
        return out

    def _local_model(self, key: str):
        """The local model file behind a ``file:`` key, if it is still on this Mac."""
        from localcode import local_models
        filename = local_models.filename_of(key)
        if not _safe_filename(filename):
            return None
        path = self._installed_models().get(filename)
        return local_models.describe(path) if path is not None else None

    def _group_vision(self, g, weight_dirs: set[Path]) -> dict:
        """Picker column: can this model read images, and is its vision file
        (the mmproj projector, separate from the weights) already on disk? The
        server finds it in the models folder or next to the weights (mmproj_for)."""
        if not g.mmproj_filename:
            return {"vision": "none", "vision_size_gb": 0.0}
        from localcode.bootstrap import _is_mmproj_complete
        dirs = {Path(self.models_dir), *weight_dirs}
        ready = any(_is_mmproj_complete(d / g.mmproj_filename, g) for d in dirs) or any(
            (d / name).is_file() for d in dirs for name in getattr(g, "mmproj_previous", ()))
        return {"vision": "ready" if ready else "download", "vision_size_gb": round(float(g.mmproj_size_gb or 0.0), 2)}

    def _quant_rows(self, g, refresh: bool = False):
        from localcode import local_models
        if local_models.is_key(g.key):
            # A file found on this Mac: its one row, never a listing from Hugging Face.
            m = local_models.known(g.key) or self._local_model(g.key)
            return [local_models.quant(m)] if m is not None else []
        from localcode.hf_quants import Quant, _parse_label, _read_cache
        from localcode.models_catalog import CHOICES
        cached = _read_cache(g.hf_repo)
        memory = self.__dict__.setdefault("_quant_memory", {})
        rows, fetched = memory.get(g.hf_repo, cached or ([], 0))
        if cached and cached[1] > fetched:
            rows, fetched = cached
        # Opening the picker re-checks the repo (one small request, at most once a minute): a listing
        # is reused while the repo's commit is unchanged, so sizes uploaded since show at once.
        if refresh:
            lock = self.__dict__.setdefault("_quant_lock", threading.Lock())
            with lock:
                pending = self.__dict__.setdefault("_quant_pending", set())
                attempts = self.__dict__.setdefault("_quant_attempts", {})
                if g.hf_repo not in pending and time.monotonic() - attempts.get(g.hf_repo, -60) >= 60:
                    pending.add(g.hf_repo)
                    attempts[g.hf_repo] = time.monotonic()
                    done = threading.Event()
                    self.__dict__.setdefault("_quant_done", {})[g.hf_repo] = done
                    def fetch():
                        try:
                            listed = fetch_quants(g.hf_repo, revalidate=True)
                            # Stamp with the time the listing was really fetched. A failed
                            # fetch returns the stale cache or [] and writes nothing, so it
                            # must not look fresh (that hid variants for a day).
                            saved = _read_cache(g.hf_repo)
                            memory[g.hf_repo] = (listed, saved[1] if saved else fetched)
                        except Exception as exc:
                            log(f"Quant refresh failed: {type(exc).__name__}")
                        finally:
                            with lock:
                                pending.discard(g.hf_repo)
                            done.set()
                    try:
                        threading.Thread(target=fetch, daemon=True).start()
                    except RuntimeError:
                        pending.discard(g.hf_repo)
        # Trusted curated choices keep a first-time/offline picker usable too, and win over the
        # listing: they are pinned to a revision, and the listing is of `main`, whose shards can
        # be re-uploaded with other sizes (the pinned bytes then failed the size check forever).
        known = {q.filename: q for q in rows if not q.is_mmproj}
        for choice in CHOICES:
            label = _parse_label(choice.filename)
            if choice.hf_repo == g.hf_repo and label:
                known[choice.filename] = Quant(choice.filename, choice.size_gb, label, False, choice.shards)
        return list(known.values())

    def _group(self, key: str):
        """A catalog group, or a Hugging Face community repo (``hf:owner/repo``) when
        Experimental features is on (or it is the model already loaded)."""
        g = next((g for g in MODEL_GROUPS if g.key == key), None)
        from localcode import hf_community, local_models
        if g is None and local_models.is_key(key):
            m = self._local_model(key)
            return local_models.group(m) if m is not None else None
        if g is not None or not key.startswith(hf_community.KEY_PREFIX):
            return g
        current = self._current_group()
        if current is not None and current.key == key:
            return current
        return hf_community.group(key)

    def _current_group(self):
        if not self.current:
            return None
        from localcode.models_catalog import group_for_filename
        return group_for_filename(self.current + ".gguf")

    def hf_search(self, query: str) -> dict:
        # Always an answer: an exception here closed the socket and the UI crashed (0.5.50rc2).
        try:
            from localcode import hf_community
            return hf_community.search(query)
        except Exception:  # noqa: BLE001
            return {"query": query, "results": [], "error": "Hugging Face search is not available right now. Try again in a moment."}

    RECOMMEND_TTL_S = 6 * 3600
    RECOMMEND_RETRY_S = 45.0   # a failed list is shown as failed this long before it is tried again

    def hf_recommended(self) -> dict:
        """"Recommended for this Mac" (hf_community.recommended), computed once in the background
        (about a dozen Hugging Face requests) and kept for RECOMMEND_TTL_S. Answers at once:
        ``pending`` while the first list is being made, so the picker polls."""
        lock = self.__dict__.setdefault("_rec_lock", threading.Lock())
        with lock:
            hit = self.__dict__.get("_rec_list")
            running = self.__dict__.get("_rec_running", False)
            fresh = hit is not None and time.monotonic() - hit[0] < (
                self.RECOMMEND_RETRY_S if hit[1].get("error") else self.RECOMMEND_TTL_S)
            if not fresh and not running:
                self._rec_running = True

                def work() -> None:
                    try:
                        from localcode import hf_community
                        listed = hf_community.recommended(self.ram_gb)
                    except Exception as exc:  # noqa: BLE001
                        log(f"Recommended list failed: {type(exc).__name__}")
                        listed = {"results": [], "error": "Suggestions are not available right now."}
                    with lock:
                        self._rec_list = (time.monotonic(), listed)
                        self._rec_running = False
                try:
                    threading.Thread(target=work, daemon=True).start()
                except RuntimeError:
                    self._rec_running = False
                running = self._rec_running
        listed = hit[1] if hit else {"results": []}
        return {**listed, "pending": bool(running) and not fresh, "ram_gb": self.ram_gb}

    def quants(self, key: str, want: str = "") -> dict:
        """``want``: a quant named in a Hugging Face reference (``org/repo:Q4_K_M``); its row is
        marked ``wanted`` so the picker opens on it. Choosing it is still the user's step."""
        g = self._group(key)
        if g is None:
            from localcode import hf_community
            if key.startswith(hf_community.KEY_PREFIX) and hf_community.recently_rate_limited():
                return {"error": hf_community.RATE_LIMITED}
            return {"error": f"unknown group {key}"}
        from localcode import local_models
        from localcode.hf_quants import _read_cache
        from localcode import hf_quants as _hf_quants
        local = local_models.known(g.key) if local_models.is_key(g.key) else None
        cold = local is None and not _read_cache(g.hf_repo) and g.hf_repo not in self.__dict__.get("_quant_memory", {})
        rows = self._quant_rows(g, refresh=local is None)
        done = self.__dict__.get("_quant_done", {}).get(g.hf_repo) if local is None else None
        if cold and done is not None:
            done.wait(QUANT_COLD_WAIT_SEC)
        # Snapshot pending BEFORE reading the final rows. If the fetch finishes
        # between these operations the UI may poll once more, but it can never
        # stop polling with the pre-fetch empty list.
        listing = local is None and g.hf_repo in self.__dict__.get("_quant_pending", set())
        if done is not None and not listing:
            rows = self._quant_rows(g)
        # Local weights remain selectable even when HF is offline, or its
        # current listing no longer contains a previously downloaded quant.
        from localcode.hf_quants import Quant, _parse_label
        from localcode.models_catalog import group_for_filename
        installed = self._installed_models()
        listed = {q.filename for q in rows}
        for filename, path in installed.items():
            label = _parse_label(filename)
            if not label and getattr(g, "community", False):
                label = "GGUF"
            if local is None and label and filename not in listed and group_for_filename(filename) == g:
                try:
                    rows.append(Quant(filename, total_bytes(path) / 1e9, label, False))
                except OSError:
                    continue
        rows.sort(key=lambda q: q.size_gb)
        from localcode.hf_quants import match_quant
        wanted = match_quant([q.label for q in rows], want) if want else None
        rec_idx = self._recommended_quant_idx(rows, g.display_name, g)
        max_idx = self._largest_fit_idx(rows, g)
        process = getattr(self, "proc", None)
        loaded = process is not None and process.poll() is None and self.state["state"] == "ready"
        out = []
        # A vendor-trained drafter ships with the model (downloaded with it,
        # loaded with it), so the size the user sees and the RAM fit include it.
        draft_gb = float(getattr(getattr(g, "drafter", None), "size_gb", 0.0) or 0.0)
        # The fit badge counts weights + drafter + vision projector (footprint_gb).
        for i, q in enumerate(rows):
            placed = self._row_plan(q, g)
            # The figure the user agrees to: weights, drafter and image support (all downloaded together).
            total_gb = self._row_total_gb(q, g)
            # What loads: the same less any table the server reads from disk on demand, and less the
            # drafter when this Mac leaves it out (experts split, or the model fits only without it).
            footprint = self._row_loaded_gb(q, g, placed)
            # Speed estimates assume the whole model on the GPU; a split row has none.
            spd = estimate_decode_tok_s(q.size_gb, g.display_name, self.bandwidth) if placed.where == "gpu" else None
            out.append({
                "filename": q.filename, "alias": _alias(q.filename), "label": q.label,
                **({"unsupported": q.unsupported} if getattr(q, "unsupported", "") else {}),
                "size_gb": round(total_gb, 1), "fit": "split" if placed.where == "split" else placed.fit,
                **({"needs_ram_gb": self._row_needs_gb(q, g)}
                   if placed.where != "split" and placed.fit == "too_big" else {}),
                "tok_s": spd, "recommended": i == rec_idx,
                **({"wanted": True} if i == wanted else {}),
                "comfortable": comfortable(footprint, self.ram_gb, q.filename),
                "free_gb": round(max(free_gb(footprint, self.ram_gb, q.filename), 0.0), 1),
                "downloaded": (downloaded := q.filename in installed and self._model_ready(q.filename, q, installed.get(q.filename))),
                # Image support a downloaded size still lacks: fetched when /select is sent with vision: true.
                # (A size not downloaded yet already counts it in size_gb and always comes with it.)
                "vision_download_gb": vision_gb if downloaded and (vision_gb := round(self._row_vision_gb(q, g), 2)) and self._vision_missing(g, _alias(q.filename), installed.get(q.filename)) else 0.0,
                # The drafter this installed size could use but lacks: fetched when /select is sent with with_drafter: true.
                **({"missing_drafter_gb": gb} if downloaded and (gb := self._missing_drafter_gb(q, g)) else {}),
                "current": _alias(q.filename) == self.current,
                "loaded": loaded and _alias(q.filename) == self.current,
                "downloading": self.downloading(q.filename),
                "pct": self.download.get("pct") if self.downloading(q.filename) else None,
                # A community file re-uploaded on Hugging Face since it was downloaded: GB to fetch.
                **({"update_gb": max(0.1, round(update["bytes"] / 1e9, 1))}
                   if downloaded and (update := self._community_update(g, q)) else {}),
            })
        return {"group": g.key, "display_name": g.display_name, "maker": g.maker,
                "drafting": _drafting_label(g),
                "license": g.license, "ram_gb": self.ram_gb, "quants": out,
                "community": bool(getattr(g, "community", False)),
                "largest_fit_idx": max_idx,
                "listing": listing,
                # The list could not be fetched (offline or Hugging Face down): not the same as a repo with no sizes.
                **({"listing_failed": True} if not listing and local is None and _hf_quants.listing_failed(g.hf_repo) else {}),
                "drafter_size_gb": round(draft_gb, 2),
                "vision_size_gb": round(float(getattr(g, "mmproj_size_gb", 0.0) or 0.0), 2) if getattr(g, "mmproj_filename", None) else 0.0,
                **({"local": True, "architecture": local.architecture, "context_length": local.context_length,
                    "tools": local.tools} if local is not None else {})}

    def model_facts(self, filename: str, key: str) -> dict:
        """What a downloaded model takes on this Mac, by the plan that would load it. Empty when it cannot be told."""
        from localcode import local_models
        from localcode.hf_quants import Quant, _parse_label
        from localcode.models_catalog import group_for_filename
        try:
            q = Quant(filename, total_bytes(self._installed_models()[filename]) / 1e9, _parse_label(filename) or "GGUF", False)
            group = self._group(key) if local_models.is_key(key) else group_for_filename(filename)
            placed = self._row_plan(q, group)
            return {"memory_gb": round(self._row_loaded_gb(q, group, placed)),
                    "fit": "split" if placed.where == "split" else placed.fit}
        except Exception as exc:  # noqa: BLE001 - one odd file must not hide the others
            log(f"No memory facts for a model: {type(exc).__name__}")
            return {}

    def measured_speed(self) -> dict | None:
        """Tokens per second of the loaded model's own replies since it loaded."""
        if self._timing is None:
            return None
        with self._budget_lock:
            self._read_timings()
            return self._timing.speed()

    def _row_layout(self, q):
        """Where a quant row's bytes can live (localcode.placement): exact once downloaded."""
        from localcode.hf_quants import local_name
        from localcode.placement import layout
        name = local_name(q.filename)
        try:
            path = self._installed_models().get(name)
        except Exception:  # noqa: BLE001 - no models folder yet: estimate from the listing
            path = None
        return layout(name, int(round(q.size_gb * 1e9)), tuple(int(b) for _, b in (getattr(q, "shards", ()) or ())), path)

    def _row_resident_gb(self, q) -> float:
        return self._row_layout(q).resident / 1e9

    def _row_loaded_gb(self, q, group=None, placed=None) -> float:
        """Memory the row takes once loaded: resident weights, image projector, and the drafter only
        when the plan loads it (it is left out of a split and of a GPU plan that fits only without it)."""
        placed = placed if placed is not None else self._row_plan(q, group)
        loaded = footprint_gb(self._row_resident_gb(q), group) - self._group_drafter_gb(group)  # weights + projector
        if placed.where == "gpu" and placed.drafter:
            loaded += self._row_drafter_gb(q, group)
        return loaded

    @staticmethod
    def _group_drafter_gb(group) -> float:
        return float(getattr(getattr(group, "drafter", None), "size_gb", 0.0) or 0.0)

    @staticmethod
    def _row_drafter_gb(q, group) -> float:
        """Size of the drafter file this quant comes with (0 when it drafts with its own head)."""
        from localcode.models_catalog import drafter_for
        shards = getattr(q, "shards", ()) or ()
        return float(getattr(drafter_for(group, q.filename, shards[0][0] if shards else None), "size_gb", 0.0) or 0.0)

    def _community_update(self, g, q) -> dict | None:
        """The re-upload of a downloaded community quant (hf_community.update_for), checked only when
        the user opens the model in /models. Never for catalog models (pinned and hash-checked)."""
        if not getattr(g, "community", False) or self.downloading(q.filename):
            return None
        from localcode import hf_community
        from localcode.hf_quants import local_name
        shards = getattr(q, "shards", ()) or ()
        files = [(local_name(p), p) for p, _ in shards] or [(q.filename, q.filename)]
        try:
            update = hf_community.update_for(g.hf_repo, files)
        except Exception as exc:  # noqa: BLE001 - a failed check only means no offer
            log(f"supervisor: update check failed ({type(exc).__name__})")
            return None
        if update is not None:
            self.__dict__.setdefault("_updates", {})[(g.key, q.filename)] = (update, [f for f, _ in files])
        return update

    def update_model(self, key: str, filename: str) -> dict:
        """User-confirmed: download the new copy of a re-uploaded community file (the GB the picker
        showed), verify it and swap it in. The installed copy keeps serving until then."""
        g = self._group(key)
        if g is None or not getattr(g, "community", False) or not _safe_filename(filename):
            return {"error": "No update for this model."}
        found = self.__dict__.get("_updates", {}).get((g.key, filename))
        if found is None:
            return {"error": "No update for this model. Open /models again to check."}
        if self.downloading():
            return {"error": f"{self.download.get('model')} is still downloading. Wait for it to finish, then update."}
        update, files = found
        alias = _alias(filename)
        self.download_cancel.clear()
        self.download = {"group": g.key, "filename": filename, "model": alias, "state": "downloading", "detail": "",
                         "pct": None, "size_gb": round(update["bytes"] / 1e9, 1)}

        def run():
            from localcode import hf_community

            def on_progress(msg: str) -> None:
                pct = None
                if "(" in msg and "%)" in msg:
                    try:
                        pct = int(msg.rsplit("(", 1)[1].split("%")[0])
                    except ValueError:
                        pct = None
                self.download = {**self.download, "detail": "update: " + msg, "pct": pct}
            try:
                hf_community.download_update(g.hf_repo, update, self.models_dir, files, on_progress, self.download_cancel)
                state, detail = "done", "updated"
                if alias == getattr(self, "current", None):
                    self._updated_alias = alias   # the server still runs the old copy: select() reloads it
                self.__dict__.get("_updates", {}).pop((g.key, filename), None)
            except Exception as exc:  # noqa: BLE001 - the installed copy stays as it was
                cancelled = self.download_cancel.is_set()
                if not cancelled:
                    log(f"supervisor: update of {alias} failed: {type(exc).__name__}: {exc}")
                state, detail = ("cancelled", "update cancelled") if cancelled else ("error", "Could not update the model. Try again.")
            self.download = {**self.download, "state": state, "detail": detail, "pct": None}
            self._model_file_cache = None
            log(f"supervisor: update of {alias} -> {state}")

        threading.Thread(target=run, daemon=True, name="model-update").start()
        return {"ok": True, "model": alias, "state": "downloading", "background": True}

    def _download_parts(self, g, filename: str, quant) -> "_CombinedProgress":
        """The files one download fetches, in order, with their sizes: the weights, the drafter when
        it comes with them, and the image projector when it is not on disk yet."""
        weights = float(getattr(quant, "size_gb", 0.0) or 0.0)
        try:
            from localcode.models_catalog import drafter_for
            shards = getattr(quant, "shards", ()) or ()
            drafter = drafter_for(g, filename, shards[0][0] if shards else None)
            draft = (float(getattr(drafter, "size_gb", 0.0) or 0.0) if drafter is not None
                     and installed_drafter_path(drafter) is None and self._drafter_fits(g, filename, drafter) else 0.0)
            vision = self._row_vision_gb(quant, g) if self._vision_missing(g, _alias(filename)) else 0.0
        except Exception:  # noqa: BLE001 - only the progress weighting depends on it
            draft, vision = 0.0, 0.0
        return _CombinedProgress({"": weights, "drafter: ": draft, "image support: ": vision})

    def _missing_drafter_gb(self, q, group) -> float:
        """Size, to one decimal, of the drafter an installed version would use but does not have (0 when none)."""
        try:
            if model := self._engine_draft(group, q.filename):   # it runs with this one instead of the catalog's
                return max(0.1, round(model.size_gb, 1))
            from localcode.models_catalog import drafter_for
            shards = getattr(q, "shards", ()) or ()
            drafter = drafter_for(group, q.filename, shards[0][0] if shards else None)
            if drafter is None or installed_drafter_path(drafter) is not None or not self._drafter_fits(group, q.filename, drafter):
                return 0.0
            return max(0.1, round(float(getattr(drafter, "size_gb", 0.0) or 0.0), 1))
        except Exception:  # noqa: BLE001 - only an offer in the picker depends on it
            return 0.0

    def _row_total_gb(self, q, group) -> float:
        """The figure the user agrees to: weights, the drafter and the image projector of this quant."""
        vision = float(getattr(group, "mmproj_size_gb", 0.0) or 0.0) if getattr(group, "mmproj_filename", None) else 0.0
        return (footprint_gb(float(q.size_gb), group) - self._group_drafter_gb(group) - vision
                + self._row_drafter_gb(q, group) + self._row_vision_gb(q, group))

    @staticmethod
    def _row_vision_gb(q, group, filename: str = "") -> float:
        """Size of the image projector this quant comes with: the group's, or for a community repo the
        one picked for this quant (hf_community.mmproj_for_quant)."""
        if not getattr(group, "mmproj_filename", None):
            return 0.0
        if getattr(group, "community", False) and getattr(group, "sidecars", ()):
            from localcode.hf_community import mmproj_for_quant
            shards = getattr(q, "shards", ()) or ()
            picked = mmproj_for_quant(group, shards[0][0] if shards else (getattr(q, "filename", "") or filename))
            return float(picked[2]) if picked else 0.0
        return float(getattr(group, "mmproj_size_gb", 0.0) or 0.0)

    def _row_plan(self, q, group=None, ram_gb=None, layout=None):
        """All on the GPU, partly on the CPU, or too big: the one verdict the badge, the star and
        the "max" marker share. The drafter and image projector come with the model."""
        from localcode.hf_quants import local_name
        from localcode.placement import plan
        draft = self._row_drafter_gb(q, group)
        vision = self._row_vision_gb(q, group)
        return plan(layout or self._row_layout(q), ram_gb or self.ram_gb, local_name(q.filename),
                    extras_gb=vision, drafter_gb=draft)

    def _row_needs_gb(self, q, group=None) -> int | None:
        """For a row too big for this Mac: the smallest Mac size it would run on (the same plan)."""
        from localcode.hf_quants import smallest_mac_gb
        layout = self._row_layout(q)

        def runs(ram: int) -> bool:
            placed = self._row_plan(q, group, ram, layout)
            return placed.where == "split" or placed.fit != "too_big"
        return smallest_mac_gb(runs, int(self.ram_gb or 0))

    def _drafter_fits(self, group, filename: str, drafter) -> bool:
        """Fetch a drafter sidecar only when the launch would use it: the model and the drafter
        together on the GPU (placement leaves the drafter out of split or streamed setups)."""
        if drafter is None:
            return False
        try:
            from localcode.placement import layout_for_file, plan
            layout = layout_for_file(self.models_dir / filename)
            if layout is None:
                return False
            quant = self._quant_for(group, filename) if getattr(group, "community", False) else None
            vision = self._row_vision_gb(quant, group, filename)
            placed = plan(layout, self.ram_gb, filename, extras_gb=vision, drafter_gb=drafter.size_gb)
            return placed.where == "gpu" and bool(placed.drafter)
        except Exception:  # noqa: BLE001 - a bad/incomplete header must never trigger a large sidecar download
            return False

    def _fits_gpu(self, q, group=None) -> bool:
        placed = self._row_plan(q, group)
        return placed.where == "gpu" and placed.fit == "fits"

    def _largest_fit_idx(self, rows, group=None) -> int | None:
        fitting = [i for i, q in enumerate(rows) if self._fits_gpu(q, group)]
        return max(fitting, key=lambda i: rows[i].size_gb) if fitting else None

    def _recommended_quant_idx(self, rows, name: str, group=None) -> int | None:
        """Star the largest quant that leaves headroom (max(8 GB, 20% of RAM) free)
        and is responsive enough. When none leaves that, fall back to the largest
        that fits; that row is shown as tight on memory."""
        if not rows:
            return None
        fitting = [i for i, q in enumerate(rows) if self._fits_gpu(q, group)]
        if not fitting:
            return None   # nothing fits the GPU: never star a size that runs partly on the CPU
        roomy = [i for i in fitting if comfortable(self._row_loaded_gb(rows[i], group), self.ram_gb, rows[i].filename)]
        pool = roomy or fitting
        speeds = {i: (estimate_decode_tok_s(rows[i].size_gb, name, self.bandwidth) or 0)
                  for i in pool}
        fastest = max(speeds.values()) or 0
        if fastest <= 0:
            return max(pool, key=lambda i: rows[i].size_gb)
        bar = fastest * MIN_SPEED_FRACTION
        responsive = [i for i in pool if speeds[i] >= bar]
        return max(responsive or pool, key=lambda i: rows[i].size_gb)

    # ---- select (download + switch), runs on its own thread ------------------
    def select(self, key: str, filename: str, *, force: bool = False, vision: bool = False,
               with_drafter: bool = False) -> dict:
        """Switch to ``filename`` of group ``key``, downloading it first when it is not on disk.

        ``force``: the user agreed that a reply in progress stops; the model server is stopped
        (as /server/stop with force does) and the new model loads. Without it an active request
        refuses the switch with ``force_required``.
        ``vision``: the user agreed to the image-support download the picker showed
        (``vision_download_gb``): a model already on disk whose projector is missing gets it
        before it loads. A model being downloaded always comes with its projector.
        ``with_drafter``: the user agreed to the drafter download the picker showed
        (``missing_drafter_gb``): it is fetched, with visible progress, before the model loads.
        Without it a model already on disk loads as it is and nothing extra is downloaded."""
        g = self._group(key)
        if g is None:
            return {"error": f"unknown group {key}"}
        if not _safe_filename(filename):
            return {"error": "invalid filename"}
        from localcode import local_models
        local = local_models.is_key(g.key)
        if local:
            # A file found on this Mac loads from where it is; nothing is downloaded for it.
            m = local_models.known(g.key)
            if m is None or m.filename != filename:
                return {"error": f"{filename} is not this model's file"}
            if m.unsupported:
                return {"error": m.unsupported}
        if not self.lock.acquire(blocking=False):
            return {"error": "a model switch is already in progress"}
        alias = _alias(filename)
        queued = False
        previous = None
        try:
            from localcode.hf_community import repo_for_file
            source = repo_for_file(filename)
            if getattr(g, "community", False):
                from localcode.models_catalog import CHOICES
                if any(c.filename == filename and c.hf_repo.lower() != g.hf_repo.lower() for c in CHOICES):
                    return {"error": f"{filename} conflicts with a catalog file. Choose a different file."}
            if source and source.lower() != g.hf_repo.lower() and (self.models_dir / filename).is_file():
                return {"error": f"{filename} already belongs to {source}. Choose a different file."}
            # Check liveness before disk/network access: the loaded file may
            # have moved, and reselecting it must never trigger a download.
            process = getattr(self, "proc", None)
            loaded = alias == getattr(self, "current", None) and process is not None and process.poll() is None and self.healthy()
            if loaded and not self._reload_wanted(g, filename, alias, vision=vision, with_drafter=with_drafter):
                if self.state["state"] != "ready":
                    self.state = {"state": "ready", "model": alias, "detail": "", "pct": None}
                return {"ok": True, "model": alias, "state": "ready", "already_loaded": True,
                        "detail": "Model already loaded"}
            existing = find_model(filename, self.models_dir)
            target = self.models_dir / filename
            quant = self._quant_for(g, filename) if is_shard(filename) else None
            if existing is not None and not target.is_file():
                self.models_dir.mkdir(parents=True, exist_ok=True)
                if is_shard(filename):
                    link_split(existing, self.models_dir)
                else:
                    if target.is_symlink():
                        target.unlink()  # a dangling link left by a moved or deleted model
                    target.symlink_to(existing.resolve())
            have = self._model_ready(filename, quant)
            if not have and local:
                return {"error": f"{filename} is no longer on this Mac. Open /models again to refresh the list."}
            if not have:
                listed = {q.filename for q in self._quant_rows(g)}
                if filename not in listed:
                    return {"error": f"{filename} is not a file of {g.hf_repo}"}
                if getattr(g, "community", False):
                    problem = self._check_community_file(g, filename)
                    if problem:
                        return {"error": problem}
                # Not on disk: download in the background; the loaded model keeps serving.
                return self._start_download(g, filename, alias)
            if self.downloading(filename):
                return {"error": f"{alias} is still downloading. It can be loaded when it finishes."}
            phase = self.progress().get("phase") if process is not None and process.poll() is None else "idle"
            if phase != "idle" and not force:
                return {"error": "A request is active or server activity cannot be verified. Cancel it or wait before switching models.",
                        "force_required": True, "phase": phase}
            previous = (dict(self.state), dict(self.active), self.cancel.is_set())
            self.cancel.clear()
            self.active = {"group": key, "filename": filename}
            self.state = {"state": "loading" if have else "downloading",
                          "model": alias, "detail": "", "pct": None}
            options = {name: True for name, on in (("force", force), ("vision", vision), ("with_drafter", with_drafter)) if on}
            threading.Thread(target=self._select_worker, args=(g, filename, alias), kwargs=options, daemon=True).start()
            queued = True
            return {"ok": True, "model": alias, "state": self.state["state"]}
        except Exception as exc:
            log(f"Could not begin model switch: {type(exc).__name__}")
            return {"error": "Could not begin the model switch. Check the model folder and retry."}
        finally:
            if not queued:
                if previous is not None:
                    self.state, self.active, was_cancelled = previous
                    if was_cancelled:
                        self.cancel.set()
                self.lock.release()

    def _reload_wanted(self, g, filename: str, alias: str, *, vision: bool, with_drafter: bool) -> bool:
        """The loaded model must load again: its file was updated, the engine was switched in /settings, or the
        user agreed to a drafter or image support it lacks. Never when its weights are not here: that would download them again."""
        switched = self._engine_switched()
        if getattr(self, "_updated_alias", None) != alias and not vision and not with_drafter and not switched:
            return False
        quant = self._quant_for(g, filename)
        if not self._model_ready(filename, quant if is_shard(filename) else None):
            return False
        if switched or getattr(self, "_updated_alias", None) == alias or (vision and self._vision_missing(g, alias)):
            return True
        if quant is None:
            from types import SimpleNamespace
            quant = SimpleNamespace(filename=filename, shards=())
        return with_drafter and self._missing_drafter_gb(quant, g) > 0

    def downloading(self, filename: str | None = None) -> bool:
        dl = getattr(self, "download", None)
        return bool(dl and dl.get("state") == "downloading" and (filename is None or dl.get("filename") == filename))

    def _check_community_file(self, g, filename: str) -> str | None:
        """Read the chosen file's header from Hugging Face before downloading it:
        the architecture must load here and every weight type needs a Metal kernel.
        Returns the reason to refuse, or None. Record provenance only once the download succeeds."""
        from localcode import hf_community
        quant = self._quant_for(g, filename)
        shards = getattr(quant, "shards", None) or ()
        # Listing sizes of single files are rounded, so only a shard's exact size bounds the header.
        repo_path, size = (shards[0][0], int(shards[0][1])) if shards else (filename, None)
        verdict = hf_community.check_file(g.hf_repo, g.revision, repo_path, size)
        if verdict.get("network"):
            return verdict["reason"]   # not a verdict on the model
        if not verdict["ok"]:
            return f"{g.display_name} cannot run here: {verdict['reason']}."
        if verdict["cpu_types"]:
            return (f"{g.display_name} {filename} would run partly on the CPU ({', '.join(verdict['cpu_types'])} "
                    "weights have no GPU kernel), which is much slower. Pick another size.")
        return None

    def _start_download(self, g, filename: str, alias: str, intent: dict | None = None) -> dict:
        if self.downloading():
            if self.downloading(filename):
                return {"ok": True, "model": alias, "state": "downloading", "background": True}
            return {"error": f"{self.download.get('model')} is still downloading. Cancel it in /models first, or wait for it to finish."}
        self.download_cancel.clear()
        self.download = {"group": g.key, "filename": filename, "model": alias, "state": "downloading", "detail": "", "pct": None}
        if intent is None:
            intent = self._new_intent(g, filename, alias)
        else:
            intent = {**intent, "paused": False, "error": ""}
        self._write_intent(intent)
        threading.Thread(target=self._download_worker, args=(g, filename, alias), daemon=True).start()
        return {"ok": True, "model": alias, "state": "downloading", "background": True}

    # ---- unfinished downloads: restart-safe and listed ------------------------
    def _new_intent(self, g, filename: str, alias: str) -> dict:
        """What the user asked to download, kept beside the partial until it is done."""
        from localcode.hf_quants import local_name
        try:
            quant = self._quant_for(g, filename)
        except Exception:  # noqa: BLE001 - the record is still useful without sizes
            quant = None
        shards = tuple(getattr(quant, "shards", None) or ())
        weights_gb = float(getattr(quant, "size_gb", 0.0) or 0.0)
        return {
            "key": g.key, "filename": filename, "model": alias,
            "display_name": getattr(g, "display_name", "") or alias,
            # As a live download does: it loads when done only if no model was loaded when it started.
            "load_when_done": not getattr(self, "current", None),
            "started_at": time.time(),
            "parts": [local_name(str(p)) for p, _ in shards] or [filename],
            "size_bytes": sum(int(n) for _, n in shards) or int(weights_gb * 1000 ** 3),
            "size_gb": round(footprint_gb(weights_gb, g), 1) if weights_gb else 0.0,
            "paused": False, "error": "",
        }

    def _intent_path(self, filename: str) -> Path:
        return self.models_dir / f"{filename}{INTENT_SUFFIX}"

    def _write_intent(self, intent: dict) -> None:
        path = self._intent_path(intent["filename"])
        try:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            if path.is_symlink():
                return
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                try:
                    tmp.write(json.dumps(intent).encode())
                    tmp.close()
                    os.replace(tmp.name, path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
        except OSError as exc:
            log(f"supervisor: could not record the download of {intent.get('filename')}: {exc}")

    def _update_intent(self, filename: str, **fields) -> None:
        intent = self._read_intent(self._intent_path(filename))
        if intent is not None:
            self._write_intent({**intent, **fields})

    def _drop_intent(self, filename: str) -> None:
        try:
            self._intent_path(filename).unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def _read_intent(path: Path) -> dict | None:
        try:
            if path.is_symlink():
                return None
            data = json.loads(path.read_text())
        except (OSError, ValueError, RecursionError):
            return None
        if not isinstance(data, dict) or not isinstance(data.get("key"), str) or not data["key"]:
            return None
        filename = data.get("filename")
        if not isinstance(filename, str) or not _safe_filename(filename) or path.name != filename + INTENT_SUFFIX:
            return None
        for field in ("started_at", "size_bytes", "size_gb"):
            value = data.get(field, 0)
            if type(value) not in (int, float) or not 0 <= value <= 2**63 - 1:
                return None
        if any(type(data.get(field, False)) is not bool for field in ("paused", "load_when_done")):
            return None
        # Removal can unlink finished shards. Only trust parts belonging to
        # the named split, even if another valid filename is in the record.
        parts = data.get("parts", [filename])
        if not isinstance(parts, list) or not parts or parts[0] != filename:
            return None
        if len(parts) > 1:
            first = parse_shard(filename)
            if not first or first[1:] != (1, len(parts)):
                return None
            for index, part in enumerate(parts, 1):
                if not isinstance(part, str) or parse_shard(part) != (first[0], index, len(parts)) or not _safe_filename(part):
                    return None
        data["parts"] = parts
        return data

    def _intents(self) -> list[dict]:
        try:
            paths = list(self.models_dir.glob(f"*{INTENT_SUFFIX}"))
        except OSError:
            return []
        found = [i for i in (self._read_intent(p) for p in paths) if i is not None]
        return sorted(found, key=lambda i: float(i.get("started_at") or 0))

    def _partial_dirs(self) -> list[Path]:
        """Where a download's partial can be: this supervisor's models folder and localcode's download folder."""
        dirs = [self.models_dir]
        try:
            from localcode.models_catalog import model_dir
            other = model_dir()
            if other not in dirs:
                dirs.append(other)
        except Exception:  # noqa: BLE001
            pass
        return dirs

    def _intent_bytes(self, intent: dict) -> tuple[int, bool]:
        """(bytes already on disk, every part finished) for an unfinished download."""
        done, complete = 0, True
        for name in intent["parts"]:
            got = 0
            for d in self._partial_dirs():
                f = d / name
                if f.is_file() and not (d / f"{name}.part").exists():
                    got = f.stat().st_size
                    break
            else:
                complete = False
                for d in self._partial_dirs():
                    got = max(got, bootstrap._download_done_bytes(d / name))
            done += got
        return done, complete

    def _disk_pct(self, intent: dict) -> int | None:
        total = int(intent.get("size_bytes") or 0)
        if total <= 0:
            return None
        return max(0, min(99, self._intent_bytes(intent)[0] * 100 // total))

    def unfinished_downloads(self) -> list[dict]:
        """Every download the user started that has not finished: running, waiting for the network, or paused
        (stopped by the user, or failed). The pickers list these at the top so a download is never lost."""
        dl = getattr(self, "download", None) if self.downloading() else None
        out = []
        for intent in self._intents():
            filename = intent["filename"]
            running = dl is not None and dl.get("filename") == filename
            if not running and self._intent_bytes(intent)[1]:
                continue   # finished (it is listed as on this Mac); its record goes when it next loads
            pct = dl.get("pct") if running and dl.get("pct") is not None else self._disk_pct(intent)
            size_gb = float((dl or {}).get("size_gb") or intent.get("size_gb") or 0.0) if running else float(intent.get("size_gb") or 0.0)
            offline = bool(running and dl.get("offline"))
            out.append({
                "key": intent["key"], "filename": filename, "model": intent.get("model") or _alias(filename),
                "display_name": intent.get("display_name") or _alias(filename),
                "state": "downloading" if running and not offline else "paused",
                "running": running, "offline": offline,
                "pct": pct, "size_gb": round(size_gb, 1) if size_gb else None,
                "left_gb": round(size_gb * (100 - pct) / 100, 1) if size_gb and pct is not None else None,
                "eta_s": dl.get("eta_s") if running else None,
                "detail": OFFLINE_DETAIL if offline else ("" if running else str(intent.get("error") or "")),
            })
        return out

    def resume_interrupted(self) -> dict | None:
        """At start (and after each download finishes): continue the oldest download the user asked for that a restart
        or a lost connection interrupted. Never starts a download the user did not ask for, nor one they stopped."""
        if self.downloading() or self._closing.is_set():
            return None
        for intent in self._intents():
            if intent.get("paused"):
                continue
            if self._intent_bytes(intent)[1]:
                self._drop_intent(intent["filename"])   # it finished before the restart
                continue
            filename, alias = intent["filename"], intent.get("model") or _alias(intent["filename"])
            log(f"supervisor: resuming the interrupted download of {alias}")
            self.download_cancel.clear()
            self.download = {"group": intent["key"], "filename": filename, "model": alias, "state": "downloading",
                             "detail": "Resuming", "pct": self._disk_pct(intent),
                             "size_gb": intent.get("size_gb") or None, "resumed": True}
            started = dict(self.download)  # the worker may publish progress before start() returns
            threading.Thread(target=self._resume_worker, args=(intent,), daemon=True).start()
            return started
        return None

    def _wait_online(self) -> bool:
        """Wait for the network to come back. False when the download was stopped meanwhile."""
        self.download = {**self.download, "offline": True, "detail": OFFLINE_DETAIL, "eta_s": None}
        while not self.download_cancel.wait(OFFLINE_RETRY_S):
            if _online():
                self.download = {**self.download, "offline": False, "detail": "Resuming"}
                return True
        return False

    def _resume_worker(self, intent: dict) -> None:
        filename, alias = intent["filename"], intent.get("model") or _alias(intent["filename"])
        while True:
            try:
                g = self._group(intent["key"])
            except Exception:  # noqa: BLE001 - offline lookups of a Hugging Face repo
                g = None
            if g is not None:
                break
            if not _online():
                if not self._wait_online():
                    self.download = {**self.download, "state": "cancelled", "detail": "download cancelled", "pct": None}
                    return
                continue
            msg = f"{intent.get('display_name') or alias} is no longer available on Hugging Face."
            self._update_intent(filename, paused=True, error=msg)
            self.download = {**self.download, "state": "error", "detail": msg, "pct": None, "eta_s": None}
            return
        self._download_worker(g, filename, alias)

    def remove_download(self, filename: str) -> dict:
        """Delete an unfinished download: its partial files and its record (the user tapped Remove)."""
        if not _safe_filename(filename):
            return {"error": "invalid filename"}
        intent = self._read_intent(self._intent_path(filename))
        if self.downloading(filename):
            self.download_cancel.set()
            end = time.monotonic() + 10
            while self.downloading(filename) and time.monotonic() < end:
                time.sleep(0.05)
            if self.downloading(filename):
                return {"error": "Download is still stopping. Try removing it again shortly."}
        parts = intent["parts"] if intent else [filename]
        unfinished = bool(intent) and not self._intent_bytes(intent)[1]
        for name in parts:
            for d in self._partial_dirs():
                for suffix in (".part", ".resume.json", ".resume.tmp", ".download.lock"):
                    try:
                        (d / f"{name}{suffix}").unlink(missing_ok=True)
                    except OSError:
                        pass
                # A finished shard of a split that never completed is of no use without the rest.
                if len(parts) > 1 and unfinished:
                    f = d / name
                    if f.is_file() and not f.is_symlink() and _alias(name) != getattr(self, "current", None):
                        try:
                            f.unlink()
                        except OSError:
                            pass
        self._drop_intent(filename)
        self._model_file_cache = None
        if getattr(self, "download", None) and self.download.get("filename") == filename and not self.downloading():
            self.download = None
        return {"ok": True, "removed": filename}

    def _download_worker(self, g, filename: str, alias: str) -> None:
        """Fetch the model (and the drafter that ships with it) without touching the loaded one."""
        # Time left comes from this download's own measured speed (never a separate speed
        # test): first seen percentage and time, then the rate since. A resumed download
        # starts above 0 %, so the rate counts only what this run fetched.
        first: dict = {}
        combined = {"p": _CombinedProgress({"": 1.0})}

        def progress(prefix: str):
            def on_progress(msg: str) -> None:
                pct = combined["p"].pct(prefix, _msg_pct(msg))
                eta = None
                if pct is not None:
                    now = time.monotonic()
                    first.setdefault("t", now); first.setdefault("pct", pct)
                    done, spent = pct - first["pct"], now - first["t"]
                    if done >= 1 and spent >= 5:
                        eta = int(spent * (100 - pct) / done)
                size = self.download.get("size_gb")
                left = round(float(size) * (100 - pct) / 100, 1) if size and pct is not None else None
                self.download = {**self.download, "detail": prefix + msg, "pct": pct, "eta_s": eta, "left_gb": left,
                                 "offline": False}
            return on_progress

        def finish(state: str, detail: str) -> None:
            self.download = {**self.download, "state": state, "detail": detail, "pct": None, "eta_s": None,
                             "left_gb": None, "offline": False}
            self._model_file_cache = None
            log(f"supervisor: download of {alias} -> {state}")

        def fetch(run):
            """One download step, retried while the Mac is offline. (ok, result), or None when stopped."""
            tries = 0
            while True:
                try:
                    ok, res = run()
                except Exception as exc:  # noqa: BLE001 - a lookup that needs the network
                    if _online():
                        raise
                    ok, res = False, f"Network error: {exc}"
                if self.download_cancel.is_set():
                    return None
                if ok:
                    return ok, res
                if not _online():
                    if not self._wait_online():
                        return None
                    continue
                if _network_failure(str(res)) and tries < NETWORK_RETRIES:
                    tries += 1
                    if self.download_cancel.wait(OFFLINE_RETRY_S):
                        return None
                    continue
                return ok, res

        intent = self._read_intent(self._intent_path(filename)) or {}
        try:
            got_quant = fetch(lambda: (True, self._quant_for(g, filename)))
            if got_quant is None:
                return finish("cancelled", "download cancelled")
            quant = got_quant[1]
            if quant is not None:
                self.download = {**self.download, "size_gb": round(self._row_total_gb(quant, g), 1)}
                combined["p"] = self._download_parts(g, filename, quant)
            choice = choice_for_quant(g, filename, quant.size_gb if quant else 0.0, getattr(quant, "shards", ()),
                                      getattr(quant, "sha256", "") or None)
            result = fetch(lambda: bootstrap.download_model(choice, on_progress=progress(""), cancel_event=self.download_cancel))
            if result is None or self.download_cancel.is_set():
                return finish("cancelled", "download cancelled")
            ok, res = result
            if not ok:
                self._update_intent(filename, paused=True, error=str(res))
                return finish("error", str(res))
            if getattr(g, "community", False):
                from localcode import hf_community
                hf_community.remember(g, filename)
            got = Path(res)
            if got.parent != self.models_dir and not (self.models_dir / filename).exists():
                # download_model saved under localcode's model_dir(); link it here.
                if is_shard(filename):
                    link_split(got, self.models_dir)
                else:
                    _link_into(got, self.models_dir / filename)
            # The weights are complete: nothing is left to resume after a restart.
            self._drop_intent(filename)
            failed: list[str] = []
            # The drafter that ships with this model (its size was part of the figure the
            # user picked). Missing it is not fatal: the model runs without speculation.
            from localcode.models_catalog import drafter_for
            files = self._repo_files(g, filename)
            drafter = drafter_for(g, filename, files[0][0] if files else None)
            if (drafter is not None and self._drafter_fits(g, filename, drafter)
                    and installed_drafter_path(drafter) is None):
                ok, res = bootstrap.download_drafter(choice_for_quant(g, filename, 0.0, files), on_progress=progress("drafter: "),
                                                     cancel_event=self.download_cancel)
                if self.download_cancel.is_set():
                    return finish("cancelled", "download cancelled")
                if not ok:
                    log(f"supervisor: drafter download failed for {alias}: {res}")
                    failed.append(f"The drafter could not be downloaded: {_plain_reason(res)}.")
                else:
                    self._drop_retired_sidecars()
            problem = self._fetch_vision(g, filename, progress("image support: "), self.download_cancel)
            if problem:
                failed.append(f"Image support could not be downloaded: {problem}.")
            if self.download_cancel.is_set():
                return finish("cancelled", "download cancelled")
            finish("done", " ".join(["Downloaded.", *failed]) if failed else "downloaded")
            # Loaded when done only if that was the request: nothing was loaded when it started (first run),
            # and nothing has been loaded since.
            want = intent.get("load_when_done", True)
            if want and not self.current and self.state["state"] in ("idle", "stopped", "error") and not self._closing.is_set():
                res = self.select(g.key, filename)
                if res.get("error"):
                    log(f"supervisor: could not load {alias} after its download: {res['error']}")
            elif not self._closing.is_set():
                self.resume_interrupted()
        except Exception as e:  # noqa: BLE001
            import traceback
            log(traceback.format_exc())
            self._update_intent(filename, paused=True, error=str(e))
            finish("error", str(e))

    def _select_worker(self, g, filename: str, alias: str, *, force: bool = False, vision: bool = False,
                       with_drafter: bool = False) -> None:
        previous_process = getattr(self, "proc", None)
        previous_alias = self.current if previous_process is not None and previous_process.poll() is None else None
        load_started = False
        missing: list[str] = []   # what could not be downloaded; the model runs without it, and says so
        combined = _CombinedProgress({"": 1.0})
        try:
            quant = self._quant_for(g, filename) if is_shard(filename) else None
            download_requested = not self._model_ready(filename, quant)
            if download_requested:
                if quant is None:
                    quant = self._quant_for(g, filename)
                size = quant.size_gb if quant else 0.0
                choice = choice_for_quant(g, filename, size, getattr(quant, "shards", ()),
                                          getattr(quant, "sha256", "") or None)
                if quant is not None:
                    combined = self._download_parts(g, filename, quant)

                def on_progress(msg: str) -> None:
                    self.state = {"state": "downloading", "model": alias, "detail": msg, "pct": combined.pct("", _msg_pct(msg))}

                ok, res = bootstrap.download_model(choice, on_progress=on_progress, cancel_event=self.cancel)
                if self.cancel.is_set():
                    self._operation_cancelled(previous_process)
                    return
                if not ok:
                    self._operation_failed(alias, res, previous_process)
                    return
                if getattr(g, "community", False):
                    from localcode import hf_community
                    hf_community.remember(g, filename)
                got = Path(res)
                if got.parent != self.models_dir and not (self.models_dir / filename).exists():
                    # download_model saved under localcode's model_dir(); link it here.
                    if is_shard(filename):
                        link_split(got, self.models_dir)
                    else:
                        _link_into(got, self.models_dir / filename)
            # The drafter that ships with this model (its size was part of the
            # figure the user picked). Missing it is not fatal: the model runs
            # without speculation. Opening existing weights alone never downloads it.
            from localcode.models_catalog import drafter_for
            files = self._repo_files(g, filename)
            drafter = drafter_for(g, filename, files[0][0] if files else None)
            own = self._engine_draft(g, filename) if with_drafter and not download_requested else None
            if own or (drafter is not None and self._drafter_fits(g, filename, drafter)
                       and (download_requested or with_drafter)
                       and installed_drafter_path(drafter) is None):
                def on_draft_progress(msg: str) -> None:
                    self.state = {"state": "downloading", "model": alias, "detail": f"drafter: {msg}",
                                  "pct": combined.pct("drafter: ", _msg_pct(msg))}
                if own:
                    from localcode import engine
                    ok, res = engine.download_draft(Path(self.models_dir), own, on_draft_progress, self.cancel)
                else:
                    ok, res = bootstrap.download_drafter(choice_for_quant(g, filename, 0.0, files), on_progress=on_draft_progress, cancel_event=self.cancel)
                if self.cancel.is_set():
                    self._operation_cancelled(previous_process)
                    return
                if not ok:
                    log(f"supervisor: drafter download failed for {alias}: {res}")
                    if alias == previous_alias and getattr(self, "_updated_alias", None) != alias and not vision:
                        # Loaded already, and nothing new to load it with.
                        self._operation_failed(alias, f"The drafter could not be downloaded: {_plain_reason(res)}.", previous_process)
                        return
                    missing.append(f"The drafter could not be downloaded: {_plain_reason(res)}.")
                else:
                    self._drop_retired_sidecars()
            if download_requested or (vision and self._vision_missing(g, alias)):
                def on_vision_progress(msg: str) -> None:
                    self.state = {"state": "downloading", "model": alias, "detail": f"image support: {msg}",
                                  "pct": combined.pct("image support: ", _msg_pct(msg))}
                problem = self._fetch_vision(g, filename, on_vision_progress, self.cancel)
                if self.cancel.is_set():
                    self._operation_cancelled(previous_process)
                    return
                if problem and vision and not download_requested:
                    # The user asked for image support on a model already here: say it failed, do not load as if it worked.
                    self._operation_failed(alias, f"Could not add image support: {problem}.", previous_process)
                    return
                if problem:
                    missing.append(f"Image support could not be downloaded: {problem}.")
            # Downloads may take minutes; another client can start a request
            # before the switch gets here. Never terminate that active reply.
            process = getattr(self, "proc", None)
            # With force the user agreed the reply stops: start() stops the old server (SIGTERM, then waits).
            if not force and process is not None and process.poll() is None and self.progress().get("phase") != "idle":
                self._operation_failed(alias, "Model files are ready, but another request is active. Retry the selection when it finishes.", process)
                return
            self.state = {"state": "loading", "model": alias, "detail": "loading model…", "pct": None}
            load_started = True
            if self.start(alias):
                self.state = {"state": "ready", "model": alias, "detail": " ".join(missing), "pct": None}
            else:
                detail = getattr(self, "load_failure", "") or "The model could not load. Try again, or pick another model or a smaller version."
                if getattr(self, "proc", None) is not previous_process:
                    self.stop()
                self._reload_previous(previous_alias, alias, detail)
        except Exception as e:  # noqa: BLE001
            import traceback
            log(traceback.format_exc())
            if load_started and getattr(self, "proc", None) is not previous_process:
                self.stop()
                self._reload_previous(previous_alias, alias, str(e))
            else:
                self._operation_failed(alias, str(e), previous_process)
        finally:
            self.active = {}
            log(f"supervisor: switch to {alias} -> {self.state['state']}")
            self.lock.release()

    def _reload_previous(self, previous: str | None, alias: str, detail: str) -> None:
        """After a switch to ``alias`` failed: load the model that was running before, once."""
        process = getattr(self, "proc", None)
        if process is not None:   # nothing was stopped
            return self._operation_failed(alias, detail, process)
        closing = getattr(self, "_closing", None)
        self.cancel.clear()   # cancelling this load asks for the model that was there before
        if previous and previous != alias and not (closing and closing.is_set()):
            self.state = {"state": "loading", "model": previous, "detail": "loading the previous model again…", "pct": None}
            try:
                if self.start(previous):
                    return self._operation_failed(alias, f"{detail} The previous model is loaded again.", self.proc)
            except Exception as exc:  # noqa: BLE001 - the first failure is the one to report
                log(f"supervisor: could not load {previous} again: {type(exc).__name__}")
            self.stop()
        self.state = {"state": "error", "model": alias, "detail": detail, "pct": None}

    def _vision_missing(self, g, alias: str, path: Path | None = None) -> bool:
        """The group ships image support whose projector is not on disk for this model (it can be downloaded)."""
        from localcode import local_models
        if not getattr(g, "mmproj_filename", None) or not getattr(g, "hf_repo", "") or local_models.is_key(g.key):
            return False
        from localcode.ui.server_cmd import mmproj_for
        try:
            return mmproj_for(str(path or self._model_path(alias))) is None
        except Exception:  # noqa: BLE001
            return False

    def vision(self) -> bool:
        if not self.current:
            return False
        from localcode.ui.server_cmd import mmproj_for
        return mmproj_for(str(self._model_path(self.current))) is not None

    # ---- voice: push-to-talk STT + read-aloud, all local ---------------------
    voice_proc: subprocess.Popen | None = None
    voice_recorder = ""  # "portaudio" (bundled) or "ffmpeg" (fallback) while recording
    voice_wav = HERE / "voice.wav"
    voice_detail = ""
    voice_setup_lock = threading.Lock()
    voice_live = False          # the running recorder is the live-dictation worker
    voice_partial_text = ""     # what it has heard so far
    voice_final: dict | None = None
    voice_final_ready = threading.Event()

    @staticmethod
    def _voice_venv() -> Path:
        return HERE / "voice-venv"

    def _voice_python(self) -> Path | None:
        py = self._voice_venv() / "bin" / "python"
        if not py.exists():
            return None
        try:
            subprocess.run([str(py), "-c", "from pywhispercpp.model import Model; import numpy"], check=True, capture_output=True, timeout=60)
            return py
        except Exception:  # noqa: BLE001
            return None

    def _voice_recorder_ok(self) -> bool:
        """The bundled (PortAudio) recorder is installed in the venv. ffmpeg is only a
        fallback at record time, never a reason to skip installing this."""
        py = self._voice_venv() / "bin" / "python"
        if not py.exists():
            return False
        try:
            subprocess.run([str(py), "-c", "import sounddevice"], check=True, capture_output=True, timeout=30)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _voice_model_ready(self) -> bool:
        from localcode.voice import VoiceState, stt_model_ready
        return stt_model_ready(VoiceState())

    def voice_status(self) -> dict:
        from localcode.voice import DEFAULT_STT_MODEL_SIZE_MB
        runtime_ok = self._voice_python() is not None and self._voice_recorder_ok()
        model_ok = self._voice_model_ready()
        return {"ready": runtime_ok and model_ok,
                "setup_needed": not (runtime_ok and model_ok),
                "needs": {"runtime_mb": 0 if runtime_ok else 60, "model_mb": 0 if model_ok else int(DEFAULT_STT_MODEL_SIZE_MB)},
                "recording": self.voice_proc is not None and self.voice_proc.poll() is None,
                "recorder": self.voice_recorder,
                "detail": self.voice_detail}

    def voice_setup(self) -> tuple[bool, str]:
        """One-time: whisper.cpp wheel into a private venv + the STT model. User-triggered (/voice)."""
        with self.voice_setup_lock:
            if self._voice_python() is None or not self._voice_recorder_ok():
                self.voice_detail = "installing whisper.cpp + microphone recorder into the voice runtime…"
                venv = self._voice_venv()
                try:
                    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, capture_output=True, timeout=300)
                    subprocess.run([str(venv / "bin" / "pip"), "install", "-q",
                                    "pywhispercpp>=1.2.0", "sounddevice>=0.4.6", "numpy>=1.26.0"], check=True, capture_output=True, timeout=900)
                except Exception as e:  # noqa: BLE001
                    from localcode.support_report import redact
                    said = (getattr(e, "stderr", None) or b"").decode("utf-8", "replace").strip().splitlines()
                    log(f"supervisor: voice setup failed: {type(e).__name__}: {redact(' | '.join(said[-5:]))}")
                    reason = redact(said[-1]).removeprefix("ERROR: ") if said else (
                        "it took too long" if isinstance(e, subprocess.TimeoutExpired) else "Python could not run it")
                    self.voice_detail = f"Could not install the voice parts: {reason}"
                    return False, self.voice_detail
            if not self._voice_model_ready():
                from localcode.voice import VoiceState, ensure_stt_model
                def prog(m: str) -> None:
                    self.voice_detail = f"downloading speech model: {m}"
                ok, msg = ensure_stt_model(VoiceState(), on_progress=prog)
                if not ok:
                    self.voice_detail = f"speech model download failed: {msg}"
                    return False, self.voice_detail
            self.voice_detail = ""
            return True, "ready"

    @staticmethod
    def _mic_device() -> str:
        """ffmpeg avfoundation audio device index: the built-in mic, else 0."""
        try:
            out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                                 capture_output=True, text=True, timeout=15, check=False).stderr
            audio = out.split("audio devices:", 1)[1] if "audio devices:" in out else ""
            for line in audio.splitlines():
                if "[" in line and "]" in line and ("MacBook" in line or "Built-in" in line):
                    return line.rsplit("[", 1)[1].split("]")[0]
        except Exception:  # noqa: BLE001, S110
            pass
        return "0"

    def voice_start(self) -> dict:
        if self.voice_proc is not None and self.voice_proc.poll() is None:
            return {"error": "already recording"}
        py = self._voice_python()
        if py is None or not self._voice_model_ready():
            return {"error": "setup_needed"}
        self.voice_wav.unlink(missing_ok=True)
        try:
            subprocess.run([str(py), "-c", "import sounddevice"], check=True, capture_output=True, timeout=30)
            return self._voice_start_live(py)
        except Exception:  # noqa: BLE001
            if not shutil.which("ffmpeg"):
                return {"error": "no recorder available: run /voice setup again (installs the PortAudio recorder) or brew install ffmpeg"}
            self.voice_recorder = "ffmpeg"
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-i", f":{self._mic_device()}",
                   "-ac", "1", "-ar", "16000", "-y", str(self.voice_wav)]
        self.voice_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        time.sleep(0.8)
        if self.voice_proc.poll() is not None:
            err = (self.voice_proc.stderr.read() if self.voice_proc.stderr else b"").decode(errors="replace").strip()
            self.voice_proc = None
            return {"error": f"could not open the microphone: {err or 'unknown error'} (grant microphone access to your terminal in System Settings → Privacy)"}
        return {"ok": True}

    def _voice_start_live(self, py: Path) -> dict:
        """Live dictation (localcode/voice_live.py): one worker records and
        transcribes as you speak, and yields the GPU to the coding model."""
        from localcode.voice import DEFAULT_STT_MODEL_DIR, DEFAULT_STT_MODEL_NAME, VoiceState
        model = VoiceState().stt_model_path or (DEFAULT_STT_MODEL_DIR / DEFAULT_STT_MODEL_NAME)
        worker = Path(localcode.__file__).resolve().parent / "voice_live.py"
        env = {**os.environ, "LOCALCODE_CONTROL_URL": f"http://127.0.0.1:{self.control_port}", "LOCALCODE_CONTROL_TOKEN": self.control_token}
        self.voice_recorder, self.voice_live, self.voice_partial_text, self.voice_final = "portaudio", True, "", None
        self.voice_final_ready = threading.Event()
        opened, done = threading.Event(), self.voice_final_ready
        proc = subprocess.Popen([str(py), str(worker), str(model)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, text=True)
        self.voice_proc = proc

        def read() -> None:
            final: dict = {"error": "the voice worker stopped without a transcript"}
            for line in proc.stdout:  # type: ignore[union-attr]
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                kind = msg.get("type")
                if kind == "recording":
                    opened.set()
                elif kind == "partial" and self.voice_proc is proc:
                    self.voice_partial_text = str(msg.get("text", ""))
                elif kind == "final":
                    final = {"ok": True, "text": str(msg.get("text", ""))}
                elif kind == "error":
                    final = {"error": str(msg.get("message", "voice worker failed"))}
            if self.voice_proc is proc or self.voice_final is None:
                self.voice_final = final
            opened.set(); done.set()

        threading.Thread(target=read, daemon=True).start()
        confirmed = opened.wait(timeout=VOICE_OPEN_WAIT_S)
        if confirmed and proc.poll() is None:
            return {"ok": True, "live": True}
        if proc.poll() is None:
            # No "recording" message: the microphone never opened. Do not claim to record.
            proc.kill()
            self.voice_proc, self.voice_live = None, False
            return {"error": "could not open the microphone: it did not start within 8 seconds "
                             "(grant microphone access to your terminal in System Settings → Privacy)"}
        if proc.poll() is not None:
            self.voice_proc, self.voice_live = None, False
            err = (self.voice_final or {}).get("error") or "unknown error"
            return {"error": f"could not open the microphone: {err} (grant microphone access to your terminal in System Settings → Privacy)"}
        return {"ok": True, "live": True}

    def voice_partial(self) -> dict:
        recording = self.voice_proc is not None and self.voice_proc.poll() is None
        return {"recording": recording, "live": self.voice_live, "text": self.voice_partial_text if self.voice_live else ""}

    def _voice_stop_live(self, p: subprocess.Popen) -> dict:
        done = self.voice_final_ready
        try:
            p.stdin.close()  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            p.terminate()
        if not done.wait(timeout=120):
            p.kill()
        self.voice_proc, self.voice_live = None, False
        out = self.voice_final or {"error": "transcription timed out"}
        if "error" in out:
            return {"error": f"transcription failed: {out['error']}"}
        return {"ok": True, "text": out.get("text", "").strip()}

    def voice_stop(self) -> dict:
        p = self.voice_proc
        if p is not None and self.voice_live:
            return self._voice_stop_live(p)      # also when the worker already ended: its transcript is kept
        if p is None or p.poll() is not None:
            return {"error": "not recording"}
        try:
            p.stdin.write(b"q"); p.stdin.flush(); p.stdin.close()  # ffmpeg: 'q' quits; recorder: stdin EOF stops
        except Exception:  # noqa: BLE001
            p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
        self.voice_proc = None
        if not self.voice_wav.exists() or self.voice_wav.stat().st_size < 1000:
            return {"error": "no audio captured"}
        return self.voice_transcribe(self.voice_wav)

    def voice_transcribe(self, wav: Path) -> dict:
        if self._voice_python() is None or not self._voice_model_ready():
            return {"error": "setup_needed"}
        py = self._voice_python()
        script = (
            "import sys, json\n"
            f"sys.path.insert(0, {str(Path(localcode.__file__).resolve().parent.parent)!r})\n"
            "from pathlib import Path\n"
            "from localcode.voice import VoiceState, transcribe\n"
            f"ok, text = transcribe(VoiceState(), Path({str(wav)!r}))\n"
            "print(json.dumps({'ok': ok, 'text': text}))\n"
        )
        try:
            r = subprocess.run([str(py), "-c", script], capture_output=True, text=True, timeout=300, check=False)
            line = [l for l in r.stdout.splitlines() if l.startswith("{")][-1]
            out = json.loads(line)
        except Exception as e:  # noqa: BLE001
            return {"error": f"transcription failed: {e}"}
        if not out.get("ok"):
            return {"error": out.get("text") or "transcription failed"}
        # whisper labels non-speech ("[wind blowing]", "(music)", "[BLANK_AUDIO]"); drop them
        return {"ok": True, "text": strip_non_speech_captions(out.get("text", ""))}

    def voice_speak(self, text: str) -> dict:
        with self.speech_lock:
            if self.speech_proc and self.speech_proc.poll() is None:
                self.speech_proc.terminate()
                try:
                    self.speech_proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.speech_proc.kill()
                    self.speech_proc.wait()
                self.speech_proc = None
                return {"ok": True, "speaking": False}
            return self._voice_speak(text)

    def _voice_speak(self, text: str) -> dict:
        text = (text or "").strip()
        if not text:
            return {"error": "nothing to say"}
        if not shutil.which("say"):
            return {"error": "macOS `say` not available"}
        try:
            muted = subprocess.run(["osascript", "-e", "output muted of (get volume settings)"],
                                   capture_output=True, text=True, timeout=2, check=False)
            if muted.returncode == 0 and muted.stdout.strip() == "true":
                return {"error": "Sound output is muted. Unmute your Mac, then run /speak again."}
        except (OSError, subprocess.TimeoutExpired):
            pass
        self.speech_proc = subprocess.Popen(["say", "--", text[:4000]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"ok": True, "speaking": True}

    def cancel_download(self, filename: str | None = None, remove: bool = False, load: bool = False) -> dict:
        if remove:
            return self.remove_download(filename or "")
        if load:
            # A model loading into memory, which a download may be running beside.
            if self.state["state"] != "loading":
                return {"error": "no model is loading"}
            self.cancel.set()
            return {"ok": True}
        if self.downloading():
            # Stopped by the user: what is downloaded is kept and listed as paused, but it never resumes by itself.
            self._update_intent(self.download.get("filename", ""), paused=True, error="")
            self.download_cancel.set()
            return {"ok": True}
        if self.state["state"] not in ("downloading", "loading"):
            return {"error": "no download in progress"}
        self.cancel.set()
        return {"ok": True}

    def models_dir_info(self) -> dict:
        try:
            # The same figure the download's own space check uses, so the two never disagree.
            from localcode import disk_space
            free = round(disk_space.free_bytes(self.models_dir) / 1e9, 1)
        except OSError:
            free = None
        return {"path": str(self.models_dir), "free_gb": free}

    def set_models_dir(self, raw: str) -> dict:
        if self.state["state"] in ("downloading", "loading") or self.downloading():
            return {"error": "wait for the current download/switch to finish"}
        path = Path(os.path.expanduser(raw.strip())).resolve()
        try:
            path.mkdir(parents=True, exist_ok=True)
            # A uniquely named probe, so an existing file is never touched.
            fd, probe = tempfile.mkstemp(prefix=".localcode-write-test-", dir=path)
            os.close(fd)
            Path(probe).unlink()
        except OSError as e:
            return {"error": f"cannot use {path}: {e}"}
        # localcode's own download path reads model_dir() -> config runtime.model_dir /
        # LOCALCODE_MODEL_DIR, so persist it where every front end will see it.
        # Save first: a folder that would revert on restart is not reported as set.
        try:
            from localcode.config import load_config, save_config
            cfg = load_config(); cfg.runtime.model_dir = str(path); save_config(cfg)
        except Exception as e:  # noqa: BLE001
            log(f"supervisor: could not persist model_dir: {e}")
            return {"error": f"could not save the models folder setting: {e}"}
        self.models_dir = path
        os.environ["LOCALCODE_MODEL_DIR"] = str(path)
        return dict(self.models_dir_info(), ok=True)


_CAPTION_WORDS = (
    "music", "applause", "laughter", "laughs", "laughing", "silence", "blank_audio", "blank audio",
    "noise", "wind", "wind blowing", "coughs", "coughing", "sighs", "sniffs", "breathing", "inaudible",
    "static", "clicking", "typing", "keyboard", "birds chirping", "background noise", "music playing",
    "no audio", "speaking foreign language", "foreign language",
)


def strip_non_speech_captions(text: str) -> str:
    """Drop whisper's non-speech labels ("[BLANK_AUDIO]", "(music)", "[wind blowing]")
    and nothing else: dictated code such as items[0] or reset() stays intact."""
    import re
    def caption(m: "re.Match[str]") -> str:
        inner = re.sub(r"[\s_*]+", " ", m.group(2)).strip().lower()
        return " " if inner in _CAPTION_WORDS else m.group(0)
    cleaned = re.sub(r"(?<![\w\])])\s*([\[(])([^\])]{0,40})[\])](?!\w)", caption, text)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _link_into(src: Path, dst: Path) -> None:
    """Symlink ``src`` at ``dst`` unless something real is already there. A dangling
    link (its model moved or deleted) is replaced: ``exists()`` is False for one, yet
    os.symlink over it raises FileExistsError."""
    if os.path.lexists(dst):
        if not dst.is_symlink() or dst.exists():
            return
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src, dst)


LOAD_STALL_S = 120.0          # give up after this long with no sign of load progress
LOAD_CAP_BASE_S = 600.0       # hard cap: this, plus LOAD_CAP_S_PER_GB per GB of weights
LOAD_CAP_S_PER_GB = 20.0


def _size_bytes(gguf: Path) -> int:
    try:
        return total_bytes(gguf)
    except OSError:
        return 0


class LoadWatch:
    """Is a llama-server load still getting somewhere? Progress is the server log
    growing or /health answering "loading model" (503). Stalled after
    LOAD_STALL_S without either, or past a hard cap scaled from the file size."""

    def __init__(self, port: int, log_file, size_bytes: int, *, clock=time.monotonic,
                 stall_s: float | None = None) -> None:
        self.port, self.log_file, self.clock = port, log_file, clock
        self.stall_s = LOAD_STALL_S if stall_s is None else stall_s
        self.cap_s = LOAD_CAP_BASE_S + LOAD_CAP_S_PER_GB * max(size_bytes, 0) / 1e9
        self.started = self.last = clock()
        self.log_size = self._log_size()

    def _log_size(self) -> int:
        try:
            return os.fstat(self.log_file.fileno()).st_size
        except (OSError, AttributeError, ValueError):
            return -1

    def progressing(self) -> bool:
        now = self.clock()
        size = self._log_size()
        if size != self.log_size:
            self.log_size, self.last = size, now
        elif now - self.last >= 2.0:
            # The log goes quiet while weights stream in; ask the server itself.
            from localcode.ui.http import health_phase
            if health_phase(self.port) == "loading":
                self.last = now
        return now - self.started < self.cap_s and now - self.last < self.stall_s


from localcode.ui.control_queue import pid_alive as _pid_alive  # noqa: E402


class WindowLeases:
    """The LocalCode windows using this supervisor's model.

    The launcher that started the supervisor holds the first lease; every
    window that attaches later takes its own. The model is stopped only when
    the last lease is released or its process is gone, so closing one window
    never takes the model away from another one still open.
    """

    def __init__(self, owner_pid: int = 0, *, alive=_pid_alive) -> None:
        self._lock = threading.Lock()
        self._alive = alive
        self._pids: set[int] = {owner_pid} if owner_pid > 0 else set()
        self.closing = False

    def _prune(self) -> None:
        self._pids = {pid for pid in self._pids if self._alive(pid)}

    def attach(self, pid: int) -> bool:
        with self._lock:
            if self.closing or pid <= 0:
                return False
            self._pids.add(pid)
            return True

    def detach(self, pid: int) -> int:
        with self._lock:
            self._pids.discard(pid)
            return self._remaining_locked()

    def remaining(self) -> int:
        with self._lock:
            return self._remaining_locked()

    def _remaining_locked(self) -> int:
        self._prune()
        if not self._pids:
            self.closing = True   # no window may join a model that is about to stop
        return len(self._pids)


def _request_pid(body) -> int:
    try:
        pid = int(body.get("pid")) if isinstance(body, dict) else 0
    except (TypeError, ValueError):
        return 0
    return pid if pid > 0 else 0


def _safe_filename(name: str) -> bool:
    return bool(name) and name.endswith(".gguf") and "/" not in name and "\\" not in name \
        and ".." not in name and not name.startswith(".") and name == name.strip() and "\x00" not in name


class ControlServer(ThreadingHTTPServer):
    """The control API. A client that hangs up before its reply is written (the UI
    timing out on a poll) is not an error: printing its traceback filled most of
    supervisor.log."""

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def make_handler(sup: Supervisor):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")  # no keep-alive reuse against a closed socket
            self.end_headers()
            self.wfile.write(body)

        def _refuse(self, why: str) -> None:
            log(f"control: refused {self.command} {self.path}: {why}")
            self._json({"error": why}, 403)

        def do_GET(self):
            if urlparse(self.path).path == "/whoami":
                # Token-less, so a launcher can confirm this is the supervisor its
                # identity file names before it sends the control token here.
                host = (self.headers.get("Host") or "").strip().lower()
                if self.headers.get("Origin") is not None or host not in {
                        f"127.0.0.1:{sup.control_port}", f"localhost:{sup.control_port}", f"[::1]:{sup.control_port}"}:
                    return self._refuse("unexpected Host or Origin")
                return self._json({"service": "localcode-supervisor", "pid": os.getpid(),
                                   "nonce": getattr(sup, "identity_nonce", "")})
            why = request_allowed(self.headers, sup.control_token, sup.control_port)
            if why:
                return self._refuse(why)
            u = urlparse(self.path)
            if u.path == "/control/next":
                # A window waits here; short enough that a closed window's thread ends soon.
                window = parse_qs(u.query).get("window", [""])[0]
                return self._json(sup.control_queue.next(5.0, int(window) if window.isdigit() else 0) or {})
            if u.path == "/control/models":
                from localcode.installed_models import installed
                from localcode.ui.ports import loaded_model
                current = loaded_model(dict(sup.server_status(), current=sup.current))
                models = installed(list(sup._installed_models().values()))
                if parse_qs(u.query).get("facts"):
                    for row in models:
                        row.update(sup.model_facts(row["filename"], row["group"]))
                return self._json({"current": current, "models": models, "speed": sup.measured_speed() if current else None})
            if u.path == "/catalog":
                return self._json(sup.catalog())
            if u.path == "/quants":
                query = parse_qs(u.query)
                return self._json(sup.quants(query.get("group", [""])[0], want=query.get("want", [""])[0]))
            if u.path == "/hf/recommended":
                return self._json(sup.hf_recommended())
            if u.path == "/hf/search":
                return self._json(sup.hf_search(parse_qs(u.query).get("q", [""])[0]))
            if u.path == "/status":
                from localcode.decision import supported
                from localcode.addons import computer_active
                return self._json(dict(sup.server_status(), current=sup.current, computer_enabled=computer_active(),
                                       port=sup.gateway.port if getattr(sup, "gateway", None) else sup.port,
                                       inference_port=sup.port,
                                       group=sup.active.get("group"), filename=sup.active.get("filename"),
                                       download=sup.download, downloads=sup.unfinished_downloads(),
                                       supports_systemone=supported(sup.current),
                                       import_hint=sup.import_hint() if "hint=1" in u.query else None,
                                       bench_running=sup.bench_status().get("state") == "running",
                                       **sup.context_info(), **sup.vision_info(), **sup.thinking_info()))
            if u.path == "/plugins":
                from localcode.hf_community import experiment_on
                return self._json(sup.plugins.listing() if experiment_on("computer") else {"plugins": []})
            if u.path == "/server":
                from localcode.ui.ports import preferred_port
                from localcode.ui.diagnostics import machine_observations, timing_summary
                try:
                    preferred = preferred_port()
                except RuntimeError:
                    preferred = "invalid; choose a new port"
                port = sup.gateway.port if getattr(sup, "gateway", None) else sup.port
                return self._json(dict(sup.server_status(), port=port,
                                       base_url=f"http://127.0.0.1:{port}/v1",
                                       model=f"localcode/{sup.current}" if sup.current else None,
                                       preferred_port=preferred,
                                       **sup.context_info(),
                                       performance=timing_summary(sup._timing.samples if sup._timing else []),
                                       machine=machine_observations()))
            if u.path == "/engine":   # /settings asks before it switches LocalCode's engine on
                from localcode import engine
                return self._json(engine.status())
            if u.path == "/models_dir":
                return self._json(sup.models_dir_info())
            if u.path == "/voice/status":
                return self._json(sup.voice_status())
            if u.path == "/voice/partial":
                return self._json(sup.voice_partial())
            if u.path == "/progress":
                return self._json(dict(sup.progress(), downloads=sup.unfinished_downloads()))
            if u.path == "/bench":
                return self._json(sup.bench_status())
            if u.path == "/bench/history":
                return self._json(sup.bench_history())
            if u.path == "/import/detect":
                return self._json(sup.import_detect())
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            why = request_allowed(self.headers, sup.control_token, sup.control_port, want_json=True)
            if why:
                return self._refuse(why)
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._json({"error": "bad content length"}, 400)
            if n < 0 or n > 8 * 1024 * 1024:
                return self._json({"error": "request exceeds 8 MB"}, 413)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad json"}, 400)
            if u.path in ("/plugins/install", "/plugins/permissions", "/plugins/enable"):
                from localcode.hf_community import experiment_on
                if not experiment_on("computer") and not (u.path == "/plugins/enable" and isinstance(body, dict) and body.get("on") is False):
                    return self._json({"error": "Turn on Computer use in /settings first."}, 409)
            if u.path in ("/plugins/install", "/plugins/remove"):
                result = sup.plugins.start(body, u.path.rsplit("/", 1)[1])
                return self._json(result, 409 if "error" in result else 200)
            if u.path == "/plugins/enable":
                from localcode import addons
                if not isinstance(body, dict) or body.get("key") not in addons.ADDONS:
                    return self._json({"error": "Unknown plugin."}, 409)
                try:
                    return self._json(addons.set_enabled(addons.ADDONS[body["key"]], body.get("on") is True))
                except ValueError as exc:
                    return self._json({"error": str(exc)}, 409)
            if u.path == "/plugins/permissions":
                from localcode.addons import open_permission_guide
                return self._json({"ok": True} if open_permission_guide() else {"error": "Install Computer use first."})
            if u.path == "/plugins/cancel":
                sup.plugins.cancel.set()
                return self._json({"ok": True})
            if u.path in ("/server/start", "/server/stop"):
                if not isinstance(body, dict):
                    return self._json({"error": "Expected a JSON object"}, 400)
                force = body.get("force", False)
                if type(force) is not bool:
                    return self._json({"error": "force must be a boolean"}, 400)
                res = sup.server_action(u.path.rsplit("/", 1)[1], force=force)
                return self._json(res, 409 if "error" in res else 200)
            if u.path == "/server/port":
                from localcode.ui.gateway import PortChangeError
                if not isinstance(body, dict) or "port" not in body:
                    return self._json({"error": "port is required"}, 400)
                if not getattr(sup, "gateway", None):
                    return self._json({"error": "Restart LocalCode once to enable live port changes"}, 409)
                try:
                    return self._json(sup.gateway.change(body["port"]))
                except PortChangeError as exc:
                    return self._json({"error": str(exc)}, exc.status)
            if u.path == "/decision":
                from localcode.decision import DecisionError
                try:
                    return self._json(sup.decision(body))
                except DecisionError as exc:
                    return self._json({"error": str(exc)}, exc.status)
            if u.path == "/control":
                if not isinstance(body, dict) or not isinstance(body.get("action"), str):
                    return self._json({"error": "action required"}, 400)
                request = {k: body[k] for k in ("action", "name", "value", "confirm", "confirmed", "resume") if isinstance(body.get(k), str)}
                # A task is answered when it is done; everything else when the person has decided.
                token = str(body.get("token") or "")
                if request["action"] == "task_cancel":
                    return self._json({"ok": sup.control_queue.cancel(token)})
                if request["action"] == "task_progress":
                    return self._json({"progress": sup.control_queue.progress(token)})
                wait = {"answer": None, "token": token} if request["action"] == "task" else {}
                return self._json(sup.control_queue.submit(request, **wait))
            if u.path in ("/control/pending", "/control/result"):
                key = str(body.get("id", "")) if isinstance(body, dict) else ""
                if u.path == "/control/pending":
                    return self._json({"pending": sup.control_queue.pending(key, body.get("progress") if isinstance(body, dict) else None)})
                return self._json({"ok": sup.control_queue.finish(key, body.get("ok") is True, str(body.get("message", "")),
                                                                     str(body.get("confirm") or ""),
                                                                     task=str(body.get("task") or ""), details=str(body.get("details") or ""))
                                   if key else False})
            if u.path == "/windows/attach":
                pid = _request_pid(body)
                if not pid:
                    return self._json({"error": "pid required"}, 400)
                if not sup.windows.attach(pid):
                    return self._json({"error": "LocalCode is closing its model; launch again in a moment."}, 409)
                return self._json({"ok": True})
            if u.path == "/windows/detach":
                pid = _request_pid(body)
                if not pid:
                    return self._json({"error": "pid required"}, 400)
                return self._json({"ok": True, "remaining": sup.windows.detach(pid)})
            if u.path == "/engine/install":   # the person agreed to the download in /settings
                from localcode import engine
                return self._json(engine.install())
            if u.path == "/engine/reload":    # the switch in /settings was just changed
                return self._json(sup.engine_reload(isinstance(body, dict) and body.get("with_drafter") is True))
            if u.path == "/select":
                if not isinstance(body, dict):
                    return self._json({"error": "Expected a JSON object"}, 400)
                force, vision = body.get("force", False), body.get("vision", False)
                with_drafter = body.get("with_drafter", False)
                if type(force) is not bool or type(vision) is not bool or type(with_drafter) is not bool:
                    return self._json({"error": "force, vision and with_drafter must be booleans"}, 400)
                res = sup.select(str(body.get("group", "")), str(body.get("filename", "")), force=force, vision=vision,
                                 **({"with_drafter": True} if with_drafter else {}))
                return self._json(res, 200 if "error" not in res else 409)
            if u.path == "/update":
                if not isinstance(body, dict):
                    return self._json({"error": "Expected a JSON object"}, 400)
                res = sup.update_model(str(body.get("group", "")), str(body.get("filename", "")))
                return self._json(res, 200 if "error" not in res else 409)
            if u.path == "/warmup/cancel":
                return self._json(sup.cancel_warmup())
            if u.path == "/cancel":
                # {"filename", "remove": true}: delete an unfinished download (the pickers' Remove).
                # {"load": true}: stop the model that is loading, not a download.
                remove = isinstance(body, dict) and body.get("remove") is True
                res = sup.cancel_download(str(body.get("filename", "")) if remove else None, remove=remove,
                                          load=isinstance(body, dict) and body.get("load") is True)
                return self._json(res, 200 if "error" not in res else 409)
            if u.path == "/models_dir":
                res = sup.set_models_dir(str(body.get("path", "")))
                return self._json(res, 200 if "error" not in res else 400)
            if u.path == "/support/report":
                # Settings > Create a support report: writes the file to the Desktop and returns where.
                from localcode.support_report import build, redact
                try:
                    path = build()
                except OSError as exc:
                    return self._json({"error": f"Could not write the report: {exc}"}, 500)
                return self._json({"ok": True, "path": str(path), "display": redact(str(path)), "text": path.read_text()})
            if u.path == "/vision/install":
                res = sup.vision_install()
                return self._json(res, 200 if "error" not in res else 409)
            if u.path == "/bench/history/delete":
                res = sup.bench_delete(body.get("id", "") if isinstance(body, dict) else "")
                return self._json(res, 200 if "error" not in res else 404)
            if u.path == "/bench/cancel":
                res = sup.bench_cancel()
                return self._json(res, 200 if "error" not in res else 409)
            if u.path == "/import/apply":
                if not isinstance(body, dict):
                    return self._json({"error": "invalid request"}, 400)
                res = sup.import_apply(body.get("items", []), body.get("expected"))
                return self._json(res, 200 if "error" not in res else 400)
            if u.path == "/bench":
                if not isinstance(body, dict):
                    return self._json({"error": "Expected a JSON object"}, 400)
                res = sup.bench_start(body.get("runs", 2), body.get("sizes", (1024, 8192)),
                                      request_id=body.get("request_id"))
                return self._json(res, 200 if "error" not in res else 409)
            if u.path == "/voice/setup":
                ok, msg = sup.voice_setup()
                return self._json({"ok": True} if ok else {"error": msg}, 200 if ok else 500)
            if u.path == "/voice/start":
                res = sup.voice_start()
                return self._json(res, 200 if "error" not in res else 409)
            if u.path == "/voice/stop":
                res = sup.voice_stop()
                return self._json(res, 200 if "error" not in res else 409)
            if u.path == "/voice/transcribe":
                res = sup.voice_transcribe(Path(str(body.get("path", ""))))
                return self._json(res, 200 if "error" not in res else 400)
            if u.path == "/voice/speak":
                res = sup.voice_speak(str(body.get("text", "")))
                return self._json(res, 200 if "error" not in res else 400)
            self._json({"error": "not found"}, 404)
    return H


def load_named(sup: Supervisor, alias: str) -> None:
    """Load the model named at launch. A failure stays in /status, where the launcher reads the reason."""
    sup.state = {"state": "loading", "model": alias, "detail": "", "pct": None}
    with sup.lock:
        try:
            ok, detail = sup.start(alias), getattr(sup, "load_failure", "")
        except Exception as exc:  # noqa: BLE001 - such as a model too big for this Mac
            ok, detail = False, str(exc)
        if not ok:
            log(f"llama-server failed to load {alias}: {detail}")
            sup.stop()
        sup.state = {"state": "ready" if ok else "error", "model": alias, "pct": None,
                     "detail": "" if ok else detail or "The model could not load. Try again, or pick another model."}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="alias (gguf filename without .gguf); empty = start idle, the TUI picks")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--control-port", type=int, required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--models-dir", default=os.environ.get("LOCALCODE_MODEL_DIR") or os.environ.get(
        "LOCALCODE_MODELS_DIR", str(Path.home() / ".local/share/localcode/models")))
    ap.add_argument("--parent-pid", type=int, default=0, help="launcher PID; exit if it disappears")
    a = ap.parse_args()

    from localcode.system_trust import use_system_certificates
    use_system_certificates()   # downloads and Hugging Face lookups, before anything opens a connection
    HERE.mkdir(parents=True, exist_ok=True)
    # A per-user lock, shared across checkouts, closes the concurrent-launch race.
    # The model inherits it so a killed supervisor cannot allow a second model.
    import fcntl
    lock_path = Path.home() / ".local/share/localcode-agent/supervisor.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lease = lock_path.open("a+")
    try:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("localcode is already running; refusing a second model supervisor")
        return ALREADY_RUNNING
    from localcode.ui.gateway import ModelGateway
    import socket
    # The model and every LocalCode window use this stable private endpoint.
    # Only the externally advertised API listener moves during a port change.
    try:
        for _ in range(10):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                inference_port = sock.getsockname()[1]
            if inference_port not in (a.port, a.control_port):
                break
        else:
            log("could not allocate an internal model port")
            return 1
    except OSError as exc:
        log(f"could not allocate an internal model port: {exc}")
        return 1
    sup = Supervisor(a.server, inference_port, Path(a.models_dir), 0)
    sup.lease_fd = lease.fileno()
    # Session secrets: from the launcher's environment, else fresh. Written
    # owner-only into the run dir for a second `localcode` and dev tooling.
    sup.control_port = a.control_port
    sup.control_token = control_token() or new_secret()
    if not server_key():
        os.environ[KEY_ENV] = new_secret()
    write_auth_file(HERE, sup.control_token, server_key())
    sup.identity_nonce = new_secret()
    httpd = None
    try:
        sup.gateway = ModelGateway(sup.port, a.port, a.control_port)
        httpd = ControlServer(("127.0.0.1", a.control_port), make_handler(sup))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        from localcode.ui.ports import write_identity
        write_identity(HERE, a.control_port, sup.identity_nonce)
    except (OSError, RuntimeError) as exc:
        if httpd is not None:
            httpd.server_close()
        if getattr(sup, "gateway", None):
            sup.gateway.close()
        log(f"could not start local API services: {exc}")
        return 1

    exiting = False

    def bye(signum, frame):
        nonlocal exiting
        if exiting:
            return
        exiting = True
        import traceback
        log(f"supervisor: got signal {signum}, exiting")
        log("".join(traceback.format_stack(frame)))
        # Stop model ownership before waiting for any network connection drain.
        sup.shutdown()
        sup.gateway.close()
        with sup.speech_lock:
            if sup.speech_proc and sup.speech_proc.poll() is None:
                sup.speech_proc.terminate()
        httpd.shutdown()
        httpd.server_close()
        sys.exit(0)
    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    signal.signal(signal.SIGHUP, bye)
    import atexit
    atexit.register(sup.gateway.close)
    atexit.register(sup.shutdown)
    if a.parent_pid:
        # The launcher that started us is alive while it is still our parent (a pid
        # check alone could match its zombie). Windows attached later hold their own
        # leases; the model stops when the last of them is gone.
        sup.windows = WindowLeases(a.parent_pid, alive=lambda pid: (
            os.getppid() == pid if pid == a.parent_pid else _pid_alive(pid)))

        def watch_windows() -> None:
            while sup.windows.remaining():
                time.sleep(0.5)
            log("supervisor: the last LocalCode window closed; shutting down the model")
            os.kill(os.getpid(), signal.SIGTERM)
        threading.Thread(target=watch_windows, daemon=True).start()

    if a.model:
        load_named(sup, a.model)
    else:
        # First-run journey: the TUI opens first and its /models picker loads a model.
        sup.state = {"state": "idle", "model": None, "detail": "no model loaded", "pct": None}
    log("ready")
    threading.Thread(target=sup.crash_watchdog, daemon=True).start()
    threading.Thread(target=sup.keep_awake_loop, daemon=True, name="keep-awake").start()
    # A download the user started before a restart picks up where it stopped (and loads if that was the request).
    sup.resume_interrupted()
    # NOT signal.pause(): it returns on ANY signal, including the SIGCHLD from
    # a llama-server we just stopped, which made the supervisor exit mid-switch.
    threading.Event().wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
