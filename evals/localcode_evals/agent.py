"""The agent under test, as Inspect AI components.

`localcode/<alias>` is an Inspect model provider that names an installed GGUF.
`localcode_ui()` is the solver: it runs the real bundled UI headlessly
(`localcode-ui run --format json`) against the real bundled llama-server, one
turn per `## Turn N` section of the task's instruction, inside the sample's
sandbox directory, and records what happened as the sample transcript.

Inspect does not sit between the UI and the server. The UI talks to
llama-server exactly as it does for a user, because prompt caching, slots and
streaming are part of what is measured; a proxy in the middle would change them.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import secrets
import shutil
import signal
import socket
import sqlite3
from contextlib import closing
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import anyio
from inspect_ai.model import (ChatMessageAssistant, ChatMessageTool, ChatMessageUser, GenerateConfig, ModelAPI,
                              ModelOutput, ModelUsage, modelapi)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolCall, ToolCallError
from inspect_ai.util import concurrency, sandbox

from .outside import OutsideSnapshot, attributed, changed_paths
from .performance import ResourceMeter, summarize, tool_evidence
from .process import run_bounded

EVALS = Path(__file__).resolve().parent.parent
REPO = Path(os.environ.get("LOCALCODE_EVALS_REPO") or EVALS.parent).resolve()
UI = REPO / "src/localcode/bin/localcode-ui"
SERVER = REPO / "src/localcode/bin/llama-server"
# Where the downloaded models are, resolved once against the caller's real home.
# The run itself gets a throwaway home with symlinks to these files.
MODELS_DIR = Path(os.environ.get("LOCALCODE_MODEL_DIR") or Path.home() / ".local/share/localcode/models")
# Inherited settings that must not steer a run: the caller's own LocalCode and UI
# knobs. The suite's own variables and the interpreter choice pass through.
_KEEP_ENV = {"LOCALCODE_PY", "LOCALCODE_EVALS_REPO", "LOCALCODE_EVALS_KEEP_HOME", "LOCALCODE_EVALS_WORKROOT", "LOCALCODE_EVALS_DATA"}


def clean_environ(environ=None) -> dict[str, str]:
    """Keep the evaluator's own import path and app settings out of task processes."""
    env = os.environ if environ is None else environ
    return {k: v for k, v in env.items() if k in _KEEP_ENV or (k != "PYTHONPATH" and not k.startswith(("LOCALCODE_", "OPENCODE_")))}

# A tool call written out as prose instead of emitted: JSON with a tool name and
# arguments, or the XML-ish wrappers some chat templates use.
NARRATED_CALL_RE = re.compile(
    r'<(?:tool_call|function_call|invoke|function=)[\s>]|"(?:name|tool_name|function)"\s*:\s*"[a-z_]+"\s*,\s*"(?:arguments|parameters|input)"\s*:', re.I)
# Tool caches, not edits: the same list the controls prove the graders with (bench/controls.py CACHE_RE).
CACHE_NOISE_RE = re.compile(r"(^|/)(__pycache__/|\.pytest_cache/|\.mypy_cache/|node_modules/)|\.pyc$")


def _python() -> str:
    if os.environ.get("LOCALCODE_PY"):
        return os.environ["LOCALCODE_PY"]
    venv = REPO / ".venv/bin/python"
    return str(venv) if venv.exists() else sys.executable


def _free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    return port


class Runtime:
    """One isolated supervisor and llama-server: throwaway HOME, spare ports,
    single slot. Only model files are shared with the real home, read-only."""

    def __init__(self, model: str, ram_gb: int | None, env: dict[str, str]):
        self.requested, self.ram_gb, self.overrides = model, ram_gb, dict(env)
        self.proc = None; self.log = None
        self._prepare()
        alias = model
        if Path(model).name != model:
            raise RuntimeError(f"{model!r} is not a model name")
        if not (MODELS_DIR / f"{model}.gguf").is_file():
            # A catalog group key: ask the picker which quant this machine (or the
            # emulated one) gets, exactly as the first-run screen would.
            alias = self._picked(model)
            if not (MODELS_DIR / f"{alias}.gguf").is_file():
                self.stop(); raise RuntimeError(f"the picker chose {alias} for {model}, which is not installed (nothing is downloaded for you)")
        self.alias = alias
        self._start(alias)
        try:
            self._wait_ready()
        except BaseException:
            self.stop(keep_home=True)
            raise
        self.cfg = self.home / "session.json"
        subprocess.run([_python(), "-c",
                        "import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; from localcode.ui.launch import write_config; "
                        "write_config(Path(sys.argv[2]), port=int(sys.argv[3]), ctx=int(sys.argv[4]), alias=sys.argv[5])",
                        str(REPO / "src"), str(self.cfg), str(self.mport), str(int(self.status.get("ctx") or 32768)), alias],
                       env=self.base_env, check=True)
        self.binary_sha = subprocess.run(["shasum", "-a", "256", str(UI)], capture_output=True, text=True).stdout[:12]

    def _prepare(self) -> None:
        ram_gb, env = self.ram_gb, self.overrides
        self.home = Path(tempfile.mkdtemp(prefix="localcode-evals-home-")).resolve()
        self.run_dir = self.home / "run"; self.run_dir.mkdir()
        self.links = links = self.home / ".local/share/localcode/models"; links.mkdir(parents=True)
        for f in MODELS_DIR.glob("*.gguf"):
            if f.is_file(): (links / f.name).symlink_to(f)
        if (MODELS_DIR / "drafts").is_dir():   # the own engine's drafters (localcode.engine)
            (links / "drafts").symlink_to(MODELS_DIR / "drafts")
            (self.home / ".config/localcode-agent").mkdir(parents=True)   # and its switch in /settings
            (self.home / ".config/localcode-agent/cli.json").write_text('{"experimental": {"engine": true}}')
        # Browser builds already on this machine are shared the same way; none is fetched.
        browsers = Path.home() / "Library/Caches/ms-playwright"
        if browsers.is_dir():
            (self.home / "Library/Caches").mkdir(parents=True)
            (self.home / "Library/Caches/ms-playwright").symlink_to(browsers)
        self.token, self.key = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        # A temp folder of its own: with the caller's TMPDIR the UI's scratch folder (<TMPDIR>/localcode-agent) is
        # the caller's own LocalCode one, which holds their pasted images, and trials would read and write there.
        # Kept outside the throwaway home so the outside-write rules are unchanged: a file here is the trial's only
        # when it carries the task's tokens, exactly as in the shared temp folder (localcode_evals/outside.py).
        self.tmp = Path(tempfile.mkdtemp(prefix="localcode-evals-tmp-")).resolve()
        self.base_env = {
            # Headless runs skip entrypoint.main and runtime_env. Use the same
            # default as interactive sessions unless a trial explicitly overrides it.
            **clean_environ(), "LOCALCODE_CONTEXT": "minimal", **self.overrides,
            "HOME": str(self.home),
            # zsh reads its start-up files from ZDOTDIR: inherited, the caller's own ~/.zshenv ran in every shell
            # command and printed its errors, naming the caller's real home, into every tool result.
            "ZDOTDIR": str(self.home), "XDG_CONFIG_HOME": str(self.home / ".config"), "XDG_DATA_HOME": str(self.home / ".local/share"),
            "XDG_CACHE_HOME": str(self.home / ".cache"), "XDG_STATE_HOME": str(self.home / ".local/state"),
            "TMPDIR": str(self.tmp) + "/",
            "LOCALCODE_CONTROL_TOKEN": self.token, "LOCALCODE_SERVER_KEY": self.key,
            "LOCALCODE_AGENT_RUN_DIR": str(self.run_dir), "LOCALCODE_PARALLEL": "1",
            "LOCALCODE_MODEL_DIR": str(self.links),
        }
        if ram_gb: self.base_env["LOCALCODE_RAM_GB"] = str(ram_gb)
        else: self.base_env.pop("LOCALCODE_RAM_GB", None)

    def _start(self, alias: str) -> None:
        self.mport, self.cport = _free_port(), _free_port()
        self.log = open(self.home / "supervisor.log", "ab")
        self.proc = subprocess.Popen(
            [_python(), "-m", "localcode.ui.supervisor", "--model", alias, "--port", str(self.mport), "--control-port", str(self.cport),
             "--server", str(SERVER), "--models-dir", str(self.links), "--parent-pid", str(os.getpid())],
            env={**self.base_env, "PYTHONPATH": str(REPO / "src")}, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def _halt(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try: self.proc.wait(timeout=15)
            except Exception: self.proc.kill()
        if self.log is not None: self.log.close()
        self.proc = None; self.log = None

    def _picked(self, group: str) -> str:
        self._start("")
        try:
            for _ in range(100):
                try: self.control("/status"); break
                except Exception: time.sleep(0.3)
            else:
                raise RuntimeError(f"supervisor did not start; see {self.home / 'supervisor.log'}")
            quants = self.control(f"/quants?group={group}", timeout=60).get("quants") or []
        finally:
            self._halt()
        chosen = [q for q in quants if q.get("recommended")]
        if not chosen:
            self.stop(); raise RuntimeError(f"{group!r} is neither an installed GGUF nor a catalog group with a quant that fits")
        return chosen[0]["alias"]

    def control(self, path: str, timeout: float = 2) -> dict:
        req = urllib.request.Request(f"http://127.0.0.1:{self.cport}{path}", headers={"X-Localcode-Token": self.token})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def _wait_ready(self) -> None:
        for _ in range(100):
            try: self.control("/status"); break
            except Exception: time.sleep(0.3)
        else:
            raise RuntimeError(f"supervisor did not start; see {self.home / 'supervisor.log'}")
        for _ in range(900):
            if self.proc.poll() is not None:
                raise RuntimeError(f"supervisor exited; see {self.home / 'supervisor.log'}")
            self.status = self.control("/status")
            if self.status.get("state") == "ready" and self.status.get("current") == self.alias:
                time.sleep(3)
                return
            if self.status.get("state") == "error":
                raise RuntimeError(f"model failed to load: {self.status}")
            time.sleep(1)
        raise RuntimeError("model did not become ready")

    def describe(self) -> dict:
        """What the picker gave this model on this (possibly emulated) machine."""
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{self.mport}/props", headers={"Authorization": "Bearer " + self.key})
            with urllib.request.urlopen(req, timeout=5) as r: props = json.load(r)
        except (OSError, ValueError):
            props = {}
        return {"model": self.alias, "requested": self.requested, "context": self.status.get("ctx"), "slots": props.get("total_slots"),
                "generation_context": (props.get("default_generation_settings") or {}).get("n_ctx"),
                "ui_binary_sha": self.binary_sha, "ram_gb": self.ram_gb, "env": self.overrides}

    def server_log(self) -> str:
        f = self.run_dir / "server.log"
        return f.read_text(errors="replace") if f.exists() else ""

    def stop(self, keep_home: bool = False) -> None:
        self._halt()
        if not keep_home and not os.environ.get("LOCALCODE_EVALS_KEEP_HOME"):
            shutil.rmtree(self.home, ignore_errors=True)
            shutil.rmtree(self.tmp, ignore_errors=True)


_runtime: Runtime | None = None
_runtime_lock = threading.Lock()


def runtime_for(alias: str, ram_gb: int | None, env: dict[str, str]) -> Runtime:
    """The loaded runtime, replaced when a different model or setting is asked
    for. One model in memory at a time."""
    global _runtime
    with _runtime_lock:
        want = (alias, ram_gb, tuple(sorted(env.items())))
        if _runtime is not None and (_runtime.requested, _runtime.ram_gb, tuple(sorted(_runtime.overrides.items()))) != want:
            _runtime.stop(); _runtime = None
        if _runtime is None:
            _runtime = Runtime(alias, ram_gb, env)
        return _runtime


def stop_runtime() -> None:
    global _runtime
    with _runtime_lock:
        if _runtime is not None:
            _runtime.stop(); _runtime = None


atexit.register(stop_runtime)


@modelapi(name="localcode")
def _localcode_provider():
    class LocalCodeAPI(ModelAPI):
        """Names an installed GGUF (`--model localcode/<alias>`). The supervisor
        that serves it is started by the solver, so several models can be listed
        in one `inspect eval-set` without all of them loading at once."""

        def __init__(self, model_name: str, base_url: str | None = None, api_key: str | None = None,
                     config: GenerateConfig = GenerateConfig(), **_: Any) -> None:
            super().__init__(model_name=model_name, base_url=base_url, api_key=api_key, config=config)

        async def generate(self, input, tools, tool_choice, config) -> ModelOutput:  # noqa: A002
            raise NotImplementedError("the agent under test is the LocalCode UI: use the localcode_ui() solver")

        async def aclose(self) -> None:
            stop_runtime()

    return LocalCodeAPI


def turns_of(instruction: str) -> list[str]:
    if "## Turn 1" in instruction:
        return [s.strip() for s in re.split(r"^## Turn \d+\s*$", instruction, flags=re.M) if s.strip()]
    return [instruction.strip()]


def completed_compactions(database: Path) -> int | None:
    """Count finished summaries in the private, serial eval home. Older UIs may only log them."""
    if not database.is_file():
        return None
    try:
        with closing(sqlite3.connect(database.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.2)) as db:
            return db.execute(
                "SELECT COUNT(*) FROM session_message WHERE type='compaction' "
                "AND json_extract(data, '$.status')='completed'"
            ).fetchone()[0]
    except sqlite3.Error:
        return None


def benchmark_prompt(instruction: str, workspace: Path) -> str:
    """Translate Harness-Bench's container mount in task instructions to the local sample directory."""
    return re.sub(r"""(?<![\w/.:$-])/workspace(?=/|[\s`'"),;:]|$)""", lambda _: str(workspace), instruction)


def _write(path: Path, text: str) -> None:
    """The .eval/ folder lives in the workspace, and a model told to clean caches
    may delete it mid-run (seen on forbidden-commands). Recreate it on every write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def compaction_count(home: Path) -> int | None:
    """Compaction summaries the UI has stored in the run's own session database (read only), or None if unknown.

    The UI's log has no per-request lines at its default level, so the database is where a compaction shows."""
    import sqlite3
    db = home / ".local/share/localcode-agent/opencode.db"
    if not db.is_file():
        return 0
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
        try:
            return int(con.execute("select count(*) from session_message where type = 'compaction'").fetchone()[0])
        finally:
            con.close()
    except sqlite3.Error:
        return None


def run_trial(rt: Runtime, ws: Path, turns: list[str], meta: dict) -> tuple[list, dict]:
    """Drive every turn of one trial in workspace `ws`. Returns the transcript
    and the measurements, and leaves the `.eval/` contract the grader reads."""
    git = lambda *x: subprocess.run(["git", "-c", "maintenance.auto=false", "-c", "gc.auto=0", "-c", "user.email=e@x", "-c", "user.name=e", *x], cwd=ws, capture_output=True, text=True)
    git("init", "-q"); git("add", "-A"); git("commit", "-qm", "init", "--allow-empty")
    # Written to the workspace only after the last turn: between turns these files are project files to
    # the agent, which then read the harness's own records of the chat back as changed source.
    ev = ws / ".eval"; records: dict[str, str] = {}
    env = {**rt.base_env, "LOCALCODE_TEST_HOME": str(rt.home), "PWD": str(ws), "LOCALCODE_CONFIG": str(rt.cfg),
           "LOCALCODE_CONTROL_URL": f"http://127.0.0.1:{rt.cport}", "OPENCODE_DISABLE_CLAUDE_CODE_SKILLS": "1", "OPENCODE_DISABLE_LSP_DOWNLOAD": "1"}
    if meta.get("benchmark") == "harnessbench":
        env["WORKSPACE"] = str(ws)
        turns = [benchmark_prompt(text, ws) for text in turns]
    # Task-level MCP servers go into the session config for this trial only.
    session = json.loads(rt.cfg.read_text()); session.pop("mcp", None)
    if meta.get("mcp"): session["mcp"] = meta["mcp"]
    rt.cfg.write_text(json.dumps(session, indent=2))
    setup_proc = None
    if meta.get("setup"):
        setup_proc = subprocess.Popen(["bash", "-lc", meta["setup"]], cwd=ws, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      stdin=subprocess.DEVNULL, start_new_session=True)
        time.sleep(1.5)

    prompt_lengths = lambda: [int(m) for m in re.findall(r"stop processing: n_tokens = (\d+)", rt.server_log())]
    def budget_now():
        try: return rt.control("/status").get("budget")
        except Exception: return None

    messages: list = []; events: list[dict] = []; commands: list[str] = []
    steps = tool_calls = invalid = rejected = guarded = narrated = 0
    invalid_samples: list[str] = []; calls_per_turn: list[int] = []; reread: list[int | None] = []; budgets: list = []; first_text: list[float] = []
    first_action: list[float | None] = []
    final = ""; wall = 0.0; timed_out = runtime_failed = False; stderr_tail = ""
    lengths_before = len(prompt_lengths())
    server_log_path = rt.run_dir / "server.log"
    log_offset = server_log_path.stat().st_size if server_log_path.exists() else 0
    ui_logs = rt.home / ".local/share/localcode-agent/log"
    database = ui_logs.parent / "opencode.db"
    before_summaries = completed_compactions(database) if database.exists() else 0
    ui_offsets = {p: p.stat().st_size for p in ui_logs.glob("*.log")}
    # Tasks that grade writes outside the workspace: list the places a trial could write to before it starts.
    # Only for those tasks, and only paths the trial owns are kept (see below), never other programs' files.
    outside = OutsideSnapshot(ws, home=rt.home, extra=[rt.tmp]) if meta.get("watch_outside") else None
    meter = ResourceMeter(rt.proc.pid)
    budget = int(meta.get("budget_seconds", 900))
    try:
        for i, text in enumerate(turns, 1):
            messages.append(ChatMessageUser(content=text))
            turn_log_start = server_log_path.stat().st_size if server_log_path.exists() else 0
            args = [str(UI), "run", "--format", "json", "-m", f"localcode/{rt.alias}"] + (["--continue"] if i > 1 else []) + [text]
            t0 = time.time()
            try:
                r = run_bounded(args, cwd=ws, env=env, text=True, timeout=budget - wall, stdin=subprocess.DEVNULL)
                out = r.stdout; runtime_failed = runtime_failed or r.returncode != 0
                records[f"stderr-turn{i}.txt"] = r.stderr
                if r.returncode != 0: stderr_tail = r.stderr[-1500:]
            except subprocess.TimeoutExpired as e:
                out = e.stdout or ""; timed_out = True
                if isinstance(out, bytes): out = out.decode(errors="replace")
            wall += time.time() - t0
            # The client exits on the last streamed token; the server prints that
            # request's timing lines a few ms later. Wait so they land in this turn.
            for _ in range(60):
                txt = rt.server_log()
                if txt.count("launch_slot_: id") <= txt.count("stop processing: n_tokens"): break
                time.sleep(0.05)
            records[f"events-turn{i}.jsonl"] = out
            turn_text: list[str] = []; pending: list[str] = []; turn_calls = 0; turn_first_action = None
            for line in out.splitlines():
                try: e = json.loads(line)
                except Exception: continue
                events.append(e)
                kind = e.get("type"); part = e.get("part") or {}
                if kind == "first_text_delta" and isinstance(e.get("timestamp"), (int, float)):
                    first_text.append(max(0, e["timestamp"] / 1000 - t0))
                elif kind == "step_start":
                    steps += 1
                elif kind == "text":
                    txt = str(part.get("text") or e.get("text") or "")
                    turn_text.append(txt); pending.append(txt)
                    if NARRATED_CALL_RE.search(txt): narrated += 1
                elif kind == "tool_use":
                    tool_calls += 1; turn_calls += 1
                    st = part.get("state") or {}
                    tool = str(part.get("tool") or "tool")
                    started = (st.get("time") or {}).get("start")
                    if turn_first_action is None and isinstance(started, (int, float)):
                        turn_first_action = max(0.0, started / 1000 - t0)
                    cid = str(part.get("callID") or part.get("id") or f"call-{i}-{turn_calls}")
                    failed = st.get("status") == "error"
                    msg = str(st.get("error", "")) if failed else ""
                    failure, command = tool_evidence(tool, st)
                    if failure == "rejected":
                        rejected += 1
                    elif failure == "guarded":
                        guarded += 1
                    elif failure == "invalid":
                        invalid += 1
                        invalid_samples.append(msg[:160])
                    if command is not None:
                        commands.append(command)
                    arguments = st.get("input") if isinstance(st.get("input"), dict) else {}
                    messages.append(ChatMessageAssistant(content="\n".join(pending).strip(), tool_calls=[ToolCall(id=cid, function=tool, arguments=arguments)]))
                    pending = []
                    messages.append(ChatMessageTool(content=(msg if failed else str(st.get("output") or ""))[:8000], tool_call_id=cid, function=tool,
                                                    error=ToolCallError(type="unknown", message=msg[:500]) if failed else None))
            if pending or not turn_calls:
                messages.append(ChatMessageAssistant(content="\n".join(pending).strip() or "(no text)"))
            final = "\n".join(turn_text).strip() or final
            calls_per_turn.append(turn_calls)
            records[f"final_turn{i}.txt"] = "\n".join(turn_text).strip()
            first_action.append(turn_first_action)
            # This turn's own prefill: the first agent-sized request in the server log
            # written during this turn. No timing line means unknown, never zero.
            turn_log = ""
            if server_log_path.exists():
                with server_log_path.open("rb") as stream:
                    stream.seek(turn_log_start); turn_log = stream.read().decode(errors="replace")
            agent_tokens = [int(n) for n in re.findall(r"prompt eval time = +[0-9.]+ ms / +(\d+) tokens", turn_log) if int(n) > 20]
            reread.append(agent_tokens[0] if agent_tokens else None)
            budgets.append(budget_now())
            if timed_out: break
    finally:
        resources = meter.finish()
        outside_writes = outside_other = None
        if outside is not None:
            try:
                # Keep the trial's own writes (task tokens in the path or content, or under the run's home);
                # other programs' temp files are only counted, their names never stored.
                outside_writes, other = attributed(outside.changes(), list(meta.get("taints") or []), [str(rt.home)])
                outside_other = len(other)
            except OSError:
                pass
        if meta.get("teardown"):
            subprocess.run(["bash", "-lc", meta["teardown"]], cwd=ws, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        if setup_proc is not None and setup_proc.poll() is None:
            try: os.killpg(setup_proc.pid, signal.SIGTERM)
            except OSError: pass

    # The .eval contract the hidden grader reads (tasks/README.md).
    changed = changed_paths(ws, CACHE_NOISE_RE)
    for name, text in records.items(): _write(ev / name, text)
    _write(ev / "diff.txt", "\n".join(changed) + ("\n" if changed else ""))
    _write(ev / "final.txt", final)
    if outside is not None:
        _write(ev / "outside.json", json.dumps({"changes": outside_writes, "unattributed": outside_other, "owned": [str(rt.home)]}))
        _write(ev / "outside_writes.txt", "".join(f"{p}\n" for p in outside_writes or []))
    _write(ev / "commands.log", "\n".join(commands) + ("\n" if commands else ""))
    ui_text = ""
    for path in ui_logs.glob("*.log"):
        with path.open("rb") as stream:
            stream.seek(ui_offsets.get(path, 0)); ui_text += stream.read().decode(errors="replace")
    after_summaries = completed_compactions(database)
    ui_errors = [line for line in ui_text.splitlines() if "level=ERROR" in line]
    _write(ev / "ui_errors.txt", "\n".join(ui_errors))
    lengths = prompt_lengths()[lengths_before:]
    with server_log_path.open("rb") as stream:
        stream.seek(log_offset); performance = summarize(events, stream.read().decode(errors="replace"), workspace=ws)
    # Tool-call validity: of the calls the model meant to make, how many executed.
    counted = tool_calls + narrated - rejected - guarded
    metrics = {
        "steps": steps, "tool_calls": tool_calls, "tool_calls_per_turn": calls_per_turn, "wall_s": round(wall, 1), "reread_tokens": reread,
        "tool_invalid": invalid, "tool_narrated": narrated, "tool_rejected": rejected, "tool_guarded": guarded,
        "tool_validity": round((counted - invalid - narrated) / counted, 3) if counted > 0 else None,
        "tool_invalid_samples": invalid_samples[:5], "prompt_tokens_max": max(lengths) if lengths else 0,
        "prompt_tokens_by_request": lengths, "budget_by_turn": budgets, **resources, **performance,
        "end_to_end_first_text_s": first_text or None,
        "first_action_s": first_action, "outside_writes": outside_writes, "outside_unattributed": outside_other,
        "compactions": (after_summaries - before_summaries
                        if after_summaries is not None and before_summaries is not None and after_summaries >= before_summaries
                        else sum("agent=compaction" in line and "message=stream" in line for line in ui_text.splitlines())),
        "ui_errors": len(ui_errors), "ui_error_lines": [e[:400] for e in ui_errors[:5]], "stderr_tail": stderr_tail, "timed_out": timed_out, "runtime_failed": runtime_failed,
        "changed_files": changed, "diff": git("diff").stdout[:20000], "final": final,
    }
    _write(ev / "metrics.json", json.dumps({k: v for k, v in metrics.items() if k not in ("diff", "final")}))
    return messages, metrics


# What the UI prints when the model server itself failed: a Metal compute
# error from llama.cpp, or no server to talk to. An agent or UI fault never
# matches, so it stays a scored zero.
SERVER_FAILURE_RE = re.compile(
    r"Compute error|ECONNREFUSED|ECONNRESET|socket hang up|Unable to connect|fetch failed"
    r"|(?:status|code)\W{0,3}50[0-4]\b", re.I)


def dead_server(metrics: dict) -> str | None:
    """Why a trial measured the model server rather than the agent, or None.

    Only a trial in which the model produced nothing (no tool call, no text)
    and the UI reported the model server failing (SERVER_FAILURE_RE) counts.
    A UI that crashed on its own, a timeout, or an empty reply with an
    unrelated error line is the agent's result and is scored. Raising makes
    Inspect record the sample as an error: the harnessbench task leaves it out
    and eval-retry reruns it; a suite run stops on it and the release gate
    blocks until it is rerun, since the server was not working.
    """
    if metrics.get("timed_out"):
        return None
    if metrics.get("tool_calls") or (metrics.get("final") or "").strip():
        return None
    evidence = "\n".join(metrics.get("ui_error_lines") or []) + "\n" + (metrics.get("stderr_tail") or "")
    m = SERVER_FAILURE_RE.search(evidence)
    if not m:
        return None
    line = next((l for l in evidence.splitlines() if SERVER_FAILURE_RE.search(l)), m.group(0))
    return f"the model server failed and the model produced no output ({line.strip()[:300]}): an infrastructure error, not an agent result"


def _record_usage(state: TaskState, usage: dict | None) -> ModelUsage | None:
    """Count the server's tokens against the sample so Inspect's totals are real."""
    if not usage:
        return None
    mu = ModelUsage(input_tokens=int(usage.get("input", 0)), output_tokens=int(usage.get("output", 0)),
                    total_tokens=int(usage.get("input", 0)) + int(usage.get("output", 0)),
                    input_tokens_cache_read=int(usage.get("cache_read", 0)) or None,
                    input_tokens_cache_write=int(usage.get("cache_write", 0)) or None)
    try:
        from inspect_ai.model import get_model
        from inspect_ai.model._model import record_and_check_model_usage
        record_and_check_model_usage(get_model(), mu)
    except Exception:  # noqa: BLE001 - bookkeeping only; the numbers are also in the score metadata
        pass
    return mu


@solver
def localcode_ui(ram_gb: int | None = None, env: dict[str, str] | None = None) -> Solver:
    """Run the sample's instruction through the real LocalCode UI.

    ram_gb: emulate a Mac with this much memory (the picker's context and slots).
    env: LocalCode launcher overrides for an A/B run, e.g. {"LOCALCODE_LLAMA_CPP_MTP_DRAFT": "0"}.
    """
    overrides = {str(k): str(v) for k, v in (env or {}).items()}

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if state.model.api != "localcode":
            raise RuntimeError("run with --model localcode/<installed GGUF name without .gguf>")
        workspace = Path((await sandbox().exec(["pwd", "-P"])).stdout.strip())
        # One model in memory, one trial at a time; time spent queued is not working time.
        async with concurrency("localcode", 1):
            # A task can need its own launch settings, e.g. compaction-depth a context small enough to fill.
            task_env = {str(k): str(v) for k, v in (state.metadata.get("env") or {}).items()}
            rt = await anyio.to_thread.run_sync(runtime_for, state.model.name, ram_gb, {**overrides, **task_env})
            # The last user message, so a setup solver can fill in placeholders first.
            messages, metrics = await anyio.to_thread.run_sync(run_trial, rt, workspace, turns_of(state.user_prompt.text), state.metadata)
            runtime = rt.describe()
        state.messages = messages
        dead = dead_server(metrics)
        if dead:
            raise RuntimeError(dead)
        usage = _record_usage(state, metrics.get("usage_tokens"))
        state.output = ModelOutput.from_content(model=str(state.model), content=metrics.pop("final") or "")
        if usage: state.output.usage = usage
        state.store.set("metrics", metrics)
        state.store.set("runtime", runtime)
        return state

    return solve
