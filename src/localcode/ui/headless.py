"""LocalCode for other programs: the whole agent, headless, from a command or an MCP client.

``localcode run "task" --dir <folder>`` runs one task with LocalCode's own harness, tools,
plugin, prompts and sandbox (the runtime's ``run`` mode, which the evals drive too) and prints
the answer. It joins the model a LocalCode window already serves, or loads one for the task.

``localcode mcp serve`` is a stdio MCP server for agents such as Claude Code: tool
``localcode_task`` runs ``localcode run`` in a folder, tool ``ask_local_model`` asks the loaded
model directly, and ``localcode_control`` changes LocalCode itself: through its open window, or its
settings while it is closed. The person is asked first, in that window or a macOS dialog. Nothing listens on the network: the client starts it as a child process.

Tool permissions are the interactive defaults; with no one to answer, a step that would ask
(a command outside the sandbox, a write to a protected path, a package install) is refused.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import queue
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

RUN_HELP = """Run one task with the LocalCode agent, without the terminal UI, and print its answer.

The agent works in --dir (default: the current folder) with its usual tools and sandbox.
Steps that would ask for permission are refused. When LocalCode is open, the task uses the
model it has loaded; otherwise the model named with --model, or the one LocalCode would load by itself.
"""


def _project(path: str) -> Path | None:
    p = Path(path).expanduser().resolve()
    return p if p.is_dir() else None


def run_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="localcode run", description=RUN_HELP,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", nargs="+", help='what to do, e.g. "add a test for parse_date"; - reads stdin')
    parser.add_argument("--dir", default=".", help="the folder the agent works in")
    parser.add_argument("--model", help="installed model to load when LocalCode is not open")
    parser.add_argument("--session", help="go on in this chat (its id), or start one with that id")
    parser.add_argument("--json", action="store_true", help="print the agent's events as JSON lines")
    parser.add_argument("--trust-project", action="store_true",
                        help="load the folder's own localcode.json (it can run code)")
    args = parser.parse_args(argv)
    task = sys.stdin.read() if args.task == ["-"] else " ".join(args.task)
    if not task.strip():
        print("localcode run: the task is empty", file=sys.stderr)
        return 2
    project = _project(args.dir)
    if project is None:
        print(f"localcode run: directory not found: {args.dir}", file=sys.stderr)
        return 2
    return run_task(task, project, model=args.model, json_events=args.json, trust_project=args.trust_project,
                    session=args.session)


def _end(process: subprocess.Popen, wait_s: float) -> None:
    """Stop a child and wait for it, so it cannot go on working after us."""
    process.terminate()
    try:
        process.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@contextlib.contextmanager
def _exit_on_signal():
    """SIGTERM and SIGHUP leave through SystemExit, so the running child is stopped and cleanup runs."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    signals = (signal.SIGTERM, signal.SIGHUP)

    def leave(signum, _frame):
        for s in signals:
            signal.signal(s, signal.SIG_IGN)   # a second one must not cut the cleanup short
        raise SystemExit(128 + signum)

    before = {s: signal.signal(s, leave) for s in signals}
    try:
        yield
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)


def run_task(task: str, project: Path, **options) -> int:
    """_run_task, stopping the agent when this process is told to stop."""
    with _exit_on_signal():
        return _run_task(task, project, **options)


def _run_task(task: str, project: Path, *, model: str | None = None, json_events: bool = False,
             trust_project: bool = False, stdout=None, session: str | None = None) -> int:
    """Run ``task`` in ``project`` with the agent; its output goes to ``stdout`` (default: ours)."""
    from localcode import __version__
    from localcode.ui import run_dir, ui_binary_path
    from localcode.ui.launch import (_llama_server, _model_alias, _models_dir, _other_windows,
                                     _release_supervisor, _window_lease, attached_config, other_session, owned_config,
                                     runtime_env, start_supervisor, wait_while_loading)
    from localcode.ui.ports import find_running, loaded_model
    ui_bin, server = ui_binary_path(), _llama_server()
    if ui_bin is None or server is None:
        print("localcode run: this install is incomplete. Reinstall with `uv tool install --reinstall localcode`.", file=sys.stderr)
        return 1
    models_dir = _models_dir()
    try:
        alias = _model_alias(model, models_dir)
    except OSError as error:
        print(f"localcode run: {error}", file=sys.stderr)
        return 1
    if model and alias is None:
        print(f"localcode run: no downloaded model named {model!r}", file=sys.stderr)
        return 1
    rd = run_dir()
    rd.mkdir(parents=True, exist_ok=True)
    config_path = rd / f"run-{os.getpid()}.json"
    fmt = ["--format", "json"] if json_events else []

    def call(current: str, env: dict) -> int:
        env["PWD"] = str(project)   # the runtime's non-TUI modes take their directory from PWD
        argv = [str(ui_bin), "run", *fmt, *(["--session", session] if session else []), "-m", f"localcode/{current}", task]
        agent = subprocess.Popen(argv, cwd=str(project), env=env, stdout=stdout, stdin=subprocess.DEVNULL)
        try:
            return agent.wait()
        except BaseException:
            _end(agent, 5)
            raise

    running = find_running()
    if running is not None:
        ctrl, status = running
        if status.get("version") != __version__:
            print("localcode run: LocalCode from an earlier installation is open. Close it, then run again.",
                  file=sys.stderr)
            return 1
        if status.get("state") == "loading":
            print(f"localcode run: waiting for {status.get('model') or 'the model'} to load...", file=sys.stderr)
            status = wait_while_loading(ctrl, status)
        current = loaded_model(status)
        if not current:
            print(f"localcode run: {_load_state(status) or 'LocalCode is open with no model loaded. Pick one with /models.'}",
                  file=sys.stderr)
            return 1
        attached_config(ctrl, status, config_path)
        if alias and alias != current:
            print(f"localcode run: using the open LocalCode's model {current}", file=sys.stderr)
        lease, body = _window_lease(ctrl, "attach")
        if lease == 409:
            config_path.unlink(missing_ok=True)
            print(f"localcode run: {body.get('error') or 'LocalCode is closing. Run again in a moment.'}", file=sys.stderr)
            return 1
        try:
            return call(current, runtime_env(config_path, ctrl, trust_project=trust_project))
        finally:
            if lease == 200:
                _other_windows(ctrl)
            config_path.unlink(missing_ok=True)

    if alias is None:
        alias = _default_alias(models_dir)
    if alias is None:
        print("localcode run: no model is downloaded. Open LocalCode and pick one with /models, "
              "or name a downloaded model with --model.", file=sys.stderr)
        return 1
    try:
        sup, port, ctrl, sup_log = start_supervisor(server, models_dir, alias, trust_project=trust_project)
    except RuntimeError as error:
        print(f"localcode run: {error}", file=sys.stderr)
        return 1
    try:
        print(f"localcode run: loading {alias}...", file=sys.stderr)
        if not owned_config(sup, alias, port, ctrl, models_dir, config_path):
            # Another LocalCode was started at the same moment: use that one.
            if other_session(sup) is not None:
                return _run_task(task, project, model=model, json_events=json_events, trust_project=trust_project, stdout=stdout)
            return 1
        return call(alias, runtime_env(config_path, ctrl, trust_project=trust_project))
    finally:
        _release_supervisor(sup, ctrl)
        sup_log.close()
        config_path.unlink(missing_ok=True)


def _default_alias(models_dir: Path) -> str | None:
    """The model LocalCode would load by itself: the configured one, else an installed catalog model."""
    from localcode.bootstrap import get_model_path
    from localcode.ui.launch import _model_alias
    try:
        path = get_model_path()
        return _model_alias(str(path), models_dir) if path else None
    except Exception:  # noqa: BLE001 - no usable default: the caller asks for --model
        return None


# ---------------------------------------------------------------- MCP (stdio)

PROTOCOL = "2025-06-18"
# Sent to every client on connect; most pass it to their model. Facts only: that model decides what to hand over.
INSTRUCTIONS = (
    "This is LocalCode, a coding agent on the user's Mac that runs a local model. In a folder you name it can read, "
    "search, write and edit files, run commands in a sandbox, search the web and read pages (localcode_task). "
    "It can also just answer a question (ask_local_model). It sees only what you send, not this conversation, plus "
    "the folder's LOCALCODE.md (project notes it reads for every task), and does one task at a time. When you connected: {model} What it can do well depends on the model, so judge each "
    "task by it; every result names the model that did it, and a task id to go on with. "
    "localcode_control: status tells what is loaded now and which other models are downloaded, model loads one.")


def _loaded(status: dict | None) -> str:
    """The loaded model in one sentence, for the model that decides what to send it."""
    if status is None:
        return "LocalCode is closed; a task loads the user's usual model."
    from localcode.ui.ports import loaded_model
    if not loaded_model(status):
        return _load_state(status) or "No model is loaded."
    ctx = int(status.get("ctx") or 0)
    return (f"{status['current']} is loaded" + (f", {ctx // 1024}K context" if ctx else "")
            + (", reads images." if status.get("vision") else ", text only."))


def _instructions() -> str:
    from localcode.ui.ports import find_running
    try:
        running = find_running()
    except Exception:  # noqa: BLE001 - connecting must not fail over this
        running = None
    return INSTRUCTIONS.format(model=_loaded(running[1] if running else None))


TOOLS = [
    {"name": "localcode_task",
     "description": ("Give a task to the LocalCode agent on this Mac, in a folder, with its own tools "
                     "and sandbox and a local model. Returns the agent's final answer. Runs as a chat in the open "
                     "LocalCode window, which asks the person for permissions; with no window open, such steps "
                     "are refused. Can take minutes."),
     "inputSchema": {"type": "object", "required": ["task"], "properties": {
         "task": {"type": "string", "description": "What to do, in plain words"},
         "folder": {"type": "string", "description": "Absolute path of the folder to work in"},
         "continue": {"type": "string", "description": "Task id from an earlier result: go on in that chat, which remembers its work, or answer its question"}}}},
    {"name": "ask_local_model",
     "description": "Ask the model LocalCode has loaded on this Mac a question (no tools, no files). Needs LocalCode open.",
     "inputSchema": {"type": "object", "required": ["prompt"], "properties": {
         "prompt": {"type": "string"}}}},
    # The same actions as the chat's `localcode` tool (plugin/control.ts runs both).
    {"name": "localcode_control",
     "description": ("Control LocalCode itself, not via the shell: find/download/load/delete models, settings, MCPs, "
                     "skills, diagnose, update, menus. status lists names."),
     "inputSchema": {"type": "object", "required": ["action"], "properties": {
         "action": {"type": "string", "enum": ["status", "model", "model_search", "model_download", "model_cancel",
                                               "model_delete", "vision", "thinking", "permissions", "experimental", "mcp_on", "mcp_off",
                                               "mcp_add", "mcp_remove", "skill_on", "skill_off", "diagnose", "update",
                                               "open"]},
         "name": {"type": "string"},
         "value": {"type": "string", "description": "mcp_add: command/URL. model_download: size"}}}},
]


LOAD_WAIT_S = 45   # some MCP clients give a tool call one minute
NO_MODEL = ("LocalCode is open with no model loaded. Load one with localcode_control (action status lists the names, "
            "then action model), or pick one in LocalCode with /models.")


def _load_state(status: dict) -> str:
    """What the open LocalCode's model is doing, when it is not simply loaded or absent."""
    model = status.get("model") or "the model"
    if status.get("state") == "error":
        return f"{model} did not load: {status.get('detail') or 'unknown reason'}"
    if status.get("state") in ("loading", "downloading"):
        pct = status.get("pct")
        return f"{status['state'].capitalize()} {model}" + (f" ({pct:.0f}%)." if isinstance(pct, (int, float)) else "...")
    return ""


def _no_model(status: dict) -> str:
    return _load_state(status) or NO_MODEL


def _wait_loaded(alias: str, before: dict | None, *, sleep=time.sleep, clock=time.monotonic) -> dict:
    """How loading `alias` went. `before` is the status when it was asked for: its old error is not this load's."""
    from localcode.ui.ports import find_running
    end, changed, state = clock() + LOAD_WAIT_S, before is None, ""
    old = (before or {}).get("state"), (before or {}).get("model")
    while clock() < end:
        running = find_running()
        status = running[1] if running else {}
        if status.get("current") == alias and status.get("state") == "ready":
            return _text(f"{alias} is loaded.")
        changed = changed or (bool(status) and (status.get("state"), status.get("model")) != old)
        if changed and status.get("state") == "error" and status.get("model") == alias:
            return _text(_load_state(status), True)
        state = _load_state(status) if changed else ""
        sleep(1)
    return _text(f"{state or f'{alias} is not loaded yet.'} Use localcode_control with action status to check on it.")


def _answer(text: str, model: str | None, *, task: str = "", details: str = "", error: bool = False) -> dict:
    """A model's words, then the facts: which model said them (the person can switch at any time), what the work
    touched, and the id to go on with."""
    result = _text(text, error)
    facts = [f"Model: {model}" if model else "", f"Task: {task} (to go on with it, send it as continue)" if task else "", details]
    if any(facts):
        result["content"].append({"type": "text", "text": "\n".join(fact for fact in facts if fact)})
    return result


def _text(text: str, error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": text}], "isError": error}


def _ask(prompt: str) -> dict:
    from localcode.ui.auth import read_auth_file
    from localcode.ui.http import local_urlopen
    from localcode.ui.ports import find_running, loaded_model
    import urllib.request
    running = find_running()
    if running is None or not loaded_model(running[1]):
        return _text(_no_model(running[1]) if running else "LocalCode is not open. Open it and pick a model first.", True)
    status = running[1]
    port = int(status.get("port") or status.get("inference_port"))
    from localcode.ui import run_dir
    auth = read_auth_file(run_dir())
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {auth[1]}"} if auth else {})}
    body = json.dumps({"model": f"localcode/{status['current']}",
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers=headers)
    try:
        with local_urlopen(req, timeout=600) as r:
            reply = json.loads(r.read().decode())
        return _answer(reply["choices"][0]["message"].get("content") or "", status["current"])
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("localcode").warning("local model did not answer: %s", type(exc).__name__)
        return _text("Could not get an answer from the local model. Try again.", True)


# Puts a question to the person through the MCP client; None when the client cannot (then LocalCode asks itself).
_ask_client = None


def _confirm_in_client(inbox: "_Inbox", stdout, waiting: list):
    """Elicitation (MCP 2025-06-18): the client shows the question to its user, whose answer comes back here."""
    count = 0

    def ask(what: str) -> bool:
        nonlocal count
        count += 1
        key = f"localcode-confirm-{count}"
        stdout.write(json.dumps({"jsonrpc": "2.0", "id": key, "method": "elicitation/create", "params": {
            "message": f"Let LocalCode do this? {what}",
            # No fields: the client shows the question with Accept and Decline, nothing to fill in.
            "requestedSchema": {"type": "object", "properties": {}}}}) + "\n")
        stdout.flush()
        while (message := inbox.get()) is not None:
            if isinstance(message, dict) and message.get("id") == key and "method" not in message:
                # Declined, dismissed and errors are all a no.
                return (message.get("result") or {}).get("action") == "accept"
            if inbox.cancelled:
                return False
            waiting.append(message)
        waiting.append(None)
        return False
    return ask


def _control(arguments: dict) -> dict:
    """One control request, asking the person in the app they are using when that app can ask."""
    request = {k: v for k, v in arguments.items() if k in ("action", "name", "value")}
    if _ask_client is None:
        return _control_once(request)[0]
    result, question = _control_once({**request, "confirm": "client"})
    if not question:
        return result
    if not _ask_client(question):
        return _text("The user said no. Nothing was changed.", True)
    return _control_once({**request, "confirm": "client", "confirmed": question})[0]


def _control_closed(arguments: dict) -> tuple[dict, str]:
    """The same actions on the saved settings, run by the bundled runtime (plugin/control-closed.ts)."""
    from localcode.installed_models import installed
    from localcode.model_files import model_files
    from localcode.ui import plugin_path, run_dir, ui_binary_path
    from localcode.ui.launch import _models_dir
    runtime = ui_binary_path()
    if runtime is None:
        return _text("This install is incomplete. Reinstall with `uv tool install --reinstall localcode`.", True), ""
    work = run_dir()
    work.mkdir(parents=True, exist_ok=True)
    payload = {"request": arguments, "python": sys.executable,
               "models": installed(list(model_files(_models_dir()).values()))}
    try:
        r = subprocess.run([str(runtime), str(plugin_path() / "control-closed.ts")], input=json.dumps(payload),
                           capture_output=True, text=True, timeout=330, cwd=str(work),
                           env={**os.environ, "BUN_BE_BUN": "1"})
        reply = json.loads(r.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        logging.getLogger("localcode").warning("settings change failed: %s", type(exc).__name__)
        return _text("Could not change LocalCode's settings. Try again.", True), ""
    if reply.get("open"):
        _open_window(str(reply["open"]), work)
        return _wait_loaded(str(reply["open"]), None), ""
    return _text(str(reply.get("message") or ""), reply.get("ok") is not True), str(reply.get("confirm") or "")


def _open_window(alias: str, work: Path) -> None:
    """LocalCode in a new terminal window, in the folder the MCP client runs in."""
    import shlex
    folder = Path.cwd() if Path.cwd() != Path("/") else Path.home()
    script = work / "open-localcode.command"
    script.write_text(f"#!/bin/sh\ncd {shlex.quote(str(folder))}\n"
                      f"exec {shlex.quote(sys.executable)} -m localcode --model {shlex.quote(alias)}\n")
    script.chmod(0o700)
    subprocess.run(["/usr/bin/open", str(script)], check=False, capture_output=True)


def _control_once(arguments: dict) -> tuple[dict, str]:
    """(the answer, the question the person has to say yes to first or "")."""
    from localcode.ui import run_dir
    from localcode.ui.auth import control_headers, read_auth_file
    from localcode.ui.http import local_urlopen
    from localcode.ui.ports import find_running
    import urllib.error
    import urllib.request
    running = find_running()
    if running is None:
        return _control_closed(arguments)
    # Another app started this process, so the session's secret is not in its environment: read what the
    # open LocalCode saved. Read for every call, since LocalCode can be restarted while this server runs.
    auth = read_auth_file(run_dir())
    req = urllib.request.Request(f"http://127.0.0.1:{running[0]}/control", data=json.dumps(arguments).encode(),
                                 headers={**control_headers(auth[0] if auth else ""), "Content-Type": "application/json"})
    try:
        with local_urlopen(req, timeout=330) as r:
            reply = json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:
        return _text("The open LocalCode is an older version. Restart it." if exc.code == 404
                     else "LocalCode did not accept the request. Try again.", True), ""
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("localcode").warning("LocalCode did not answer: %s", type(exc).__name__)
        return _text("Could not reach LocalCode. Open it and try again.", True), ""
    message, ok = str(reply.get("message") or ""), reply.get("ok") is True
    switching = re.fullmatch(r"Switching to (\S+) when the current reply ends\.", message)
    if ok and arguments.get("action") == "model" and switching:
        return _wait_loaded(switching[1], running[1]), ""
    if ok and arguments.get("action") == "status":
        message = f"{_loaded(running[1])}\n{message}"
    return _text(message, not ok), str(reply.get("confirm") or "")


def _task_in_window(task: str, project: Path | None, resume: str = "") -> dict | None:
    """Run the task as a chat in the open LocalCode window. None when there is no window that can: it runs by itself."""
    from localcode.ui import run_dir
    from localcode.ui.auth import control_headers, read_auth_file
    from localcode.ui.control_queue import NO_WINDOW
    from localcode.ui.http import local_urlopen
    from localcode.ui.launch import wait_while_loading
    from localcode.ui.ports import find_running, loaded_model
    import urllib.error
    import urllib.request
    running = find_running()
    if running is None:
        return None
    if running[1].get("state") == "loading":
        running = running[0], wait_while_loading(*running, stop=lambda: _inbox is not None and _inbox.cancelled)
    model = loaded_model(running[1])
    if not model:
        return _text(_no_model(running[1]), True)
    auth = read_auth_file(run_dir())
    token = secrets.token_hex(16)

    def request(**body):
        return urllib.request.Request(f"http://127.0.0.1:{running[0]}/control", data=json.dumps(body).encode(),
                                      headers={**control_headers(auth[0] if auth else ""), "Content-Type": "application/json"})

    def stop() -> None:
        with contextlib.suppress(Exception), local_urlopen(request(action="task_cancel", token=token), timeout=5):
            pass
    try:
        def progress() -> str:
            with local_urlopen(request(action="task_progress", token=token), timeout=5) as r:
                now = json.loads(r.read().decode()).get("progress") or {}
            room = f" ({now['tokens'] / 1024:.0f}K of {running[1]['ctx'] / 1024:.0f}K context used)" if now.get("tokens") and running[1].get("ctx") else ""
            return f"{now['text']}{room}" if now.get("text") else ""
        with _stoppable(stop), _reporting(progress), local_urlopen(
                request(action="task", name=str(project or ""), value=task, token=token, **({"resume": resume} if resume else {})),
                timeout=None) as r:   # until it is done or cancelled
            reply = json.loads(r.read().decode())
    except urllib.error.HTTPError:
        return None   # refused before any window saw it
    except Exception as exc:  # noqa: BLE001 - the window may have it already: running it twice would be worse
        if isinstance(getattr(exc, "reason", exc), ConnectionRefusedError):
            return None
        logging.getLogger("localcode").warning("the task's window did not answer: %s", type(exc).__name__)
        return _text("LocalCode stopped answering while the task ran. Check its window.", True)
    message = str(reply.get("message") or "")
    if reply.get("ok") is not True and (message == NO_WINDOW or message.startswith("Unknown action")):
        return None
    return _answer(message, model, task=str(reply.get("task") or ""), details=str(reply.get("details") or ""),
                   error=reply.get("ok") is not True)


class _Work:
    """What a task run by itself did, from the runtime's own events (`run --json`). The window's tasks report the
    same from their chat (plugin/outside-task.ts)."""

    def __init__(self):
        self.started, self.texts, self.tools, self.errors = False, [], [], []

    def add(self, line: str) -> None:
        try:
            event = json.loads(line)
        except ValueError:
            return
        part = event.get("part") or {}
        self.started = True
        if event.get("type") == "text" and (part.get("text") or "").strip():
            self.texts.append(part["text"].strip())
        elif event.get("type") == "tool_use":
            self.tools.append((str(part.get("tool") or ""), part.get("state") or {}))
        elif event.get("type") == "error":
            self.errors.append(str((event.get("error") or {}).get("message") or "The task failed."))

    def now(self) -> str:
        if not self.tools:
            return "working" if self.started else "starting"
        name, state = self.tools[-1]
        about = state.get("input") or {}
        what = next((str(about[k]) for k in ("query", "url", "command", "path", "pattern") if about.get(k)), "")
        return f"step {len(self.tools)} done: {name} {what.splitlines()[0] if what else ''}".strip()

    def details(self) -> str:
        files, commands, pages, failed = {}, [], {}, []
        for name, state in self.tools:
            about, meta, done = state.get("input") or {}, state.get("metadata") or {}, state.get("status") == "completed"
            if done and isinstance(meta.get("files"), list):
                files.update({f.get("file") or f.get("path"): 1 for f in meta["files"] if isinstance(f, dict)})
            elif done and name in ("write", "edit"):
                files[about.get("path")] = 1
            if name == "shell":
                commands.append((str(about.get("command") or "").splitlines() or [""])[0]
                                + (f" (exit {meta['exit']})" if meta.get("exit") else ""))
            if done and name == "webfetch":
                pages[about.get("url")] = 1
            if state.get("status") == "error":
                failed.append(f"{name}: {(str(state.get('error') or '').splitlines() or [''])[0]}")
        lists = (("Files changed", [f for f in files if f]), ("Commands run", commands),
                 ("Pages opened", [p for p in pages if p]), ("Failed steps", failed))
        return "\n".join(f"{title}:\n" + "\n".join(f"- {item}" for item in items) for title, items in lists if items)


def _task(task: str, folder: str, resume: str = "") -> dict:
    project = _project(folder) if folder else None
    if project is None and (folder or not resume):
        return _text(f"Folder not found: {folder}", True)
    shown = _task_in_window(task, project, resume)
    if shown is not None:
        return shown
    if project is None:
        return _text("LocalCode has no window open: send the folder too.", True)
    session = resume or f"ses_{secrets.token_hex(13)}"
    run = subprocess.Popen([sys.executable, "-m", "localcode", "run", "--json", "--dir", str(project), "--session", session, task],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL)
    work, errors = _Work(), []
    reader = threading.Thread(target=lambda: errors.append(run.stderr.read()), daemon=True)   # a full pipe would stop it
    reader.start()
    try:
        with _stoppable(lambda: _end(run, 45)), _reporting(work.now):   # it stops its agent and its model first
            for line in run.stdout:
                work.add(line)
            run.wait()
    except BaseException:
        _end(run, 45)
        raise
    reader.join()
    stderr = "".join(errors)
    if run.returncode != 0:
        if "no model loaded" in (stderr or ""):
            from localcode.ui.ports import find_running
            return _text(_no_model((find_running() or (0, {}))[1]), True)
        why = "\n".join(work.errors) or stderr.strip()[-2000:] or "The task failed."
        wrote = "\n\n".join(work.texts)
        return _answer(why + (f"\n\nWhat it wrote before that:\n{wrote}" if wrote else ""), None,
                       task=session if work.started else "", details=work.details(), error=True)
    loaded = re.search(r"localcode run: loading (\S+?)\.\.\.", stderr or "")   # this run's own model (no window open)
    return _answer(work.texts[-1] if work.texts else "(the agent finished without a written answer)",
                   loaded[1] if loaded else None, task=session, details=work.details())


def handle(message: dict) -> dict | None:
    """One JSON-RPC message in, its response out (None for a notification)."""
    method, mid = message.get("method"), message.get("id")
    if mid is None:
        return None
    if method == "initialize":
        from localcode import __version__
        result = {"protocolVersion": (message.get("params") or {}).get("protocolVersion") or PROTOCOL,
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "localcode", "version": __version__},
                  "instructions": _instructions()}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = message.get("params") or {}
        name, arguments = params.get("name"), params.get("arguments") or {}
        if name == "localcode_task":
            result = _task(str(arguments.get("task") or ""), str(arguments.get("folder") or ""), str(arguments.get("continue") or ""))
        elif name == "ask_local_model":
            result = _ask(str(arguments.get("prompt") or ""))
        elif name == "localcode_control":
            result = _control(arguments if isinstance(arguments, dict) else {})
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"Unknown tool {name}"}}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def mcp_serve(stdin=None, stdout=None) -> int:
    """Newline-delimited JSON-RPC on stdin/stdout (the MCP stdio transport). Calls run one at a time."""
    with _exit_on_signal():
        return _mcp_loop(stdin or sys.stdin, stdout or sys.stdout)


class _Inbox:
    """The client's messages. Read on a thread, so a cancellation is heard while a call is still running."""

    def __init__(self, stdin):
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._call = None            # id of the running call
        self._stop = None            # how to stop what it started
        self.cancelled = False
        threading.Thread(target=self._read, args=(stdin,), daemon=True).start()

    def _read(self, stdin) -> None:
        for line in iter(stdin.readline, ""):
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except ValueError:
                message = ValueError
            if isinstance(message, dict) and message.get("method") == "notifications/cancelled":
                self._cancel((message.get("params") or {}).get("requestId"))
            self._queue.put(message)
        self._queue.put(None)

    def get(self):
        """The next message, ValueError for one that is not JSON, None at the end."""
        return self._queue.get()

    def begin(self, call) -> None:
        with self._lock:
            self._call, self._stop, self.cancelled = call, None, False

    def _cancel(self, call) -> None:
        with self._lock:
            if call is None or call != self._call:
                return
            self.cancelled, stop = True, self._stop
        if stop is not None:
            stop()

    @contextlib.contextmanager
    def stoppable(self, stop):
        """`stop` ends what the running call started, when the client cancels it or this process is told to stop."""
        with self._lock:
            self._stop, late = stop, self.cancelled
        if late:
            stop()
        try:
            yield
        except BaseException:
            stop()
            raise
        finally:
            with self._lock:
                self._stop = None


_inbox: _Inbox | None = None


# Sends one progress line to the client for the running call; None when it did not ask for progress.
_report = None


@contextlib.contextmanager
def _reporting(read):
    """While the block runs, tell the client what `read` says, each time it changes (MCP progress)."""
    if _report is None:
        yield
        return
    done = threading.Event()

    def watch() -> None:
        last = ""
        while not done.wait(2):
            with contextlib.suppress(Exception):
                now = read()
                if now and now != last and not done.is_set():
                    last = now
                    _report(now)
    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join(10)   # nothing is written after the answer


def _reporter(message: dict, stdout):
    token = ((message.get("params") or {}).get("_meta") or {}).get("progressToken")
    if token is None:
        return None
    count = 0

    def report(text: str) -> None:
        nonlocal count
        count += 1
        stdout.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/progress",
                                 "params": {"progressToken": token, "progress": count, "message": text}}) + "\n")
        stdout.flush()
    return report


def _stoppable(stop):
    return _inbox.stoppable(stop) if _inbox is not None else contextlib.nullcontext()


def _mcp_loop(stdin, stdout) -> int:
    global _ask_client, _inbox, _report
    _ask_client, _inbox = None, _Inbox(stdin)
    waiting: list = []   # messages that arrived while the person was being asked
    while True:
        message = waiting.pop(0) if waiting else _inbox.get()
        if message is None:
            return 0
        if message is ValueError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            if isinstance(message, dict) and message.get("method") == "initialize":
                able = ((message.get("params") or {}).get("capabilities") or {}).get("elicitation")
                # An empty object means forms; a client that only opens links cannot ask this.
                forms = isinstance(able, dict) and (not able or "form" in able)
                _ask_client = _confirm_in_client(_inbox, stdout, waiting) if forms else None
            _inbox.begin(message.get("id") if isinstance(message, dict) else None)
            _report = _reporter(message, stdout) if isinstance(message, dict) else None
            reply = handle(message) if isinstance(message, dict) else None
            if _inbox.cancelled:
                reply = None   # the client no longer waits for it
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()
