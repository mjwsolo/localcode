"""Launch the default localcode interface.

  free ports  →  supervisor (owns llama-server, serves the picker API)
  →  a config file in the run dir points the runtime at that server and loads
     the LocalCode plugin directory  →  run the bundled UI binary in the project.

Nothing is written into the user's project. The runtime's own XDG dirs are
~/.*/localcode-agent. Network use is limited to features the user asks for.
"""
from __future__ import annotations

import json
import os
import sqlite3
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from localcode.ui.context_budget import reply_reserve
from localcode.ui.http import bypass_local_proxies, local_urlopen
from pathlib import Path
from urllib.parse import quote

from localcode.ui import plugin_path, run_dir, ui_binary_path
from localcode.ui.auth import KEY_ENV, TOKEN_ENV, control_headers, new_secret, read_auth_file, server_key
from localcode.ui.context_budget import TOOL_PREVIEW_BYTES
from localcode.ui.ports import choose_ports, find_running, loaded_model

# The supervisor owns the load timeout (it watches the load progress and gives
# up on a stall). The launcher only gives up when the supervisor itself stops
# answering for this long, or exits.
WAIT_S = 120


def _shutdown_supervisor(process) -> None:
    """Allow the guarded model shutdown and kill/reap before forcing exit."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=35)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _window_lease(ctrl: int, action: str, timeout: float = 3.0) -> tuple[int, dict]:
    """POST /windows/<action> for this process. Returns (HTTP status, body); status 0
    when the supervisor did not answer."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{ctrl}/windows/{action}", data=json.dumps({"pid": os.getpid()}).encode(),
        headers={**control_headers(), "Content-Type": "application/json"}, method="POST")
    try:
        with local_urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as error:
        try:
            body = json.load(error)
        except Exception:  # noqa: BLE001
            body = {}
        return error.code, body if isinstance(body, dict) else {}
    except Exception:  # noqa: BLE001
        return 0, {}


def _other_windows(ctrl: int) -> int:
    """Release this window's lease; how many other windows still use the model.
    0 when the supervisor cannot say, so the caller stops it as before."""
    status, body = _window_lease(ctrl, "detach")
    try:
        return int(body.get("remaining") or 0) if status == 200 else 0
    except (TypeError, ValueError):
        return 0


def _release_supervisor(process, ctrl: int) -> bool:
    """The window that started the supervisor is closing: stop it unless other
    windows still use its model (the last of them stops it). True when stopped."""
    if process.poll() is None and _other_windows(ctrl) > 0:
        return False
    _shutdown_supervisor(process)
    return True


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:
        return False


def _model_alias(model: str | None, directory: Path) -> str | None:
    if not model:
        return None
    from localcode.models_catalog import REPLACED_FILES, by_key
    from localcode.model_files import find_model
    raw = model.strip()
    choice = by_key(raw)
    filename = choice.filename if choice else Path(raw).name
    if not filename.endswith('.gguf'):
        filename += '.gguf'
    explicit = Path(raw).expanduser()
    from localcode.split_gguf import display_alias, is_shard, link_split, resolve_model_path
    existing = explicit if explicit.is_file() else find_model(filename, directory)
    if existing is None and raw in REPLACED_FILES:
        existing = find_model(REPLACED_FILES[raw], directory)
    if existing is None:
        # A split quant is named by its alias (flint-BF16); load its first shard.
        split = resolve_model_path(directory, filename.removesuffix('.gguf'))
        existing = split if split.is_file() else None
    if existing is None:
        return None
    target = directory / existing.name
    if explicit.is_file() and target.exists() and not _same_file(target, existing):
        raise OSError(f"{existing} has the same file name as {target}, a different model in the models folder; "
                      "rename one of them")
    directory.mkdir(parents=True, exist_ok=True)
    if is_shard(existing.name):
        link_split(existing, directory)
    elif not target.is_file():
        target.symlink_to(existing.resolve())
    return display_alias(existing.name)


def _models_dir() -> Path:
    """Where GGUFs live: LOCALCODE_MODEL_DIR (the documented override, also
    honoured by config), LOCALCODE_MODELS_DIR (the older launcher name), else
    the configured/default directory."""
    from localcode.models_catalog import model_dir
    env = os.environ.get("LOCALCODE_MODEL_DIR") or os.environ.get("LOCALCODE_MODELS_DIR")
    return Path(env).expanduser() if env else model_dir()


def _llama_server() -> Path | None:
    env = os.environ.get("LOCALCODE_LLAMA_SERVER")
    if env:
        p = Path(env).expanduser()
        return p if p.is_file() else None
    from localcode.bootstrap import _turboquant_binary_path
    return _turboquant_binary_path()


def _get_json(url: str, timeout: float = 1.0) -> dict | None:
    """GET a control-API route with the session token."""
    try:
        req = urllib.request.Request(url, headers=control_headers())
        with local_urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except Exception:  # noqa: BLE001
        return None


def _ok(url: str) -> bool:
    try:
        req = urllib.request.Request(url, headers=control_headers())
        with local_urlopen(req, timeout=1.0):
            return True
    except Exception:  # noqa: BLE001
        return False


def _wait_ready(sup, ready_url: str, status_url: str, rd: Path, *, stall_s: float | None = None,
                clock=time.monotonic, sleep=time.sleep, stop=None) -> bool:
    """Wait for ``ready_url`` while the supervisor shows it is still working.

    No fixed deadline: a large model can load for many minutes, and the
    supervisor already stops a load that stops progressing. Waiting ends when
    the URL answers, the supervisor exits or reports an error, or the
    supervisor has not answered /status for ``stall_s``, or ``stop()`` is true."""
    stall_s = WAIT_S if stall_s is None else stall_s
    last = clock()
    while not _ok(ready_url):
        if stop is not None and stop():
            return False
        if sup.poll() is not None:
            from localcode.ui.supervisor import ALREADY_RUNNING
            if sup.poll() == ALREADY_RUNNING:
                return False   # the caller joins the other one (other_session)
            print("localcode: could not start the model server. Run localcode again. If it keeps happening, localcode doctor --report saves a report.", file=sys.stderr)
            return False
        status = _get_json(status_url)
        now = clock()
        if status is not None:
            last = now
            if status.get("state") == "error":
                detail = status.get("detail") or "the model failed to load"
                print(f"localcode: {detail}", file=sys.stderr)
                return False
        elif now - last > stall_s:
            print("localcode: timed out waiting for the model server", file=sys.stderr)
            return False
        sleep(0.5)
    return True


def _context_size(models_dir: Path, ctrl: int) -> int:
    status = _get_json(f"http://127.0.0.1:{ctrl}/status")
    try:
        ctx = int((status or {}).get("ctx") or 0)
    except (TypeError, ValueError):
        ctx = 0
    if ctx:
        return ctx
    try:
        from localcode.ui.server_cmd import context_size
        return context_size(str(models_dir / "x.gguf"))
    except Exception:  # noqa: BLE001
        # No server and no runtime gateway to ask: the same policy knob the
        # gateway starts from, never a literal token count.
        try:
            from localcode.config import load_config
            return max(2048, int(load_config().runtime.max_context_chars) // 4)
        except Exception:  # noqa: BLE001
            return 2048


def _external_directory_rules() -> list[dict]:
    """Ask before touching anything outside the project, as opencode v1 did.

    Upstream v2 stopped asking by default; a local agent writing to arbitrary
    paths without a prompt is not acceptable here. The runtime's own output,
    temp and config folders stay allowed so saved tool output can be read back.
    """
    import tempfile

    home = Path.home()
    data = Path(os.environ.get("XDG_DATA_HOME") or home / ".local" / "share") / "localcode-agent"
    tmp = Path(tempfile.gettempdir()) / "localcode-agent"
    # Not LocalCode's own settings folder: a file tool allowed there could switch the shell
    # sandbox off in cli.json, and the next command would run without it.
    allowed = [data / "shell" / "*" / "*", data / "tool-output" / "*", tmp / "*"]
    # The runtime compares canonical paths (/var -> /private/var on macOS).
    allowed += [Path(os.path.realpath(p.parent)) / p.name for p in allowed]
    return [{"action": "external_directory", "resource": "*", "effect": "ask"}] + [
        {"action": "external_directory", "resource": str(p), "effect": "allow"} for p in dict.fromkeys(allowed)
    ]


# Package installs download and run code from the internet: they always ask first,
# whatever the prompt says (a model ran `python3 -m pip install` despite an
# "ask before installing" rule). Project dependency commands (npm install, uv sync)
# are ordinary coding and stay as they are.
INSTALL_COMMANDS = (
    "pip install *", "pip3 install *", "* -m pip install *", "uv pip install *", "uv tool install *",
    "pipx install *", "brew install *", "brew reinstall *", "npm install -g *", "npm i -g *",
    "npm install --global *", "cargo install *", "gem install *", "go install *",
)


def _install_rules() -> list[dict]:
    return [{"action": "shell", "resource": cmd, "effect": "ask"} for cmd in INSTALL_COMMANDS]


def write_config(path: Path, *, port: int, ctx: int, alias: str | None) -> None:
    """The runtime config for this session, in the runtime's own (v2) schema.
    Provider = the local server only; capabilities are explicit so no cloud
    default leaks in. With no model yet a hidden template entry carries the
    wiring; the runtime's LocalCode provider synthesizes the real alias from it
    once a model is loaded."""
    model_key = alias or "__pending__"
    cfg: dict = {
        "$schema": "https://localcode.dev/schema/config.json",
        "providers": {
            "localcode": {
                "name": "localcode",
                "package": "aisdk:@ai-sdk/openai-compatible",
                "settings": {"baseURL": f"http://127.0.0.1:{port}/v1", "apiKey": server_key() or "local"},
                "models": {
                    model_key: {
                        "name": alias or "no model loaded",
                        "capabilities": {"tools": True, "input": ["text"], "output": ["text"], "temperature": True},
                        # A reply may use all the room left in the context, as in Codex;
                        # the runtime stops one that only repeats itself. Compaction starts
                        # at the input limit (no buffer is configured), leaving room for
                        # one ordinary reply. Once the supervisor reports its measured
                        # budget, the runtime uses that.
                        "limit": {"context": ctx, "output": ctx,
                                  **({"input": ctx - reply_reserve(ctx)} if ctx > 0 else {})},
                    }
                },
            }
        },
        # Only the local provider may be used.
        "policies": [
            {"action": "provider.use", "resource": "*", "effect": "deny"},
            {"action": "provider.use", "resource": "localcode", "effect": "allow"},
        ],
        # The supervisor's /status budget already includes the headroom one step
        # can add (ui/context_budget.step_reserve), and the provider sets it as
        # the model's input limit; a second reserve here would double-count.
        "compaction": {"buffer": 0},
        # The runtime saves the complete result to disk and exposes its path.
        # Keep the preview affordable, including on small context windows.
        "tool_output": {"max_bytes": max(4096, min(TOOL_PREVIEW_BYTES, ctx)), "max_lines": 400},
        # No subagents, and no code mode: the model calls each tool directly
        # (code mode's catalog and execute tool would cost every request).
        "permissions": [
            {"action": "subagent", "resource": "*", "effect": "deny"},
            {"action": "execute", "resource": "*", "effect": "deny"},
            # A third identical tool call in one step asks first, as opencode v1 did.
            {"action": "doom_loop", "resource": "*", "effect": "ask"},
            # A command the shell sandbox blocked runs outside it only with a person's yes.
            {"action": "shell.unsandboxed", "resource": "*", "effect": "ask"},
            *_external_directory_rules(),
            *_install_rules(),
            # Protected and secret paths (shell startup files, LocalCode's settings, .git,
            # .mcp.json, localcode.json, credentials) always ask a person. Without this rule
            # the agent's default allow answered the runtime's edit.protected request, so a
            # write to .git/hooks inside the project went through. Last, so it wins.
            {"action": "edit.protected", "resource": "*", "effect": "ask"},
        ],
        "agents": {"plan": {"disabled": True}},
        # The runtime would run the project's own formatter (prettier, biome, ruff) after
        # every edit, outside the shell sandbox; a sandboxed command could plant one.
        # The model formats through the shell, inside the sandbox.
        "formatter": False,
        # Language servers stay off: with them on, coding evals scored lower
        # and edits failed more often, while startup and memory cost rose.
        "lsp": False,
        # The plugin directory: server.ts runs in the agent, tui.ts in the terminal UI.
        "plugins": [str(plugin_path())],
        "share": "disabled",
        "update": "disable",
    }
    if alias:
        cfg["model"] = {"providerID": "localcode", "model": alias}
    _add_plugins(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2))
    os.replace(tmp, path)


def _add_plugins(cfg: dict) -> None:
    """Reserve the managed MCP server for live toggling. A disabled entry
    starts no process. Keep edit.protected last, even after connecting."""
    from localcode import addons
    try:
        server = addons.mcp_server(register=True)
    except Exception:  # noqa: BLE001 - a broken plugin must never stop LocalCode starting
        server = None
    if server is None:
        return
    cfg.setdefault("mcp", {}).setdefault("servers", {})[addons.SERVER] = server
    rules = cfg["permissions"]
    rules[-1:-1] = addons.permission_rules()


def _resume_args(resume: str | None) -> list[str]:
    if not resume:
        return []
    return ["--continue"] if resume == "last" else ["--session", resume]


def _saved_session(session_id: str) -> tuple[str, Path] | None:
    """Find the project recorded for a session in the local runtime database."""
    if session_id != "last" and not session_id.startswith("ses_"):
        return None
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    for db in (data_home / "localcode-agent" / "opencode.db",
               data_home / "localcode-agent" / "opencode-localcode.db"):
        if not db.is_file():
            continue
        # session_v2 is the current runtime's table; `session` is an older
        # database the runtime has not opened (and migrated) yet.
        for table in ("session_v2", "session"):
            try:
                with sqlite3.connect(f"file:{quote(str(db))}?mode=ro", uri=True) as conn:
                    if session_id == "last":
                        # Skip new empty tabs, archived sessions and background subagents.
                        message = "session_message" if table == "session_v2" else "message"
                        row = conn.execute(f"""
                            SELECT s.id, s.directory FROM {table} s
                            WHERE s.parent_id IS NULL AND s.time_archived IS NULL
                              AND EXISTS (SELECT 1 FROM {message} m WHERE m.session_id = s.id)
                            ORDER BY s.time_updated DESC, s.id DESC LIMIT 1
                        """).fetchone()
                    else:
                        row = conn.execute(f"SELECT id, directory FROM {table} WHERE id = ?", (session_id,)).fetchone()
            except sqlite3.Error:
                continue
            if row and row[1]:
                directory = Path(row[1]).expanduser()
                if directory.is_dir():
                    return row[0], directory.resolve()
    return None


def _session_directory(session_id: str) -> Path | None:
    match = _saved_session(session_id)
    return match[1] if match else None


def runtime_env(config_path: Path, ctrl: int, *, trust_project: bool = False) -> dict[str, str]:
    """Project configuration can execute code before tool permissions apply."""
    env = dict(os.environ)
    env["LOCALCODE_CONTEXT"] = "minimal"   # the UI runtime reads it: the small startup prompt, always
    bypass_local_proxies(env)
    env["LOCALCODE_CONTROL_URL"] = f"http://127.0.0.1:{ctrl}"
    env["LOCALCODE_CONFIG"] = str(config_path)
    # The footer shows the installed version, rc included; the UI binary only carries the base version.
    from localcode import __version__

    env["LOCALCODE_VERSION"] = __version__
    env["LOCALCODE_DIAGNOSTIC_PYTHON"] = sys.executable
    # The branded alias takes precedence in the fork. Set both explicitly so
    # an inherited alias cannot accidentally reopen project code loading.
    disabled = "0" if trust_project else "1"
    # Language servers are off; this also keeps any from downloading.
    env.setdefault("OPENCODE_DISABLE_LSP_DOWNLOAD", "1")
    env["LOCALCODE_DISABLE_PROJECT_CONFIG"] = disabled
    env["OPENCODE_DISABLE_PROJECT_CONFIG"] = disabled
    # Claude Code's skill directories (~/.claude/skills, <project>/.claude/skills)
    # are written for Claude and listed in full in every request's system
    # prompt: one install put 63 of them (~12k tokens) in front of a 12B
    # model on every session. Local models keep their own skill dirs
    # (.localcode-agent/skills, ~/.agents/skills, config `skills.paths`).
    # Set OPENCODE_DISABLE_CLAUDE_CODE_SKILLS=0 to opt back in.
    env.setdefault("OPENCODE_DISABLE_CLAUDE_CODE_SKILLS", "1")
    return env


MCP_HELP = """usage: localcode mcp <add|remove|list|auth|logout|import> [args] [--trust-project]

Manage the MCP servers the agent can use. The commands are the runtime's own:
  add       localcode mcp add <name> -- <command> [args...]   (a local server)
            localcode mcp add <name> --url <url>              (a remote server)
            writes the server into this project's localcode.json; add --global
            to write it into your user config so it loads in every project
  remove    localcode mcp remove <name> [--global]   delete a server from the config
  list      servers and their status (OAuth state for remote servers)
  auth      sign in to a remote server that uses OAuth: localcode mcp auth <name>
  logout    forget a remote server's OAuth tokens
  import    copy MCP servers and skills from Claude Code, Codex or Cursor; asks
            first; imported servers start switched on: localcode mcp import --help
  serve     run LocalCode itself as a stdio MCP server for another agent
            (tools: localcode_task, ask_local_model). Claude Code:
            claude mcp add localcode -- localcode mcp serve

Servers declared in the project's localcode.json load only when you launch
with --trust-project (project configuration can run code). Pass the same flag
here to see them in `list`. Servers in ~/.config/localcode-agent/localcode.json
always load. In a session, /mcps toggles servers on and off.
"""

PROJECT_CONFIGS = (
    "localcode.json", "localcode.jsonc", ".localcode-agent/localcode.json", ".localcode-agent/localcode.jsonc",
    "opencode.json", "opencode.jsonc", ".opencode/opencode.json", ".opencode/opencode.jsonc",
)


def _mcp_server_names(mcp: object) -> list[str]:
    """Server names in an `mcp` block: `mcp.servers` (current) or flat entries (legacy)."""
    if not isinstance(mcp, dict):
        return []
    names = set(mcp["servers"]) if isinstance(mcp.get("servers"), dict) else set()
    names.update(name for name, value in mcp.items()
                 if name not in {"servers", "timeout"} and isinstance(value, dict))
    return sorted(names)


def _strip_jsonc_comments(text: str) -> str:
    """Drop // and /* */ comments outside strings; a "//" inside a URL stays."""
    out: list[str] = []
    i, n, in_str = 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
            continue
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 1
        else:
            out.append(c)
        i += 1
    return "".join(out)


def _project_mcp_names(project_dir: Path) -> list[str]:
    """Server names declared in the project's own config files, if any."""
    names: set[str] = set()
    for name in PROJECT_CONFIGS:
        f = project_dir / name
        if not f.is_file():
            continue
        try:
            data = json.loads(_strip_jsonc_comments(f.read_text()))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            names.update(_mcp_server_names(data.get("mcp")))
    return sorted(names)


def _remove_from_config(file: Path, name: str) -> bool:
    """Delete server `name` from one config file (flat or mcp.servers layout).
    Only that entry changes; the rest of the file is rewritten as JSON, so a
    .jsonc file loses its comments."""
    try:
        data = json.loads(_strip_jsonc_comments(file.read_text()))
    except (OSError, ValueError):
        return False
    mcp = data.get("mcp") if isinstance(data, dict) else None
    if not isinstance(mcp, dict):
        return False
    holder = None
    if name not in {"servers", "timeout"} and isinstance(mcp.get(name), dict):
        holder = mcp
    elif isinstance(mcp.get("servers"), dict) and isinstance(mcp["servers"].get(name), dict):
        holder = mcp["servers"]
    if holder is None:
        return False
    del holder[name]
    tmp = file.with_name(f".{file.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, file)
    return True


def mcp_remove(args: list[str]) -> int:
    """`localcode mcp remove <name> [--global]`: the runtime has no remove command."""
    glob = "--global" in args
    names = [a for a in args if not a.startswith("-")]
    if len(names) != 1:
        print("usage: localcode mcp remove <name> [--global]", file=sys.stderr)
        return 2
    name = names[0]
    if glob:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "localcode-agent"
        files = [base / "localcode.json", base / "localcode.jsonc"]
    else:
        files = [Path.cwd() / n for n in PROJECT_CONFIGS]
    for f in files:
        if f.is_file() and _remove_from_config(f, name):
            print(f"Removed {name} from {f.name}.")
            return 0
    where = "your user config" if glob else "this project's config"
    hint = "" if glob else " Use --global for a server in your user config."
    print(f"localcode: no MCP server named {name} in {where}.{hint}", file=sys.stderr)
    return 1


def mcp_main(argv: list[str]) -> int:
    """`localcode mcp ...`: run the runtime's own MCP commands with this
    install's config and trust environment, so a user never edits JSON by hand
    to add a server."""
    args = list(argv)
    trust = "--trust-project" in args
    args = [a for a in args if a != "--trust-project"]
    if not args or args[0] in {"-h", "--help", "help"}:
        print(MCP_HELP, end="")
        return 0
    if args[0] == "import":
        from ..importer import cli_main
        return cli_main(args[1:])
    if args[0] in {"remove", "rm"}:
        return mcp_remove(args[1:])
    ui_bin = ui_binary_path()
    if ui_bin is None:
        print("localcode: the UI binary is missing from this install. Reinstall with `uv tool install --reinstall localcode`.", file=sys.stderr)
        return 1
    project_dir = Path.cwd()
    rd = run_dir()
    rd.mkdir(parents=True, exist_ok=True)
    config_path = rd / f"mcp-{os.getpid()}.json"
    # No model is involved; the session config only carries the provider wiring
    # the runtime expects to find, plus the plugin, and is removed afterwards.
    write_config(config_path, port=0, ctx=0, alias=None)
    env = runtime_env(config_path, 0, trust_project=trust)
    before = set(_project_mcp_names(project_dir))
    try:
        code = subprocess.call([str(ui_bin), "mcp", *args], cwd=str(project_dir), env=env)
    finally:
        try:
            config_path.unlink()
        except OSError:
            pass
    after = _project_mcp_names(project_dir)
    added = [n for n in after if n not in before]
    if args[0] == "add" and added:
        print(f"localcode: {', '.join(added)} is declared in this project's localcode.json. "
              "Project servers load only when you launch with `localcode --trust-project`; "
              "for every project, add it to your user config instead (localcode mcp add --global ...).",
              file=sys.stderr)
    elif args[0] == "list" and after and not trust:
        print(f"localcode: this project also declares {', '.join(after)}; they are hidden here and in sessions "
              "until you pass --trust-project.", file=sys.stderr)
    return code


def attached_config(ctrl: int, status: dict, config_path: Path) -> str | None:
    """Join the session a running supervisor serves: take its secrets from the
    run directory and write a runtime config for its model. Returns the model
    it has loaded (None when idle)."""
    # The running session's secrets, left owner-only in the run directory.
    auth = read_auth_file(run_dir())
    if auth:
        os.environ[TOKEN_ENV], os.environ[KEY_ENV] = auth
    port = int(status.get("inference_port") or status["port"])
    try:
        ctx = int(status.get("ctx") or 0)
    except (TypeError, ValueError):
        ctx = 0
    if not ctx:
        ctx = _context_size(_models_dir(), ctrl)
    current = loaded_model(status)
    write_config(config_path, port=port, ctx=ctx, alias=current)
    return current


def wait_while_loading(ctrl: int, status: dict, *, stop=None, sleep=time.sleep) -> dict:
    """/status once the open LocalCode has finished loading a model, or failed to. The supervisor ends a
    load that stops progressing, so there is no deadline here; a supervisor that is gone ends the wait."""
    from localcode.ui.ports import _checked_status
    while status.get("state") == "loading" and not (stop is not None and stop()):
        sleep(0.5)
        answered = _checked_status(ctrl)
        if answered is None:
            return {**status, "state": "error", "current": None, "detail": "LocalCode closed while it was loading the model."}
        status = answered[1]
    return status


def other_session(sup) -> tuple[int, dict] | None:
    """The LocalCode that was started at the same moment as ours and won: our supervisor leaves at once
    (see supervisor.main), before or after the other one can be found."""
    from localcode.ui.supervisor import ALREADY_RUNNING
    if sup.poll() != ALREADY_RUNNING:
        return None
    for _ in range(40):
        found = find_running()
        if found is not None:
            return found
        time.sleep(0.25)
    return None


def start_supervisor(server: Path, models_dir: Path, alias: str | None, *,
                     trust_project: bool = False) -> tuple[subprocess.Popen, int, int, object]:
    """Start a supervisor for this user with fresh session secrets.

    Returns (process, model port, control port, its open log file). Raises
    RuntimeError when no ports are free or one is already running. The
    calling process holds the supervisor's first window lease (its parent)."""
    port, ctrl = choose_ports()
    # Fresh secrets for this session; the supervisor and the UI inherit them.
    os.environ[TOKEN_ENV] = new_secret()
    os.environ[KEY_ENV] = new_secret()
    # The supervisor's load_config() must honour --trust-project like the UI does
    # (config.project_trusted reads this; runtime_env sets the same value for the UI).
    os.environ["LOCALCODE_DISABLE_PROJECT_CONFIG"] = "0" if trust_project else "1"

    rd = run_dir()
    rd.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(rd, 0o700)   # server.log, warm-up token files and auth.json live here
    except OSError:
        pass
    from localcode.ui.log_rotation import rotate
    rotate(rd / "supervisor.log")
    sup_log = (rd / "supervisor.log").open("ab")
    sup = subprocess.Popen(
        [sys.executable, "-m", "localcode.ui.supervisor",
         "--model", alias or "", "--port", str(port), "--control-port", str(ctrl),
         "--server", str(server), "--models-dir", str(models_dir), "--parent-pid", str(os.getpid())],
        stdout=sup_log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        # Its own session: closing this terminal or Ctrl-C here must not signal a
        # model other windows still use. The caller decides when to stop it, and
        # the supervisor stops by itself if its parent dies without cleaning up.
        start_new_session=True,
    )
    return sup, port, ctrl, sup_log


def owned_config(sup, alias: str | None, port: int, ctrl: int, models_dir: Path,
                 config_path: Path, stop=None) -> bool:
    """Wait for a supervisor this process started (and its model, when one was
    named), then write the runtime config for it. False, with the reason
    printed, when it failed."""
    rd = run_dir()
    ready_url = f"http://127.0.0.1:{port}/health" if alias else f"http://127.0.0.1:{ctrl}/status"
    if not _wait_ready(sup, ready_url, f"http://127.0.0.1:{ctrl}/status", rd, stop=stop):
        return False
    status = _get_json(f"http://127.0.0.1:{ctrl}/status", timeout=2)
    if not status or not status.get("inference_port"):
        print("localcode: could not discover the model endpoint; relaunch LocalCode", file=sys.stderr)
        return False
    ctx = _context_size(models_dir, ctrl)
    write_config(config_path, port=int(status["inference_port"]), ctx=ctx, alias=alias)
    return True


def attach(ctrl: int, status: dict, ui_bin: Path, project_dir: Path, alias: str | None,
           resume: str | None = None, *, trust_project: bool = False) -> int:
    """Open another UI window on the model server a running session owns."""
    rd = run_dir()
    rd.mkdir(parents=True, exist_ok=True)
    config_path = rd / f"session-{os.getpid()}.json"
    if status.get("state") == "loading":
        print(f"localcode: waiting for {status.get('model') or 'the model'} to load in the other window...", file=sys.stderr)
        status = wait_while_loading(ctrl, status)
    current = attached_config(ctrl, status, config_path)
    if alias and current and alias != current:
        print(f"localcode: attaching to the running session's model {current}; use /models there to switch.",
              file=sys.stderr)
    elif alias and not current:
        print(f"localcode: the running session has no model loaded, so --model {alias} was not applied; "
              "pick one with /models.", file=sys.stderr)
    env = runtime_env(config_path, ctrl, trust_project=trust_project)
    env["PWD"] = str(project_dir)   # the runtime's non-TUI modes take their directory from PWD
    argv = [str(ui_bin)] + (["-m", f"localcode/{current}"] if current else []) + _resume_args(resume)
    # Hold a lease so the window that started the model can close without
    # stopping it under this one. The supervisor drops the lease by itself if
    # this process dies without releasing it.
    lease, body = _window_lease(ctrl, "attach")
    if lease == 409:
        config_path.unlink(missing_ok=True)
        print(f"localcode: {body.get('error') or 'the running session is closing; launch again in a moment.'}",
              file=sys.stderr)
        return 1
    try:
        return subprocess.call(argv, cwd=str(project_dir), env=env)
    finally:
        if lease == 200:
            _other_windows(ctrl)
        try:
            config_path.unlink()
        except OSError:
            pass


def main(model: str | None = None, project: str | None = None,
         resume: str | None = None, *, trust_project: bool = False) -> int:
    ui_bin = ui_binary_path()
    if ui_bin is None:
        print("localcode: the UI binary is missing from this install. "
              "Reinstall with `uv tool install --reinstall localcode`.",
              file=sys.stderr)
        return 1
    server = _llama_server()
    if server is None:
        print("localcode: bundled llama-server not found (broken install). Reinstall with `uv tool install --reinstall localcode`.",
              file=sys.stderr)
        return 1
    models_dir = _models_dir()
    try:
        alias = _model_alias(model, models_dir)
    except OSError as error:
        print(f"localcode: could not use the existing model: {error}", file=sys.stderr)
        return 1
    if model and alias is None:
        print(f"localcode: no downloaded model named {model!r} in the model folders; opening the picker instead.",
              file=sys.stderr)
    if resume == "last" and not project and not trust_project:
        # The UI's --continue only searches cwd. Resolve the exact chat first.
        saved = _saved_session("last")
        if not saved:
            print("localcode: no chats to resume yet. Run localcode to start one.", file=sys.stderr)
            return 1
        resume, project_dir = saved
    else:
        project_dir = Path(project).expanduser().resolve() if project else (
            _session_directory(resume) if resume and resume != "last" else None
        ) or Path.cwd()

    # A session already open in another terminal: attach to its model server
    # instead of refusing. One llama-server per machine, any number of windows.
    running = find_running()
    if running is not None:
        from localcode import __version__
        if running[1].get("version") != __version__:
            print(f"localcode: a service from an earlier installation is still running. "
                  f"Exit LocalCode in its open terminals, then launch again to use {__version__}.",
                  file=sys.stderr)
            return 1
        return attach(running[0], running[1], ui_bin, project_dir, alias, resume,
                      trust_project=trust_project)

    try:
        sup, port, ctrl, sup_log = start_supervisor(server, models_dir, alias, trust_project=trust_project)
    except RuntimeError as error:
        print(f"localcode: {error}", file=sys.stderr)
        return 1
    rd = run_dir()
    frontend: subprocess.Popen | None = None

    def cleanup() -> None:
        if frontend is not None and frontend.poll() is None:
            frontend.terminate()
        _release_supervisor(sup, ctrl)

    def on_signal(signum, _frame):
        cleanup()
        raise SystemExit(128 + signum)

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, on_signal)

    try:
        if alias:
            print(f"localcode: loading {alias}; this can take a minute on the first start...", file=sys.stderr)
        config_path = rd / "session.json"
        if not owned_config(sup, alias, port, ctrl, models_dir, config_path):
            # Two launches at the same moment: the other one won, so open a window on it.
            other = other_session(sup)
            if other is not None:
                return attach(other[0], other[1], ui_bin, project_dir, alias, resume, trust_project=trust_project)
            # The named model did not load (the reason is printed, and in /status): open anyway, to pick another.
            if not alias or sup.poll() is not None or not owned_config(sup, None, port, ctrl, models_dir, config_path):
                return 1
            alias = None

        env = runtime_env(config_path, ctrl, trust_project=trust_project)
        env["PWD"] = str(project_dir)   # the runtime's non-TUI modes take their directory from PWD
        argv = [str(ui_bin)]
        if alias:
            argv += ["-m", f"localcode/{alias}"]
        argv += _resume_args(resume)
        frontend = subprocess.Popen(argv, cwd=str(project_dir), env=env)
        # Watch both: if the supervisor dies (killed, crashed), the UI would
        # sit on "No model loaded" with a picker that never answers. End the
        # session with a clear message instead.
        while True:
            rc = frontend.poll()
            if rc is not None:
                return rc
            if sup.poll() is not None:
                frontend.terminate()
                try:
                    frontend.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    frontend.kill()
                print("localcode: the model service stopped unexpectedly. Run `localcode` again. If it keeps happening, localcode doctor --report saves a report.", file=sys.stderr)
                return 1
            time.sleep(0.5)
    finally:
        cleanup()
        sup_log.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else None, sys.argv[2] if len(sys.argv) > 2 else None))
