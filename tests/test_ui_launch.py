"""The default interface's Python side: launcher config, frontend selection,
binary resolution. No model, no binary execution."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from localcode import entrypoint, __version__
from localcode.ui import fork_commit, plugin_path, run_dir, ui_binary_path
from localcode.ui.launch import write_config


@pytest.mark.parametrize('version', [None, '0.5.8'])
def test_upgrade_does_not_silently_attach_to_an_old_supervisor(tmp_path, monkeypatch, capsys, version):
    from localcode.ui import launch
    monkeypatch.setattr(launch, 'ui_binary_path', lambda: tmp_path / 'ui')
    monkeypatch.setattr(launch, '_llama_server', lambda: tmp_path / 'server')
    monkeypatch.setattr(launch, 'find_running', lambda: (8323, {'version': version, 'port': 8123}))
    monkeypatch.setattr(launch, 'attach', lambda *a, **k: pytest.fail('must not attach outdated service'))
    assert launch.main(project=str(tmp_path)) == 1
    assert 'earlier installation' in capsys.readouterr().err


def test_parser_accepts_version_model_and_project():
    p = entrypoint.build_parser()
    a = p.parse_args(["--version"])
    assert a.version is True
    a = p.parse_args(["--model", "x", "somedir"])
    assert a.model == "x" and a.project == "somedir"
    for flag in ("--resume",):
        assert p.parse_args([flag, "ses_example"]).resume == "ses_example"
    with pytest.raises(SystemExit):
        p.parse_args(["--cwd", "somedir"])
    with pytest.raises(SystemExit):
        p.parse_args(["-c", "somedir"])
    with pytest.raises(SystemExit):
        p.parse_args(["--classic"])  # the previous interface is gone


def test_unsupported_platform_refuses_plainly(monkeypatch, capsys):
    monkeypatch.setattr("localcode.ui.platform_supported", lambda: False)
    with pytest.raises(SystemExit) as e:
        entrypoint.main([])
    assert e.value.code == 1
    err = capsys.readouterr().err
    assert "Apple silicon" in err and "did not work there either" in err


def test_missing_binary_refuses_plainly(monkeypatch, capsys):
    monkeypatch.setattr("localcode.ui.platform_supported", lambda: True)
    monkeypatch.setattr("localcode.ui.ui_binary_path", lambda: None)
    with pytest.raises(SystemExit) as e:
        entrypoint.main([])
    assert e.value.code == 1
    assert "uv tool install --reinstall localcode" in capsys.readouterr().err


def test_missing_project_dir_is_an_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        entrypoint.main([str(tmp_path / "nope")])
    assert e.value.code == 1
    assert "directory not found" in capsys.readouterr().err


def test_entrypoint_forwards_session_to_launcher(monkeypatch):
    from localcode.ui import launch
    monkeypatch.setattr("localcode.ui.platform_supported", lambda: True)
    monkeypatch.setattr("localcode.ui.ui_binary_path", lambda: Path("/fake/ui"))
    calls = []
    monkeypatch.setattr(launch, "main", lambda *args, **kwargs: calls.append((args, kwargs)) or 0)
    with pytest.raises(SystemExit) as exc:
        entrypoint.main(["--resume", "ses_example"])
    assert exc.value.code == 0
    assert calls == [((None,), {"project": None, "resume": "ses_example", "trust_project": False})]


def test_write_config_points_at_local_server_and_plugin(tmp_path):
    path = tmp_path / "session.json"
    write_config(path, port=8123, ctx=32768, alias=None)
    cfg = json.loads(path.read_text())
    prov = cfg["providers"]["localcode"]
    assert prov["settings"]["baseURL"] == "http://127.0.0.1:8123/v1"
    assert prov["package"] == "aisdk:@ai-sdk/openai-compatible"
    # only the local provider may be used
    assert cfg["policies"] == [
        {"action": "provider.use", "resource": "*", "effect": "deny"},
        {"action": "provider.use", "resource": "localcode", "effect": "allow"},
    ]
    assert cfg["share"] == "disabled" and cfg["update"] == "disable"
    from localcode import addons
    assert [r for r in cfg["permissions"] if r["action"].startswith("computer_")] == addons.permission_rules()
    # no subagents and no code mode
    assert {(r["action"], r["effect"]) for r in cfg["permissions"] if not r["action"].startswith("computer_")} == {
        ("subagent", "deny"), ("execute", "deny"), ("doom_loop", "ask"),
        ("shell.unsandboxed", "ask"),
        ("external_directory", "ask"), ("external_directory", "allow"),
        ("shell", "ask"),  # package installs
        ("edit.protected", "ask"),
    }
    assert cfg["agents"] == {"plan": {"disabled": True}}
    assert cfg["compaction"] == {"buffer": 0}
    assert "model" not in cfg
    assert list(prov["models"]) == ["__pending__"]
    assert prov["models"]["__pending__"]["limit"] == {"context": 32768, "output": 32768, "input": 32768 - 8192}
    assert prov["models"]["__pending__"]["capabilities"]["input"] == ["text"]
    # the plugin directory is loaded from the package by absolute path, not copied into the project
    assert cfg["plugins"] == [str(plugin_path())]
    plugin = Path(cfg["plugins"][0])
    assert plugin.is_absolute() and (plugin / "server.ts").is_file() and (plugin / "tui.ts").is_file()
    assert not (tmp_path / ".localcode-agent").exists()
    # every v1 key the runtime renamed is written under its current name
    assert cfg["lsp"] is False   # language servers are off
    for legacy in ("provider", "enabled_providers", "plugin", "tools", "agent", "autoupdate"):
        assert legacy not in cfg


def test_write_config_asks_before_leaving_the_project(tmp_path, monkeypatch):
    from localcode.ui.launch import write_config
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    path = tmp_path / "s.json"
    write_config(path, port=8123, ctx=32768, alias=None)
    rules = [r for r in json.loads(path.read_text())["permissions"] if r["action"] == "external_directory"]
    # The runtime applies the last matching rule: ask everywhere, then allow
    # only the runtime's own folders.
    assert rules[0] == {"action": "external_directory", "resource": "*", "effect": "ask"}
    assert all(r["effect"] == "allow" for r in rules[1:])
    assert str(tmp_path / "data" / "localcode-agent" / "tool-output" / "*") in {r["resource"] for r in rules}


def test_write_config_with_alias(tmp_path):
    path = tmp_path / "s.json"
    write_config(path, port=8200, ctx=8192, alias="gemma-4-12b-it-UD-Q4_K_XL")
    cfg = json.loads(path.read_text())
    assert cfg["model"] == {"providerID": "localcode", "model": "gemma-4-12b-it-UD-Q4_K_XL"}
    assert list(cfg["providers"]["localcode"]["models"]) == ["gemma-4-12b-it-UD-Q4_K_XL"]
    assert not path.with_suffix(".json.tmp").exists()


def test_run_dir_is_per_user_not_project(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALCODE_AGENT_RUN_DIR", raising=False)
    assert run_dir() == Path.home() / ".local" / "share" / "localcode-agent" / "run"
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path / "r"))
    assert run_dir() == tmp_path / "r"


def test_ui_binary_override(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALCODE_UI_BIN", str(tmp_path / "missing"))
    assert ui_binary_path() is None
    fake = tmp_path / "ui"; fake.write_bytes(b"x")
    monkeypatch.setenv("LOCALCODE_UI_BIN", str(fake))
    assert ui_binary_path() == fake


def test_bundled_binary_and_fork_commit_present():
    monkey_free = os.environ.get("LOCALCODE_UI_BIN")
    assert monkey_free is None or True
    assert len(fork_commit()) == 40
    bundled = Path(entrypoint.__file__).parent / "bin" / "localcode-ui"
    assert bundled.is_file() and os.access(bundled, os.X_OK)


def test_packaging_declares_ui_files():
    root = Path(entrypoint.__file__).resolve().parents[2]
    pyproject = (root / "pyproject.toml").read_text()
    manifest = (root / "MANIFEST.in").read_text()
    for needle in ("bin/localcode-ui", "ui/plugin/*.ts", "ui/FORK_COMMIT"):
        assert needle in pyproject, needle
    assert "src/localcode/bin/localcode-ui" in manifest
    assert "src/localcode/ui/plugin" in manifest


CONTROL_ROUTES = [
    "/status", "/catalog", "/quants", "/select", "/cancel", "/progress",
    "/models_dir", "/vision/install", "/support/report",
    "/voice/status", "/voice/setup", "/voice/start", "/voice/stop", "/voice/transcribe", "/voice/speak",
]


def test_supervisor_serves_every_route_the_ui_calls():
    src = (Path(entrypoint.__file__).parent / "ui" / "supervisor.py").read_text()
    missing = [r for r in CONTROL_ROUTES if f'"{r}"' not in src]
    assert not missing, missing



@pytest.mark.parametrize("inference_port", [None, 51234])
def test_second_launch_attaches_to_running_session(monkeypatch, tmp_path, inference_port):
    """Another terminal reuses the running session's model server instead of being refused."""
    import json as _json
    from localcode.ui import launch
    calls = {}
    monkeypatch.setattr(launch, "ui_binary_path", lambda: tmp_path / "ui")
    (tmp_path / "ui").write_bytes(b"x")
    monkeypatch.setattr(launch, "_llama_server", lambda: tmp_path / "ui")
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path / "run"))
    status = {"version": __version__, "port": 8123, "ctx": 65536, "current": "gemma-4-12b-it-UD-Q4_K_XL", "state": "ready"}
    if inference_port:
        status["inference_port"] = inference_port
    monkeypatch.setattr(launch, "find_running", lambda: (8323, status))
    def fake_call(argv, cwd, env):
        calls["argv"] = argv; calls["env"] = env
        cfg = _json.loads(Path(env["LOCALCODE_CONFIG"]).read_text())
        calls["cfg"] = cfg
        return 0
    monkeypatch.setattr(launch.subprocess, "call", fake_call)
    assert launch.main(None, str(tmp_path)) == 0
    assert calls["env"]["LOCALCODE_CONTROL_URL"] == "http://127.0.0.1:8323"
    assert calls["env"]["LOCALCODE_DISABLE_PROJECT_CONFIG"] == "1"
    assert calls["env"]["OPENCODE_DISABLE_PROJECT_CONFIG"] == "1"
    assert calls["argv"][1:] == ["-m", "localcode/gemma-4-12b-it-UD-Q4_K_XL"]
    assert calls["cfg"]["providers"]["localcode"]["settings"]["baseURL"] == f"http://127.0.0.1:{inference_port or 8123}/v1"
    assert calls["cfg"]["model"] == {"providerID": "localcode", "model": "gemma-4-12b-it-UD-Q4_K_XL"}


def test_resume_flags_reach_attached_runtime(monkeypatch, tmp_path):
    from localcode.ui import launch
    binary = tmp_path / "ui"
    binary.write_bytes(b"x")
    monkeypatch.setattr(launch, "ui_binary_path", lambda: binary)
    monkeypatch.setattr(launch, "_llama_server", lambda: binary)
    monkeypatch.setattr(launch, "find_running", lambda: (8323, {"version": __version__, "port": 8123, "ctx": 8192}))
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path / "run"))
    calls = []
    monkeypatch.setattr(launch.subprocess, "call", lambda argv, **kwargs: calls.append((argv, kwargs)) or 0)
    assert launch.main(project=str(tmp_path), resume="ses_example") == 0
    assert calls[-1][0][-2:] == ["--session", "ses_example"]
    assert launch.main(project=str(tmp_path), resume="last") == 0
    assert calls[-1][0][-1:] == ["--continue"]
    # the runtime runs in the chosen project, whatever directory the shell is in
    assert calls[-1][1]["cwd"] == str(tmp_path) and calls[-1][1]["env"]["PWD"] == str(tmp_path)


@pytest.mark.parametrize("table", ["session_v2", "session"])
def test_session_id_uses_its_saved_project(monkeypatch, tmp_path, table):
    """session_v2 is the runtime's table; `session` is a database it has not migrated yet."""
    from localcode.ui.launch import _session_directory
    data = tmp_path / "data" / "localcode-agent"
    data.mkdir(parents=True)
    project = tmp_path / "original-project"
    project.mkdir()
    with sqlite3.connect(data / "opencode.db") as conn:
        conn.execute(f"CREATE TABLE {table} (id TEXT PRIMARY KEY, directory TEXT)")
        conn.execute(f"INSERT INTO {table} VALUES (?, ?)", ("ses_example", str(project)))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    assert _session_directory("ses_example") == project
    assert _session_directory("ses_missing") is None


def test_cli_accepts_an_explicit_decision_mode():
    assert entrypoint.build_parser().parse_args(["--mode", "decisions"]).mode == "decisions"
    with pytest.raises(SystemExit):
        entrypoint.build_parser().parse_args(["--mode", "unknown"])


def test_terminal_extension_is_separate_from_agent_tool_hooks(tmp_path):
    """One plugin directory: the runtime loads server.ts in the agent and tui.ts in
    the terminal UI. No separate terminal config is written."""
    path=tmp_path / "session.json"
    write_config(path,port=8123,ctx=32768,alias="OpenJev-Q4_K_M")
    assert not path.with_suffix(".tui.json").exists()
    plugin = Path(json.loads(path.read_text())["plugins"][0])
    assert plugin == plugin_path()
    server = (plugin / "server.ts").read_text()
    terminal = (plugin / "tui.ts").read_text()
    assert "session.hook" in server and "setupModes" not in server
    assert "setupModes" in terminal and "session.hook" not in terminal


def test_project_execution_requires_explicit_trust_even_with_an_inherited_alias(monkeypatch, tmp_path):
    from localcode.ui.launch import runtime_env
    monkeypatch.setenv("LOCALCODE_DISABLE_PROJECT_CONFIG", "0")
    monkeypatch.setenv("OPENCODE_DISABLE_PROJECT_CONFIG", "0")
    env = runtime_env(tmp_path / "session.json", 8323)
    assert env["LOCALCODE_DISABLE_PROJECT_CONFIG"] == env["OPENCODE_DISABLE_PROJECT_CONFIG"] == "1"
    trusted = runtime_env(tmp_path / "session.json", 8323, trust_project=True)
    assert trusted["LOCALCODE_DISABLE_PROJECT_CONFIG"] == trusted["OPENCODE_DISABLE_PROJECT_CONFIG"] == "0"
    assert entrypoint.build_parser().parse_args(["--trust-project"]).trust_project is True


def test_runtime_env_skips_claude_code_skill_dirs_unless_opted_in(monkeypatch, tmp_path):
    """Claude Code's skill listings (~/.claude/skills) are not part of a local
    model's system prompt by default: one install put 63 of them (~12k tokens)
    in front of a 12B model on every session. The env var can opt back in."""
    from localcode.ui.launch import runtime_env

    monkeypatch.delenv("OPENCODE_DISABLE_CLAUDE_CODE_SKILLS", raising=False)
    env = runtime_env(tmp_path / "runtime.json", 1)
    assert env["OPENCODE_DISABLE_CLAUDE_CODE_SKILLS"] == "1"
    monkeypatch.setenv("OPENCODE_DISABLE_CLAUDE_CODE_SKILLS", "0")
    assert runtime_env(tmp_path / "runtime.json", 1)["OPENCODE_DISABLE_CLAUDE_CODE_SKILLS"] == "0"


def test_mcp_command_forwards_to_the_runtime_with_session_env(monkeypatch, tmp_path):
    """`localcode mcp add|list|auth ...` runs the runtime's own MCP commands with
    this install's config and trust environment; nobody edits JSON by hand."""
    from localcode.ui import launch

    calls: list[tuple[list[str], dict]] = []
    monkeypatch.setattr(launch, "ui_binary_path", lambda: tmp_path / "localcode-ui")
    monkeypatch.setattr(launch, "run_dir", lambda: tmp_path / "run")
    monkeypatch.setattr(launch.subprocess, "call", lambda argv, cwd, env: (calls.append((argv, env)), 0)[1])
    monkeypatch.chdir(tmp_path)

    assert launch.mcp_main(["list"]) == 0
    argv, env = calls[-1]
    assert argv[0].endswith("localcode-ui") and argv[1:] == ["mcp", "list"]
    assert env["LOCALCODE_DISABLE_PROJECT_CONFIG"] == "1"
    assert env["LOCALCODE_CONFIG"].endswith(".json") and not Path(env["LOCALCODE_CONFIG"]).exists()  # removed afterwards

    assert launch.mcp_main(["auth", "mail", "--trust-project"]) == 0
    argv, env = calls[-1]
    assert argv[1:] == ["mcp", "auth", "mail"] and env["LOCALCODE_DISABLE_PROJECT_CONFIG"] == "0"

    assert launch.mcp_main([]) == 0 and launch.mcp_main(["--help"]) == 0   # usage, no subprocess
    assert len(calls) == 2


def test_mcp_add_forwards_double_dash_command_intact(monkeypatch, tmp_path):
    from localcode.ui import launch

    calls = []
    monkeypatch.setattr(launch, "ui_binary_path", lambda: tmp_path / "localcode-ui")
    monkeypatch.setattr(launch, "run_dir", lambda: tmp_path / "run")
    monkeypatch.setattr(launch.subprocess, "call", lambda argv, cwd, env: (calls.append(argv), 0)[1])
    monkeypatch.chdir(tmp_path)
    assert launch.mcp_main(["add", "files", "--", "npx", "-y", "srv", "--flag"]) == 0
    assert calls[-1][1:] == ["mcp", "add", "files", "--", "npx", "-y", "srv", "--flag"]


def test_mcp_remove_deletes_from_project_and_user_config(monkeypatch, tmp_path, capsys):
    from localcode.ui import launch

    monkeypatch.chdir(tmp_path)
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    spec = {"type": "local", "command": ["x"]}
    (tmp_path / "localcode.json").write_text(json.dumps({"model": "k", "mcp": {"servers": {"a": spec, "b": spec}}}))
    assert launch.mcp_main(["remove", "a"]) == 0
    data = json.loads((tmp_path / "localcode.json").read_text())
    assert list(data["mcp"]["servers"]) == ["b"] and data["model"] == "k"
    assert launch.mcp_main(["remove", "a"]) == 1
    assert "--global" in capsys.readouterr().err
    (xdg / "localcode-agent").mkdir(parents=True)
    (xdg / "localcode-agent" / "localcode.json").write_text(json.dumps({"mcp": {"g": spec}}))
    assert launch.mcp_main(["remove", "g", "--global"]) == 0
    assert json.loads((xdg / "localcode-agent" / "localcode.json").read_text())["mcp"] == {}
    assert launch.mcp_main(["remove"]) == 2


def test_mcp_add_explains_project_scope_trust(monkeypatch, tmp_path, capsys):
    from localcode.ui import launch

    monkeypatch.setattr(launch, "ui_binary_path", lambda: tmp_path / "localcode-ui")
    monkeypatch.setattr(launch, "run_dir", lambda: tmp_path / "run")
    monkeypatch.chdir(tmp_path)

    def fake_add(argv, cwd, env):   # the runtime writes the server into the project config
        (tmp_path / "localcode.json").write_text(json.dumps({"mcp": {"servers": {"mail": {"type": "remote", "url": "https://x"}}}}))
        return 0
    monkeypatch.setattr(launch.subprocess, "call", fake_add)
    assert launch.mcp_main(["add", "mail", "--url", "https://x"]) == 0
    err = capsys.readouterr().err
    assert "--trust-project" in err and "--global" in err

    monkeypatch.setattr(launch.subprocess, "call", lambda argv, cwd, env: 0)
    launch.mcp_main(["list"])
    assert "hidden" in capsys.readouterr().err
    launch.mcp_main(["list", "--trust-project"])
    assert capsys.readouterr().err == ""


def test_project_mcp_names_read_current_and_legacy_layouts(tmp_path):
    from localcode.ui.launch import _project_mcp_names
    (tmp_path / "localcode.json").write_text(json.dumps({"mcp": {"servers": {"mail": {"type": "remote", "url": "https://x"}}, "timeout": {"catalog": 5}}}))
    (tmp_path / ".localcode-agent").mkdir()
    (tmp_path / ".localcode-agent" / "localcode.jsonc").write_text('// note\n{"mcp": {"files": {"type": "local", "command": ["x"]}}}')
    assert _project_mcp_names(tmp_path) == ["files", "mail"]


def test_entrypoint_routes_mcp(monkeypatch):
    seen = {}
    def fake(argv):
        seen["argv"] = argv
        return 0
    monkeypatch.setattr("localcode.ui.launch.mcp_main", fake)
    with pytest.raises(SystemExit) as e:
        entrypoint.main(["mcp", "list"])
    assert e.value.code == 0 and seen["argv"] == ["list"]



def test_runtime_env_never_downloads_language_servers_on_its_own(monkeypatch, tmp_path):
    from localcode.ui.launch import runtime_env

    monkeypatch.delenv("OPENCODE_DISABLE_LSP_DOWNLOAD", raising=False)
    assert runtime_env(tmp_path / "runtime.json", 1)["OPENCODE_DISABLE_LSP_DOWNLOAD"] == "1"


def test_project_mcp_names_handle_inline_jsonc_comments(tmp_path):
    from localcode.ui.launch import _project_mcp_names
    (tmp_path / "opencode.jsonc").write_text(
        '{\n  "mcp": { /* block */\n    "files": {"type": "remote", "url": "https://x/a"}, // inline\n'
        '    "mail": {"type": "local", "command": ["x"]} // "quoted" text\n  }\n}\n')
    assert _project_mcp_names(tmp_path) == ["files", "mail"]


def test_relative_project_is_resolved_once(tmp_path, monkeypatch):
    (tmp_path / "proj").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("localcode.ui.platform_supported", lambda: True)
    monkeypatch.setattr("localcode.ui.ui_binary_path", lambda: tmp_path / "ui")
    seen = {}
    monkeypatch.setattr("localcode.ui.launch.main", lambda model, project=None, **k: seen.update(project=project) or 0)
    with pytest.raises(SystemExit):
        entrypoint.main(["proj"])
    assert Path(seen["project"]) == (tmp_path / "proj").resolve()
    assert Path(seen["project"]).is_absolute()


def test_external_model_with_managed_name_collision_is_reported(tmp_path):
    from localcode.ui.launch import _model_alias
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "test.gguf").write_bytes(b"GGUFmanaged")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "test.gguf").write_bytes(b"GGUFexternal")
    with pytest.raises(OSError) as e:
        _model_alias(str(outside / "test.gguf"), managed)
    assert str(outside / "test.gguf") in str(e.value) and str(managed / "test.gguf") in str(e.value)
    # the same file reached through the managed folder is fine
    assert _model_alias(str(managed / "test.gguf"), managed) == "test"


def test_bare_resume_finds_latest_chat_in_current_profile(tmp_path, monkeypatch):
    from localcode.ui import launch
    assert entrypoint.build_parser().parse_args(["--resume"]).resume == "last"
    data = tmp_path / "preview" / "localcode-agent"
    data.mkdir(parents=True)
    project = tmp_path / "original project"
    project.mkdir()
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "preview"))
    assert launch._saved_session("last") is None
    with sqlite3.connect(data / "opencode.db") as db:
        db.execute("CREATE TABLE session_v2(id TEXT, directory TEXT, time_updated INTEGER, parent_id TEXT, time_archived INTEGER)")
        db.execute("CREATE TABLE session_message(session_id TEXT)")
        for i, (key, parent, archived) in enumerate([
            ("ses_old", None, None), ("ses_target", None, None), ("ses_child", "ses_target", None),
            ("ses_archived", None, 1), ("ses_empty", None, None),
        ]):
            db.execute("INSERT INTO session_v2 VALUES(?,?,?,?,?)", (key, str(project), i, parent, archived))
            if key != "ses_empty":
                db.execute("INSERT INTO session_message VALUES(?)", (key,))
    assert launch._saved_session("last") == ("ses_target", project.resolve())
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "other"))
    assert launch._saved_session("last") is None
