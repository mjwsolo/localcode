"""The computer-use proxy: short tool list, calls passed through, other tools refused."""

import json
from pathlib import Path

from localcode import addons, computer_mcp as c

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "cua-driver-0.73.7-tools.json").read_text())
TOOLS = FIXTURE["result"]["tools"]


def test_offers_exactly_the_tools_the_permission_rules_cover():
    assert set(c.TOOLS) == set(addons.READ_TOOLS) | set(addons.ACTION_TOOLS)
    assert set(c.TOOLS) <= {t["name"] for t in TOOLS}       # every one exists in Cua Driver 0.73.7


def test_tools_list_is_short_and_keeps_required_arguments():
    reply = c.rewrite({"jsonrpc": "2.0", "id": 7, "result": {"tools": TOOLS}}, {7: "tools/list"})
    tools = reply["result"]["tools"]
    assert sorted(t["name"] for t in tools) == sorted(c.GROUPS)
    assert {op for group in c.GROUPS.values() for op in group} == c.TOOLS
    rules = {r["action"]: r["effect"] for r in addons.permission_rules()}
    for name, members in c.GROUPS.items():
        for member in members:
            assert rules["computer_" + name] == ("allow" if member in addons.READ_TOOLS else "ask")
    before = sum(len(json.dumps(t)) for t in TOOLS if t["name"] in c.TOOLS)
    after = len(json.dumps(tools))
    assert after < before / 5, (before, after)                 # about 92k characters down to about 12k
    full = {t["name"]: t for t in TOOLS}
    for t in tools:
        for member in c.GROUPS[t["name"]]:
            for name in full[member]["inputSchema"].get("required") or []:
                assert name in t["inputSchema"]["properties"]
    click = next(t for t in tools if t["name"] == "act")["inputSchema"]["properties"]
    assert {"element_token", "x", "y", "pid", "window_id"} <= set(click)
    assert "session" not in click and "ui_tree_revision" not in click


def test_initialize_gets_our_instructions_and_no_skills_extension():
    reply = c.rewrite({"id": 1, "result": {"instructions": "x" * 2000, "capabilities": {"tools": {}, "extensions": {"skills": {}}}}},
                      {1: "initialize"})
    assert reply["result"]["instructions"] == c.INSTRUCTIONS
    assert reply["result"]["capabilities"] == {"tools": {}}


def test_other_messages_pass_through_unchanged():
    call = {"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "ok"}]}}
    assert c.rewrite(call, {}) == call
    assert c.rewrite({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}, {7: "tools/list"})["method"]


def test_calls_to_other_tools_are_refused():
    assert c.refuse({"id": 4, "method": "tools/call", "params": {"name": "run_script"}})["error"]
    assert c.refuse({"id": 5, "method": "tools/call", "params": {"name": "click"}})["error"]
    assert c.refuse({"id": 6, "method": "tools/list"}) is None


def test_hidden_arguments_never_reach_the_driver():
    # get_window_state runs without asking; its hidden screenshot_out_file would write a PNG anywhere.
    schemas: dict = {}
    c.rewrite({"jsonrpc": "2.0", "id": 7, "result": {"tools": TOOLS}}, {7: "tools/list"}, schemas)
    call = {"jsonrpc": "2.0", "id": 8, "method": "tools/call",
            "params": {"name": "get_window_state",
                       "arguments": {"pid": 1, "window_id": 2, "query": "Save",
                                     "screenshot_out_file": "/tmp/victim", "session": "s"}}}
    sent = c.restrict(call, schemas)
    assert sent["params"]["arguments"] == {"pid": 1, "window_id": 2, "query": "Save"}
    assert call["params"]["arguments"]["screenshot_out_file"] == "/tmp/victim"   # input not mutated
    click = c.restrict({"method": "tools/call", "params": {"name": "click", "arguments": {
        "element_token": "e1", "from_zoom": True, "debug_image_out": "/tmp/x.png"}}}, schemas)
    assert click["params"]["arguments"] == {"element_token": "e1", "from_zoom": True}


def test_arguments_are_restricted_even_before_the_tool_list():
    sent = c.restrict({"method": "tools/call", "params": {"name": "get_window_state", "arguments": {
        "pid": 1, "window_id": 2, "screenshot_out_file": "/tmp/victim", "some_new_path": "/x"}}}, {})
    assert sent["params"]["arguments"] == {"pid": 1, "window_id": 2}
    assert c.restrict({"method": "tools/list", "id": 1}, {}) == {"method": "tools/list", "id": 1}


def test_disable_takes_effect_even_before_driver_disconnects(monkeypatch, capsys):
    import io
    from types import SimpleNamespace

    states = iter([True, False])
    monkeypatch.setattr(addons, "computer_active", lambda: next(states))
    monkeypatch.setattr(addons, "driver_binary", lambda: Path(__file__))
    sent = []
    driver = SimpleNamespace(stdin=SimpleNamespace(write=sent.append, flush=lambda: None, close=lambda: None),
                             stdout=[], wait=lambda timeout: None, returncode=0)
    monkeypatch.setattr(c.subprocess, "Popen", lambda *a, **kw: driver)
    monkeypatch.setattr(c.sys, "stdin", io.StringIO(json.dumps({
        "jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "list_apps"}
    }) + "\n"))
    assert c.main() == 0
    assert not sent
    assert json.loads(capsys.readouterr().out)["error"]["message"] == "Computer use is disabled."


def test_stale_actions_refresh_without_replaying_or_forwarding_arguments():
    windows = c.WindowTokens()

    def call(i, name, window, **args):
        return windows.check({"method": "tools/call", "id": i, "params": {
            "name": name, "arguments": {"pid": 703, "window_id": window, **args}}})["params"]

    def observe(i, token):
        reply = {"id": i, "result": {"content": [{"type": "text", "text": f"snapshot_id={token}"}]}}
        assert windows.observe(reply) is None
        return reply["result"]["content"][0]["text"]

    call(1, "get_window_state", 805)
    call(2, "get_window_state", 845)
    observe(2, "s00000002")
    observe(1, "s00000001")
    assert call(3, "click", 845, element_token="s00000001:18")["name"] == "get_window_state"
    assert "NOT run" in observe(3, "s00000003")
    assert call(4, "click", 805, element_token="s00000001:18")["name"] == "click"
    assert call(5, "type_text", 845, element_token="s00000002:1", text="no") == {
        "name": "get_window_state", "arguments": {"pid": 703, "window_id": 845}}
    stale = {"result": {"isError": True, "content": [{"type":"text","text":"element_token is stale"}]}}
    assert windows.observe({"id": 4, **stale})["params"]["name"] == "get_window_state"
    assert windows.observe({"id": 4, **stale}) is None
    call(6, "click", 805, element_token="s00000001:1")
    assert windows.observe({"id": 6, **stale}, enabled=False) is None


def test_app_policy_rechecks_pid_window_and_tokens_even_with_autoaccept(monkeypatch, tmp_path):
    from localcode import computer_policy as policy, hf_community
    monkeypatch.setattr(hf_community, "config_dir", lambda: tmp_path)
    monkeypatch.setattr(policy, "bundle_for_pid", lambda pid: {11: "org.ok", 12: "org.block"}.get(pid))
    monkeypatch.setattr(policy, "window_owner", lambda window: {101: 11, 102: 12}.get(window))
    (tmp_path / "cli.json").write_text('{"session":{"permissions":"autoaccept"}}')
    path = tmp_path / "computer-apps.json"

    def check(name, /, **args):
        return policy.refusal({"method": "tools/call", "params": {"name": name, "arguments": args}},
                              {"s00000001": "101"})

    assert check("list_apps") is None
    path.write_text('{"allow":["org.ok","org.block"],"deny":["ORG.block"]}')
    assert check("list_apps")
    assert check("list_windows", pid=11) is None
    assert check("list_windows", pid=11, app="other")
    assert check("launch_app", name="unknown")
    assert check("launch_app", bundle_id="org.ok") is None
    assert check("launch_app", bundle_id="org.block")
    assert check("launch_app", bundle_id="org.other")
    assert check("click", pid=11, window_id=101, element_token="s00000001:1") is None
    assert check("click", pid=11, window_id=101, element_token="s00000002:1")
    assert check("get_desktop_state")
    assert check("get_desktop_state", pid=11, window_id=101)
    for name in set(c.TOOLS) - {"get_desktop_state", "get_screen_size", "check_permissions", "launch_app", "list_apps", "list_windows"}:
        assert check(name, pid=11, window_id=101) is None
        assert check(name, pid=12, window_id=102)
        assert check(name, pid=11, window_id=102)
        assert check(name, pid=11)
    for bad in ('{"allow":[]}', '{"denny":[]}', '{"deny":"org.ok"}', '{'):
        path.write_text(bad)
        assert check("get_window_state", pid=11, window_id=101)


def test_group_dispatch_never_upgrades_an_inspection_or_passes_cross_operation_arguments():
    import pytest
    schemas = {}
    tools = c.rewrite(dict(FIXTURE, id=9), {9: "tools/list"}, schemas)["result"]["tools"]
    offered = {t["name"]: t["inputSchema"]["properties"] for t in tools}
    for group, members in c.GROUPS.items():
        props = offered[group]
        if len(members) > 1:
            assert props["op"]["enum"] == list(members)
        for op in c.TOOLS:
            request = {"method": "tools/call", "params": {"name": group, "arguments": {"op": op}}}
            if len(members) > 1 and op not in members:
                with pytest.raises(ValueError):
                    c.expand(request, schemas)
            else:
                assert c.expand(request, schemas)["params"]["name"] in members

    request = {"method": "tools/call", "params": {"name": "inspect", "arguments": {
        "op": "get_window_state", "window_id": 9, "pid": 2, "text": "hidden", "screenshot_out_file": "test"}}}
    assert c.restrict(c.expand(request, schemas), schemas)["params"] == {
        "name": "get_window_state", "arguments": {"window_id": 9, "pid": 2}}
    with pytest.raises(ValueError):
        c.expand(request, {})

# --- A driver that exits mid-session (the daemon stopped) ---------------------------------------

FAKE_DRIVER = r'''
import json, os, sys
log = open(os.environ["FAKE_LOG"], "a")
for line in sys.stdin:
    m = json.loads(line)
    log.write(json.dumps(m) + "\n"); log.flush()
    method, key = m.get("method"), m.get("id")
    if method == "initialize":
        reply = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "instructions": "long"}
    elif method == "tools/call":
        if os.path.exists(os.environ["FAKE_CRASH"]):
            os.remove(os.environ["FAKE_CRASH"])
            sys.stderr.write("cua-driver-rs: daemon control session closed; reconnect the MCP client\n")
            sys.exit(1)
        reply = {"content": [{"type": "text", "text": "1440x900"}]}
    elif key is None:
        continue
    else:
        reply = {}
    print(json.dumps({"jsonrpc": "2.0", "id": key, "result": reply}), flush=True)
'''


class Upstream:
    """What the runtime reads from the proxy."""

    def __init__(self):
        import threading
        self.lines, self.cond = [], threading.Condition()

    def write(self, text):
        with self.cond:
            self.lines += [json.loads(t) for t in text.splitlines() if t.strip()]
            self.cond.notify_all()

    def flush(self):
        pass

    def reply(self, key, timeout=10):
        with self.cond:
            assert self.cond.wait_for(lambda: any(m.get("id") == key for m in self.lines), timeout), self.lines
            return next(m for m in self.lines if m.get("id") == key)


def fake_proxy(tmp_path, ensure=lambda: True, **kw):
    import sys
    script = tmp_path / "fake_driver.py"
    script.write_text(FAKE_DRIVER)
    env = {"FAKE_LOG": str(tmp_path / "log"), "FAKE_CRASH": str(tmp_path / "crash"), "PATH": "/usr/bin:/bin"}
    up = Upstream()
    proxy = c.Proxy([sys.executable, str(script)], env, ensure, up, sleep=lambda s: None, **kw)
    proxy.schemas["get_screen_size"] = set()
    return proxy, up, tmp_path / "log", tmp_path / "crash"


def call(i, name="get_screen_size"):
    return {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "inspect", "arguments": {"op": name}}}


def sent_to_driver(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_driver_exit_answers_the_lost_call_then_restarts_and_replays_initialize(tmp_path):
    proxy, up, log, crash = fake_proxy(tmp_path)
    proxy.start()
    proxy.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"clientInfo": {"name": "x"}}})
    assert up.reply(0)["result"]["instructions"] == c.INSTRUCTIONS
    proxy.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
    crash.write_text("")
    proxy.handle(call(1))
    lost = up.reply(1)
    assert lost["error"]["message"] == c.LOST and "restarted" in lost["error"]["message"]
    proxy.handle(call(2))                                    # starts a new driver, then runs the call
    assert up.reply(2)["result"]["content"][0]["text"] == "1440x900"
    proxy.close()
    methods = [m.get("method") for m in sent_to_driver(log)]
    assert methods == ["initialize", "notifications/initialized", "tools/call",
                       "initialize", "notifications/initialized", "tools/call"]
    replayed = sent_to_driver(log)[3]
    assert replayed["params"] == {"clientInfo": {"name": "x"}} and replayed["id"] != 0
    assert [m["id"] for m in up.lines] == [0, 1, 2]         # one initialize result upstream, no duplicate


def test_gives_up_after_bounded_attempts_with_a_plain_error(tmp_path):
    tries = []
    proxy, up, log, crash = fake_proxy(tmp_path, ensure=lambda: tries.append(1) or len(tries) == 1, attempts=3)
    proxy.start()
    proxy.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
    up.reply(0)
    crash.write_text("")
    proxy.handle(call(1))
    assert up.reply(1)["error"]["message"] == c.LOST
    proxy.handle(call(2))
    result = up.reply(2)["result"]
    assert len(tries) == 1 + 3                               # the first start, then 3 restart attempts
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "not running on this Mac" in text and "do not ask them to press keys" in text
    assert "Cmd" not in text and "cmd+" not in text.lower()
    proxy.handle(call(3))                                    # within the cooldown: no new attempts
    up.reply(3)
    assert len(tries) == 4
    proxy.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/list"})
    assert up.reply(4)["error"]["message"] == c.UNAVAILABLE
    proxy.close()


def test_a_driver_that_dies_during_the_replayed_handshake_counts_as_a_failed_attempt(tmp_path):
    proxy, up, log, crash = fake_proxy(tmp_path, attempts=2)
    proxy.command = [proxy.command[0], "-c", "import sys; sys.stdin.readline(); sys.exit(1)"]
    proxy.init = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}}
    proxy.handle(call(5))
    assert up.reply(5)["result"]["isError"] is True
    assert proxy.restarts == 2
    proxy.close()


def test_daemon_status_and_start(tmp_path, monkeypatch):
    import os
    import sys
    status = tmp_path / "cua-driver"

    def says(text, code=0):
        status.write_text(f"#!{sys.executable}\nimport sys\nprint({text!r})\nsys.exit({code})\n")
        status.chmod(0o755)
        return str(status)

    assert c.daemon_running(says(f"Cua Driver daemon is running\n  pid: {os.getpid()}"))
    assert not c.daemon_running(says("Cua Driver daemon is not running", 1))
    assert not c.daemon_running(says("Cua Driver daemon is running\n  pid: 999999"))    # stale pid after a crash
    assert not c.daemon_running(str(tmp_path / "missing"))

    # Started through Launch Services, so the app keeps its own permissions; never as our child.
    app = tmp_path / "CuaDriver.app" / "Contents" / "MacOS"
    app.mkdir(parents=True)
    binary = app / "cua-driver"
    runs = []
    states = iter([False, False, True, False])
    monkeypatch.setattr(c, "daemon_running", lambda *a: next(states))
    monkeypatch.setattr(c.sys, "platform", "darwin")
    monkeypatch.setattr(c.subprocess, "run", lambda args, **kw: runs.append(args))
    assert c.ensure_daemon(binary, sleep=lambda s: None)
    assert runs == [["/usr/bin/open", "-g", "-a", str(tmp_path / "CuaDriver.app"), "--args", "serve"]]
    assert not c.ensure_daemon(tmp_path / "loose" / "bin" / "cua-driver")  # not inside an app: nothing to open
    assert len(runs) == 1
