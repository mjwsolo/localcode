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
