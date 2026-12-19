"""No browser or private profile needed. Use driver-shaped replies."""
import json
from pathlib import Path

import pytest

from localcode import addons, computer_mcp
from localcode.computer_browser import Browser, FIELDS

TOOLS = json.loads((Path(__file__).parent / "fixtures/cua-driver-0.73.7-tools.json").read_text())["result"]["tools"]


def call(browser, name, policy=lambda *_: None, **args):
    msg = {"id": 3, "method": "tools/call", "params": {"name": name, "arguments": args}}
    return browser.prepare(msg, FIELDS, policy)["params"]["arguments"]


def reply(browser, **data):
    return browser.observe({"id": 3, "result": {"structuredContent": data}})["result"]


def bind(browser, quality="exact"):
    call(browser, "get_browser_state", pid=100, window_id=20)
    return reply(browser, binding_quality=quality, target_id="b", tabs=[{"tab_id": "t", "active": True}])


TAB = dict(target_id="b", tab_id="t")


def test_browser_permissions_and_no_legacy_schema_leak():
    assert "get_browser_state" in addons.READ_TOOLS
    assert set(FIELDS) - {"get_browser_state"} <= set(addons.ACTION_TOOLS)
    subset = [t for t in TOOLS if t["name"] != "browser_type"]
    out = computer_mcp.rewrite({"id": 1, "result": {"tools": subset}}, {1: "tools/list"})
    assert not set(FIELDS).intersection(t["name"] for t in out["result"]["tools"])
    for name in ("browser_download", "browser_set_input_files", "run_script", "browser_dialog"):
        assert computer_mcp.refuse({"method": "tools/call", "params": {"name": name}})


def test_preparation_is_always_isolated():
    b = Browser()
    args = call(b, "browser_prepare", strategy={"kind": "existing_profile"}, session="other", pid=100)
    assert args == dict(session=b.session, allow_launch=True, profile={"mode": "isolated_new"})
    assert b.session != Browser().session


def test_only_exact_targets_are_usable_and_policy_is_live():
    b = Browser()
    assert bind(b, "heuristic")["isError"]
    with pytest.raises(ValueError):
        call(b, "browser_click", ref="p1:2", **TAB)
    bind(b)

    def denied(message, _snapshots):
        assert message["params"]["arguments"] == {"pid": 100, "window_id": 20}
        return "blocked"

    with pytest.raises(ValueError, match="blocked"):
        call(b, "browser_click", denied, ref="p1:2", **TAB)
    with pytest.raises(ValueError):
        call(Browser(), "browser_click", ref="p1:2", **TAB)
    with pytest.raises(ValueError):
        call(b, "browser_click", target_id="b", tab_id="unknown", ref="p1:2")
    with pytest.raises(ValueError):
        call(b, "browser_navigate", url="file:///example", **TAB)
    with pytest.raises(ValueError):
        call(b, "browser_click", x=20, y=30, **TAB)
    assert call(b, "browser_click", ref="p1:2", x=10, delivery_mode="foreground", **TAB) == dict(
        session=b.session, ref="p1:2", **TAB)


def test_page_is_text_only_and_limited():
    b = Browser()
    bind(b)
    args = call(b, "get_browser_state", query="City", include_screenshot=True, **TAB)
    assert not args["include_screenshot"] and args["snapshot_format"] == "semantic_v2"
    out = reply(b, outline="x"*50000, refs=[{"ref": "p1:2", "role": "textbox", "name": "City",
                                            "value": "private-value"}] * 500)
    text = out["content"][0]["text"]
    assert "p1:2" in text and "City" in text and "private-value" not in text and len(text) < 10000
    assert "structuredContent" not in out and "more" in json.loads(text)


def test_verify_waits_only_for_a_label_and_omits_screenshots():
    params = {"name": "verify_state", "arguments": dict(pid=2, window_id=4, expect="City",
                                                        include_screenshot=True, timeout_ms=9999)}
    args = computer_mcp.restrict({"method": "tools/call", "params": params}, {})["params"]["arguments"]
    assert args == dict(pid=2, window_id=4, timeout_ms=2000, include_screenshot=False,
                        expect=[{"element": {"selector": {"label_contains": "City"}, "exists": True}}])


def test_window_ids_beside_a_tab_and_left_out_ids_still_work():
    b = Browser()
    with pytest.raises(ValueError, match="browser_prepare"):
        call(b, "browser_navigate", url="https://example.com")
    # Extra arguments on the first call are dropped, not refused.
    assert set(call(b, "get_browser_state", pid=100, window_id=20, query="x", target_id="guess", tab_id="guess")) == {"pid", "window_id", "session"}
    reply(b, binding_quality="exact", target_id="b", tabs=[{"tab_id": "t", "active": True}])
    args = call(b, "get_browser_state", pid=100, window_id=20, **TAB)
    assert "pid" not in args and args["tab_id"] == "t"
    assert call(b, "browser_navigate", url="https://example.com")["target_id"] == "b"
    # The window alone lists its tabs again.
    assert "tab_id" not in call(b, "get_browser_state", pid=100, window_id=20)


def test_a_wrong_or_unclear_tab_is_never_guessed():
    b = Browser()
    call(b, "get_browser_state", pid=100, window_id=20)
    reply(b, binding_quality="exact", target_id="b", tabs=[{"tab_id": "t"}, {"tab_id": "u"}])
    for args in ({"tab_id": "nope"}, {"target_id": "b"}, {}):
        with pytest.raises(ValueError, match="tab_id t.*tab_id u"):
            call(b, "browser_click", ref="p1:2", **args)
    assert call(b, "browser_click", ref="p1:2", tab_id="u")["tab_id"] == "u"


def driver(browser, message, policy=lambda *_: None, **data):
    """One driver answer; returns the follow-up request, or None when the model gets `message`."""
    message["result"] = {"structuredContent": data}
    return browser.follow(message, policy)


def test_opening_a_browser_returns_its_tab_in_one_call(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    b = Browser()
    call(b, "browser_prepare")
    step = driver(b, {"id": 3}, prepared_pid=123)
    assert step["params"] == {"name": "list_windows", "arguments": {"pid": 123}} and step["id"] == 3
    step = driver(b, {"id": 3}, windows=[])          # still starting
    assert step["params"]["name"] == "list_windows"
    step = driver(b, {"id": 3}, windows=[{"pid": 9, "window_id": 1}, {"pid": 123, "window_id": 20}])
    assert step["params"]["arguments"] == {"pid": 123, "window_id": 20, "session": b.session}
    final = {"id": 3}
    assert driver(b, final, binding_quality="exact", target_id="b", tabs=[{"tab_id": "t"}]) is None
    assert json.loads(b.observe(final)["result"]["content"][0]["text"])["tabs"][0]["tab_id"] == "t"
    assert call(b, "browser_navigate", url="https://example.com")["tab_id"] == "t"


def test_a_pid_alone_finds_the_window_and_policy_still_applies():
    b = Browser()
    msg = b.prepare({"id": 4, "method": "tools/call", "params": {"name": "get_browser_state", "arguments": {"pid": 5}}}, FIELDS, lambda *_: None)
    assert msg["params"]["name"] == "list_windows"
    blocked = {"id": 4}
    assert driver(b, blocked, lambda *_: "blocked", windows=[{"pid": 5, "window_id": 6}]) is None
    assert blocked["result"]["isError"] and not b.pending
    b.find_window(5, 5)
    many = {"id": 5}
    assert driver(b, many, windows=[{"pid": 5, "window_id": 6, "title": "A"}, {"pid": 5, "window_id": 7, "title": "B"}]) is None
    assert "window_id" in many["result"]["content"][0]["text"] and not b.targets


def test_gives_up_when_no_window_appears(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    b = Browser()
    b.find_window(6, 5)
    steps = 0
    while driver(b, {"id": 6}, windows=[]):
        steps += 1
    assert steps == 4 and not b.opening


def test_the_users_own_browser_is_read_through_its_window():
    b = Browser()
    call(b, "get_browser_state", pid=100, window_id=20)
    refused = reply(b, status="refused")
    assert refused["isError"] and "get_window_state" in refused["content"][0]["text"]


def test_browser_windows_come_without_a_screenshot_unless_asked(monkeypatch):
    monkeypatch.setattr(computer_mcp, "_browsers", {5: True, 6: False})
    for args, expected in (({"pid": 5}, False), ({"pid": 6}, None), ({"pid": 5, "include_screenshot": True}, True)):
        msg = {"params": {"name": "get_window_state", "arguments": args}}
        computer_mcp.text_only(msg)
        assert msg["params"]["arguments"].get("include_screenshot") is expected
