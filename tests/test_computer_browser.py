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
    assert reply(b, prepared_pid=123)["isError"] is False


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
