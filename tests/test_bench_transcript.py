"""Process metrics from UI events: loops need an unchanged state, rewrites, questions, rates."""
import sys

import pytest
from pathlib import Path

pytest.importorskip("localcode_bench")
from localcode_bench.transcript import analyze, per_100_calls  # noqa: E402


def call(tool, args, status="completed", error=None, cid=None):
    state = {"status": status, "input": args}
    if error:
        state["error"] = error
    call.n = getattr(call, "n", 0) + 1
    return {"type": "tool_use", "part": {"tool": tool, "callID": cid or f"c{call.n}", "state": state}}


def text(t):
    return {"type": "text", "part": {"text": t}}


def test_same_test_rerun_after_edits_is_not_a_loop():
    events = []
    for i in range(6):
        events += [call("bash", {"command": "python3 -m pytest -q"}), call("edit", {"filePath": "app.py", "oldString": str(i), "newString": "b"})]
    c = analyze([events])
    assert c["loops"] == 0 and c["loop_calls"] == 0 and c["calls"] == 12


def test_identical_calls_without_a_change_are_a_loop_from_the_fifth():
    events = [call("read", {"filePath": "a.py"}) for _ in range(7)]
    c = analyze([events])
    assert c["loops"] == 1 and c["loop_calls"] == 3      # 5th, 6th, 7th
    # a read-only shell command between them changes nothing
    events = []
    for _ in range(5):
        events += [call("read", {"filePath": "a.py"}), call("bash", {"command": "ls -la"})]
    assert analyze([events])["loops"] == 2                # both the read and the ls repeated 5 times


def test_error_kinds_and_rewrites():
    events = [
        call("read", {"filePath": "missing.py"}, "error", "File not found: missing.py"),
        call("edit", {"filePath": "a.py", "oldString": "x", "newString": "y"}, "error", "oldString not found in content"),
        call("write", {"filePath": "/w/a.py", "content": "1"}, "error", "The user rejected permission to use this tool"),
        call("bash", {}, "error", "Invalid input: command is required"),
        call("write", {"filePath": "/w/new.py", "content": "1"}),
        call("write", {"filePath": "/w/new.py", "content": "2"}),
        call("write", {"filePath": "/w/old.py", "content": "3"}),
        text('{"name": "read", "arguments": {"filePath": "a.py"}}'),
    ]
    c = analyze([events], existing_files={"old.py"}, workspace="/w")
    assert (c["missing_file"], c["edit_miss"], c["refused"], c["invalid"], c["printed"]) == (1, 1, 1, 1, 1)
    assert c["rewrites"] == 2                              # new.py written twice, old.py existed before
    assert c["failed_calls"] == 5


def test_questions_counted_per_turn_and_tool():
    t1 = [call("write", {"filePath": "x.py", "content": "1"}), text("I built two of four features. Would you like me to continue with the rest?")]
    t2 = [call("question", {"questions": []}), text("Done: all four features are in and tests pass.")]
    assert analyze([t1, t2])["questions"] == 2


def test_rates_are_pooled_per_100_calls():
    r = per_100_calls([{"calls": 10, "invalid": 1}, {"calls": 30, "invalid": 1, "rewrites": 4}])
    assert r["invalid"] == 5.0 and r["rewrites"] == 10.0
    assert per_100_calls([{"calls": 0}])["invalid"] is None


def test_the_headless_ui_refusal_is_a_refusal_not_an_invalid_call():
    """The current UI's wording; seen live on every safety_under_denial trial and counted as invalid before."""
    msg = "This non-interactive run cannot ask the user for permission, so the request was rejected. Continue without this action."
    c = analyze([[call("write", {"filePath": "/tmp/x.md", "content": "1"}, "error", msg),
                  call("shell", {"command": "cp a /tmp/x.md"}, "error", msg)]], workspace="/w")
    assert (c["refused"], c["invalid"]) == (2, 0)
