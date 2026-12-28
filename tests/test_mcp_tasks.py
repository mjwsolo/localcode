"""localcode_task: progress, follow-ups and what comes back, over the real MCP loop."""
import io
import json
import sys
import threading

from localcode.ui import headless
from localcode.ui.context_budget import Sample, TimingTable
from localcode.ui.control_queue import ControlQueue


def _event(kind, **data):
    return json.dumps({"type": kind, "sessionID": "s", **data})


EVENTS = [
    _event("text", part={"text": "Looking."}),
    _event("tool_use", part={"tool": "edit", "state": {"status": "completed", "input": {"path": "a.py"}}}),
    _event("tool_use", part={"tool": "shell", "state": {"status": "completed", "input": {"command": "pytest -q"}, "metadata": {"exit": 1}}}),
    _event("tool_use", part={"tool": "webfetch", "state": {"status": "error", "input": {"url": "https://e.com"}, "error": "HTTP 404"}}),
    _event("text", part={"text": "Fixed a.py."}),
]


def _run(monkeypatch, tmp_path, events, code=0, pause=0.0, arguments=None, meta=None):
    script = tmp_path / "agent.py"
    script.write_text(f"import time\nfor e in {events!r}:\n    print(e, flush=True)\ntime.sleep({pause})\nraise SystemExit({code})\n")
    real, seen = headless.subprocess.Popen, []

    def popen(argv, **kw):
        seen.append(argv)
        return real([sys.executable, str(script)], **kw)
    monkeypatch.setattr(headless.subprocess, "Popen", popen)
    monkeypatch.setattr(headless, "_task_in_window", lambda *a: None)
    out = io.StringIO()
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "localcode_task", "arguments": {"task": "fix it", "folder": str(tmp_path), **(arguments or {})}, **({"_meta": meta} if meta else {})}}
    headless.mcp_serve(io.StringIO(json.dumps(call) + "\n"), out)
    return [json.loads(line) for line in out.getvalue().splitlines()], seen


def test_the_result_has_the_answer_and_the_facts(monkeypatch, tmp_path):
    (reply,), seen = _run(monkeypatch, tmp_path, EVENTS)
    answer, facts = (c["text"] for c in reply["result"]["content"])
    assert answer == "Fixed a.py." and reply["result"]["isError"] is False
    session = seen[0][seen[0].index("--session") + 1]
    assert f"Task: {session}" in facts
    assert facts.endswith("Files changed:\n- a.py\nCommands run:\n- pytest -q (exit 1)\nFailed steps:\n- webfetch: HTTP 404")


def test_a_failed_task_returns_what_it_did(monkeypatch, tmp_path):
    (reply,), _ = _run(monkeypatch, tmp_path, [*EVENTS, _event("error", error={"message": "No room left."})], code=1)
    answer, facts = (c["text"] for c in reply["result"]["content"])
    assert reply["result"]["isError"] is True
    assert answer.startswith("No room left.") and "Looking." in answer and "Fixed a.py." in answer
    assert "- a.py" in facts


def test_a_follow_up_names_the_same_chat(monkeypatch, tmp_path):
    _, seen = _run(monkeypatch, tmp_path, EVENTS, arguments={"continue": "ses_before"})
    assert seen[0][seen[0].index("--session") + 1] == "ses_before"


def test_progress_is_sent_when_asked_for_and_never_after_the_answer(monkeypatch, tmp_path):
    messages, _ = _run(monkeypatch, tmp_path, EVENTS, pause=3, meta={"progressToken": "p1"})
    assert [m.get("method") for m in messages] == ["notifications/progress", None]
    assert messages[0]["params"] == {"progressToken": "p1", "progress": 1, "message": "step 3 done: webfetch https://e.com"}
    assert len(_run(monkeypatch, tmp_path, EVENTS, pause=3)[0]) == 1


def test_the_queue_passes_progress_and_facts_on():
    queue, got = ControlQueue(), {}
    asked = threading.Thread(target=lambda: got.update(queue.submit({"action": "task"}, answer=None, token="t")))
    asked.start()
    key = queue.next(2)["id"]
    assert queue.progress("t") is None
    assert queue.pending(key, {"text": "step 1: read a.py", "tokens": 5}) is True
    assert queue.progress("t") == {"text": "step 1: read a.py", "tokens": 5}
    queue.finish(key, True, "Done.", task="ses_1", details="")
    asked.join(5)
    assert got == {"ok": True, "message": "Done.", "task": "ses_1"}
    assert queue.progress("t") is None and queue.pending(key, {"text": "late"}) is False


def test_measured_speed_is_of_replies_long_enough_to_time():
    table = TimingTable()
    assert table.speed() is None
    table.samples = [Sample(9, 5.0, 10, 900.0, 3), Sample(9, 2000.0, 5000, 50.0, 100), Sample(9, 1900.0, 4000, 60.0, 300), Sample(9, 2100.0, 4000, 55.0, 300)]
    assert table.speed() == {"write": 55, "read": 2000, "last": 55.0, "replies": 3}
    table.samples = [Sample(9, 5.0, 10, 48.26, 20)]   # too short for a typical speed, long enough to report as the last
    assert table.speed() == {"write": None, "read": None, "last": 48.3, "replies": 0}
