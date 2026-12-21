import json
import re
import threading
from pathlib import Path

from localcode.ui import headless
from localcode.ui.control_queue import NO_WINDOW, ControlQueue


def _window(queue, ok=True, message="done", seen=None):
    def run():
        item = queue.next(3)
        if seen is not None:
            seen.append((item, queue.pending(item["id"])))
        queue.finish(item["id"], ok, message)
    thread = threading.Thread(target=run)
    thread.start()
    return thread


def test_a_window_takes_the_request_and_its_answer_comes_back():
    queue, seen = ControlQueue(), []
    window = _window(queue, seen=seen)
    assert queue.submit({"action": "status"}) == {"ok": True, "message": "done"}
    window.join()
    assert seen[0][0]["request"] == {"action": "status"} and seen[0][1] is True


def test_without_a_window_it_says_so_and_nothing_is_left_behind():
    queue = ControlQueue()
    assert queue.submit({"action": "mcp_off"}, pickup=0.05) == {"ok": False, "message": NO_WINDOW}
    assert queue.next(0) is None      # a window opened later does not run the old request


def test_a_late_answer_is_dropped():
    queue, items = ControlQueue(), []
    thread = threading.Thread(target=lambda: items.append(queue.next(3)))
    thread.start()
    assert queue.submit({"action": "mcp_on"}, answer=0.05)["ok"] is False
    thread.join()
    assert queue.pending(items[0]["id"]) is False
    assert queue.finish(items[0]["id"], True, "x") is False


def test_the_mcp_server_offers_the_same_actions_as_the_chat_tool():
    source = (Path(headless.__file__).parent / "plugin" / "control.ts").read_text()
    actions = json.loads("[" + re.search(r"const ACTIONS = \[(.*?)\]", source, re.S).group(1) + "]")
    tool = next(t for t in headless.TOOLS if t["name"] == "localcode_control")
    assert tool["inputSchema"]["properties"]["action"]["enum"] == actions


def test_a_question_for_the_person_travels_back_to_the_caller():
    queue = ControlQueue()

    def window():
        queue.finish(queue.next(3)["id"], False, "Needs a yes", "Add MCP mail")
    thread = threading.Thread(target=window)
    thread.start()
    assert queue.submit({"action": "mcp_add"})["confirm"] == "Add MCP mail"
    thread.join()


def test_a_cancelled_task_is_no_longer_pending():
    queue, got = ControlQueue(), []
    caller = threading.Thread(target=lambda: got.append(queue.submit({"action": "task"}, answer=30, token="t")))
    caller.start()
    key = queue.next(3)["id"]
    assert queue.pending(key) and queue.cancel("other") is False and queue.cancel("t") is True
    caller.join(3)
    assert got == [{"ok": False, "message": "Cancelled."}] and queue.pending(key) is False and queue.cancel("t") is False
