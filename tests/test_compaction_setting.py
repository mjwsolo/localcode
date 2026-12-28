"""/compact off, auto, a size, or status: what is saved, refused, said and used."""
from __future__ import annotations

import io
import json
import re
import threading
from pathlib import Path

import pytest

from localcode.ui import compaction_setting as cs
from localcode.ui import context_budget as cb
from localcode.ui import supervisor as sv


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(sv, "HERE", tmp_path)
    (tmp_path / "server.log").write_bytes(b"")

    def supervisor(ctx=131072, current="m"):
        sup = sv.Supervisor.__new__(sv.Supervisor)
        sup.port, sup.control_port, sup.control_token = 8123, 8323, "test-token"
        sup.ctx = sup.ctx_total = ctx
        sup.slots, sup.current = 1, current
        sup.state = {"state": "ready" if current else "idle"}
        sup._timing, sup._log_offset, sup._budget_lock = cb.TimingTable(), 0, threading.Lock()
        return sup
    return supervisor


def test_what_can_be_typed():
    assert [cs.parse(t) for t in ("off", " Auto ", "on", "120k", "120K tokens", "120,000", "120000", "1.5m")] == \
        ["off", "auto", "auto", 120000, 120000, 120000, 120000, 1500000]
    for wrong in ("", "never", "120x", "-5", "1e5", "12 0k", "120k please"):
        with pytest.raises(ValueError, match="/compact status"):
            cs.parse(wrong)


def test_a_size_applies_at_once_and_after_a_restart(make):
    sup = make()
    room = sup.context_info()["budget"]
    assert sup.context_info()["compact"] == "auto" and sup.context_info()["autocompact"] is True
    answer = sup.set_compaction("60k", chat=70000)
    assert answer["message"] == ("Chats are summarized at 60,000 tokens. This chat has about 70,000 tokens. "
                                 "It is summarized before the next reply.")
    assert sup.context_info()["budget"] == 60000                 # what the runtime reads every two seconds
    assert make().context_info()["budget"] == 60000              # a new service reads the saved choice
    assert "60,000" in sup.set_compaction("status")["message"] and cs.load() == 60000
    sup.set_compaction("auto")
    assert sup.context_info()["budget"] == room


def test_off_leaves_summaries_to_the_person(make):
    sup = make()
    room = sup.context_info()["budget"]
    answer = sup.set_compaction("off")
    assert "131,072" in answer["message"] and "/compact" in answer["message"]
    info = sup.context_info()
    assert info["autocompact"] is False and info["budget"] == room


def test_sizes_that_cannot_work_are_refused_and_nothing_changes(make):
    sup = make()
    room = sup.context_info()["budget"]
    sup.set_compaction("60k")
    for wrong, said in (("5k", "too small"), ("0", "too small"), ("200k", "too large"), ("soon", "/compact 120k")):
        assert said in sup.set_compaction(wrong)["error"]
    assert f"{room:,}" in sup.set_compaction("200k")["error"]
    assert cs.load() == 60000 and sup.context_info()["budget"] == 60000
    small = make(ctx=32768)
    assert "too few to choose a size" in small.set_compaction("40k")["error"]


def test_a_smaller_model_uses_the_room_it_has(make):
    make(ctx=1048576).set_compaction("400k")
    sup = make(ctx=131072)
    room = sup.context_info()["budget"]
    assert room == 131072 - cb.step_reserve(131072, 8192, cb.TOOL_RESULT_MAX_BYTES)
    assert f"room for {room:,}" in sup.set_compaction("status")["message"]


def test_only_a_chosen_size_lowers_the_limit():
    room = 1048576 - 33792
    assert [cb.budget(1048576, 33792, c) for c in (400000, 2000000, "off", "auto")] == [400000, room, room, room]


def test_without_a_model_the_choice_is_still_saved(make):
    sup = make(current=None)
    assert sup.set_compaction("120k")["message"] == "Chats are summarized at 120,000 tokens."
    assert "chooses when" in sup.set_compaction("auto")["message"]


def test_a_damaged_file_means_auto(make, tmp_path):
    (tmp_path / "run").mkdir()
    for text in ("", "[]", "{}", '{"compact": 5}', '{"compact": true}', '{"compact": "x"}'):
        (tmp_path / "run" / cs.FILE).write_text(text)
        assert cs.load() == "auto"


def test_the_route_needs_the_token_and_a_setting(make):
    sup = make()

    def post(body, token="test-token"):
        payload = json.dumps(body).encode()
        wire = (f"POST /compaction HTTP/1.0\r\nHost: 127.0.0.1:8323\r\nX-Localcode-Token: {token}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n").encode() + payload

        class Connection:
            output = b""
            def makefile(self, *_args):
                return io.BytesIO(wire)
            def sendall(self, data):
                self.output += bytes(data)
        connection = Connection()
        sv.make_handler(sup)(connection, ("127.0.0.1", 1234), None)
        headers, result = connection.output.split(b"\r\n\r\n", 1)
        return int(headers.split()[1]), json.loads(result)

    assert post({"set": "off"}, token="wrong")[0] == 403 and cs.load() == "auto"
    for body in ([], {}, {"set": 120000}, {"set": "9" * 200}):
        assert post(body)[0] == 400
    assert post({"set": "5"})[0] == 400
    code, answer = post({"set": "120k"})
    assert code == 400 and "97,280" in answer["error"]
    code, answer = post({"set": "90k", "chat": 1000})
    assert code == 200 and answer["compact"] == 90000 and "1,000 tokens" in answer["message"]


def test_tasks_say_the_same_about_a_full_context_as_the_ui():
    """`localcode run` gets its text from the UI patch, tasks from other apps from the plugin."""
    root = Path(__file__).resolve().parents[1]
    patch = (root / "patches/ui/0085-compact-chooses-when.patch").read_text()
    plugin = (root / "src/localcode/ui/plugin/outside-task.ts").read_text()
    for name in ("CHAT_FULL", "TASK_FULL"):
        text = re.search(rf'const {name} = "(.+?)";', plugin)
        assert text and f'"{text[1]}"' in patch
