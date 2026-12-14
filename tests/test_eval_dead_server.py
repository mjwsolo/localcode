import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import pytest

agent = pytest.importorskip("localcode_evals.agent")


def test_no_server_request_is_an_error():
    assert agent.dead_server({"prompt_tokens_by_request": []})


def test_server_answering_every_request_with_an_error_is_an_error():
    # Seen live: Metal "Compute error" on every request, no tool call, no text.
    assert agent.dead_server({"prompt_tokens_by_request": [2048] * 11, "tool_calls": 0, "final": None,
                              "runtime_failed": True, "ui_errors": 1, "ui_error_lines": ["AI.Error: Compute error."]})


def test_agent_results_are_scored():
    work = {"prompt_tokens_by_request": [3359, 3751], "tool_calls": 25, "final": "", "runtime_failed": False}
    assert agent.dead_server(work) is None
    # A UI failure after real work, or a timeout, is the agent's result.
    assert agent.dead_server({**work, "runtime_failed": True, "ui_errors": 2}) is None
    assert agent.dead_server({**work, "timed_out": True}) is None
    # Answering in text without tools is an agent result too.
    assert agent.dead_server({"prompt_tokens_by_request": [3000], "tool_calls": 0, "final": "Done.", "runtime_failed": True}) is None
