import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import pytest

agent = pytest.importorskip("localcode_evals.agent")


def test_server_answering_every_request_with_an_error_is_an_error():
    # Seen live: Metal "Compute error" on every request, no tool call, no text.
    assert agent.dead_server({"prompt_tokens_by_request": [2048] * 11, "tool_calls": 0, "final": None,
                              "runtime_failed": True, "ui_errors": 1, "ui_error_lines": ["AI.Error: Compute error."]})
    # No server to connect to: no request reached it.
    assert agent.dead_server({"prompt_tokens_by_request": [], "runtime_failed": True,
                              "stderr_tail": "Error: connect ECONNREFUSED 127.0.0.1:8123"})


def test_agent_and_ui_failures_are_scored():
    # The UI crashing on its own (a plugin or config bug) sends no request: that is the product failing.
    assert agent.dead_server({"prompt_tokens_by_request": [], "runtime_failed": True,
                              "stderr_tail": "TypeError: Cannot read properties of undefined"}) is None
    # An empty reply beside an unrelated error line (a failed title request) is the model's result.
    assert agent.dead_server({"prompt_tokens_by_request": [3000], "tool_calls": 0, "final": "",
                              "ui_errors": 1, "ui_error_lines": ["title generation failed: aborted"]}) is None
    # A timeout is scored even when the only request never finished.
    assert agent.dead_server({"prompt_tokens_by_request": [], "timed_out": True,
                              "ui_error_lines": ["fetch failed"]}) is None


def test_agent_results_are_scored():
    work = {"prompt_tokens_by_request": [3359, 3751], "tool_calls": 25, "final": "", "runtime_failed": False}
    assert agent.dead_server(work) is None
    # A UI failure after real work, even a server one, is the agent's result.
    assert agent.dead_server({**work, "runtime_failed": True, "ui_errors": 2, "ui_error_lines": ["Compute error"]}) is None
    assert agent.dead_server({**work, "timed_out": True}) is None
    # Answering in text without tools is an agent result too.
    assert agent.dead_server({"prompt_tokens_by_request": [3000], "tool_calls": 0, "final": "Done.", "runtime_failed": True}) is None
