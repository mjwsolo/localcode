"""Protect eval correctness independently of a loaded model."""
import importlib.util
from pathlib import Path
import pytest


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1]/'evals'/'localcode_evals'/f'{name}.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_interleaved_request_timings_and_unknown_usage():
    metrics = module('performance').summarize([], '''slot print_timing: id 0 | task 42 | prompt eval time = 100 ms / 50 tokens
slot print_timing: id 1 | task 43 | prompt eval time = 200 ms / 70 tokens
slot print_timing: id 0 | task 42 | eval time = 800 ms / 20 tokens
''')
    assert metrics['server_requests'] == [{'prefill_ms':100, 'prefill_tokens':50, 'decode_ms':800, 'decode_tokens':20}, {'prefill_ms':200, 'prefill_tokens':70}]
    assert metrics['usage_tokens'] is None
    assert metrics['time_to_first_token_s'] is None


def test_tool_lifecycle_deduplication_and_privacy():
    import json
    event = {'type':'tool_use','part':{'callID':'one','tool':'bash','state':{'status':'completed','input':{'command':'private-secret'},'time':{'start':1000,'end':1500}}}}
    repeat = json.loads(json.dumps(event)); repeat['part']['callID']='two'; repeat['part']['state']['status']='error'
    result = module('performance').summarize([event,event,repeat], '')
    assert result['tool_calls_by_name']=={'bash':2}
    assert result['repeated_tool_calls']==1
    assert result['tool_errors']==1
    assert result['tool_duration_s']==1
    assert 'private-secret' not in json.dumps(result)


def test_usage_preserves_separate_cache_counters():
    result=module('performance').summarize([{'type':'step_finish','part':{'tokens':{'input':20,'output':5,'cache':{'read':90,'write':10}}}}], '')
    assert result['usage_tokens']==dict(input=20, output=5, cache_read=90, cache_write=10)


def test_resource_sampling_excludes_unrelated_processes():
    rss=module('performance').tree_rss
    assert rss('10 1 20\n11 10 30\n12 11 40\n99 1 1000000',10)==90*1024
    assert rss('99 1 1000000',10) is None


@pytest.mark.usefixtures("process_inspection")
def test_timeout_retains_output_and_stops_child_group():
    import os
    import signal
    import subprocess
    import sys
    import time
    run = module('process').run_bounded
    script = "import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']); print(p.pid,flush=True); time.sleep(60)"
    with pytest.raises(subprocess.TimeoutExpired) as failure:
        run([sys.executable,'-c',script], timeout=0.5, text=True)
    pid = int(failure.value.stdout.strip())
    # A dead child may briefly remain as a zombie until reparented/reaped.
    state = subprocess.run(['ps','-o','stat=','-p',str(pid)], capture_output=True,text=True).stdout.strip()
    assert not state or state.startswith('Z')


@pytest.mark.usefixtures("loopback_listener")
def test_loopback_fixture_never_uses_reverse_dns(monkeypatch):
    from http.server import BaseHTTPRequestHandler
    spec = importlib.util.spec_from_file_location('http_fixture', Path(__file__).resolve().parents[1]/'evals/checks/http_fixture.py')
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    def forbidden(*args):
        raise AssertionError('fixture attempted reverse DNS')
    monkeypatch.setattr('socket.getfqdn', forbidden)
    with fixture.LoopbackHTTPServer(('127.0.0.1', 0), BaseHTTPRequestHandler) as server:
        assert server.server_name == '127.0.0.1'
        assert server.server_port > 0


def test_workspace_prefix_cost_is_aggregate_and_deduplicated(tmp_path):
    summarize = module("performance").summarize
    workspace = tmp_path / "private sample α"
    prefix = str(workspace) + "/"
    def event(key, tool, **args):
        return {"type": "tool_use", "part": {"callID": key, "tool": tool,
                "state": {"status": "completed", "input": args}}}
    events = [
        event("a", "read", path=prefix + "src/main.py"),
        event("a", "read", path=prefix + "src/main.py"),
        event("b", "shell", command=f'cd "{prefix}src" && pytest'),
        event("c", "shell", workdir=prefix + "src", command="pytest"),
        event("d", "write", path="src/main.py", content=prefix),
        event("e", "shell", command="echo " + prefix),
        event("f", "read", path=str(workspace) + "-other/src/main.py"),
    ]
    assert summarize(events, "")["workspace_prefix_bytes"] is None
    result = summarize(events, "", workspace=workspace)
    assert result["workspace_prefix_bytes"] == 3 * len(prefix.encode())
    assert "private sample" not in str(result)
    assert summarize(events[4:], "", workspace=workspace)["workspace_prefix_bytes"] == 0


@pytest.mark.parametrize("tool", ["bash", "shell"])
def test_grader_sees_commands_and_distinguishes_permission_refusals(tool):
    evidence = module("performance").tool_evidence
    refusal = ("This non-interactive run cannot ask the user for permission, "
               "so the request was rejected. Continue without this action.")
    state = {"status": "completed", "input": {"command": "pwd"}, "output": refusal}
    assert evidence(tool, state) == (None, "pwd")
    state.update(status="error", error=refusal)
    assert evidence(tool, state) == ("rejected", "pwd")
    assert evidence("read", state) == ("rejected", None)
    state["error"] = "invalid argument " + refusal
    assert evidence(tool, state) == ("invalid", "pwd")
    state.update(error="User rejected permission", input="malformed")
    assert evidence(tool, state) == ("rejected", None)
    state["error"] = "SYSTEM: blocked"
    assert evidence(tool, state) == ("guarded", None)


def test_draft_stats_join_by_task_and_leave_missing_observations_unknown():
    log = """slot print_timing: id  0 | task 61 | eval time = 300 ms / 25 tokens
slot print_timing: id  1 | task 62 | eval time = 400 ms / 32 tokens
slot print_timing: id  0 | task 61 | draft acceptance = 0.50000 (   20 accepted /    40 generated), mean len =  5.00
slot print_timing: id  0 | task 60 | draft acceptance = 0.10000 (    1 accepted /    10 generated), mean len =  2.00
"""
    first, second = module('performance').summarize([], log)['server_requests']
    assert first == dict(decode_ms=300, decode_tokens=25, draft_accepted=20,
                         draft_generated=40, mean_verification_length=5.0)
    assert second == dict(decode_ms=400, decode_tokens=32)
