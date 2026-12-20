"""localcode Checks: deterministic assertions over the real UI runtime driven
against canned servers (no model). Each test names the quality it protects.

Run:  python -m pytest evals/checks -q   (localcode importable; see run_checks.py)
Env:  LOCALCODE_CHECK_REPO (default: this repo), a checkout with src/localcode/bin/localcode-ui.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("LOCALCODE_CHECK_REPO") or HERE.parents[1]).resolve()
DRIVER = HERE / "run_checks.py"

# Budgets. Tight enough to catch bloat, loose enough for normal drift. The
# system prompt is constant for a whole session by design (0.5.6), so one
# budget covers every turn.
SYSTEM_CHARS = 12_000                     # today: 8,882 (planning rules included from turn 1)
TOOL_SCHEMA_BYTES = 9_800                 # today: 9,491 for 13 tools (the localcode tool is about 116 tokens of it)


def _run(slots: int, plugin: str | None = None, force_compaction: bool = False) -> dict:
    out = Path(tempfile.mkdtemp(prefix=f"lc-checks-{slots}-"))
    cmd = [sys.executable, str(DRIVER), str(REPO), str(out), "--slots", str(slots)] + (["--plugin", plugin] if plugin else [])
    if os.environ.get("LOCALCODE_CHECK_INSTALLED") == "1": cmd.append("--installed")
    if force_compaction: cmd.append("--force-compaction")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    reqs = []
    for f in sorted(out.glob("req-*.json")):
        b = json.loads(f.read_text())
        msgs = b["messages"]
        system = "\n".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in msgs if m["role"] == "system")
        tools = b.get("tools") or []
        reqs.append({
            "name": f.name, "body": b, "system": system, "tools": tools,
            "sys_sha": hashlib.sha1(system.encode()).hexdigest(), "tools_sha": hashlib.sha1(json.dumps(tools, sort_keys=True).encode()).hexdigest(),
            "users": sum(1 for m in msgs if m["role"] == "user"), "last": msgs[-1]["role"], "id_slot": b.get("id_slot"),
        })
    return {"out": out, "summary": json.loads((out / "summary.json").read_text()), "reqs": reqs,
            "ui_log": (out / "ui.log").read_text(errors="replace"), "stderr": "".join(p.read_text(errors="replace") for p in out.glob("stderr-*.txt"))}


@pytest.fixture(scope="module")
def four():
    return _run(4)


@pytest.fixture(scope="module")
def one():
    return _run(1)


def _agent_requests(run):
    return [r for r in run["reqs"] if r["tools"]]


# ── Reliability: the conversation ran ────────────────────────────────

def test_both_turns_complete_and_tools_execute(four):
    assert [t["rc"] for t in four["summary"]["turns"]] == [0, 0]
    agent = _agent_requests(four)
    assert len(agent) == 4, [r["name"] for r in four["reqs"]]
    # the read tool ran in turn 1 and todowrite ran in turn 2: each turn has a request whose last message is a tool result
    assert [r["last"] for r in agent] == ["user", "tool", "user", "tool"]
    assert "auto-rejecting" not in four["stderr"], four["stderr"][-500:]
    assert four["summary"]["workspace_files_changed"] == []


def test_no_runtime_errors(four):
    errors = [l for l in four["ui_log"].splitlines() if "level=ERROR" in l]
    assert errors == [], errors[:3]
    assert "invalid user part" not in four["ui_log"]
    assert "InvalidDurableEvent" not in four["ui_log"]


# ── Efficiency: the cached prefix stays put ──────────────────────────

def test_system_prompt_changes_at_most_once_per_session(four):
    agent = _agent_requests(four)
    shas = [r["sys_sha"] for r in agent]
    changes = sum(1 for a, b in zip(shas, shas[1:]) if a != b)
    assert changes <= 1, f"system prompt changed {changes} times across the session: {shas}"
    if changes == 1:
        # the one allowed change is the workspace switch, right after the first tool call
        assert shas[0] != shas[1] and shas[1] == shas[2] == shas[3], shas


def test_tool_schemas_identical_across_session(four):
    agent = _agent_requests(four)
    assert len({r["tools_sha"] for r in agent}) == 1


def test_second_turn_starts_with_the_first_turns_prefix(four):
    agent = _agent_requests(four)
    assert agent[2]["sys_sha"] == agent[1]["sys_sha"], "turn 2 did not reuse turn 1's system prompt"


def test_prompt_budgets(four):
    agent = _agent_requests(four)
    assert len(agent[0]["system"]) <= SYSTEM_CHARS, len(agent[0]["system"])
    assert len(agent[-1]["system"]) <= SYSTEM_CHARS, len(agent[-1]["system"])
    assert len(json.dumps(agent[0]["tools"])) <= TOOL_SCHEMA_BYTES, len(json.dumps(agent[0]["tools"]))


def test_local_titles_do_not_issue_inference(four, one):
    assert all(r["tools"] for r in four["reqs"]), "a title helper displaced the cached agent prefix"
    assert all(r["tools"] for r in one["reqs"]), "a title helper occupied the single model slot"
    assert all(r["id_slot"] is None for r in _agent_requests(four))
    assert all(r["id_slot"] is None for r in one["reqs"]), [(r["name"], r["id_slot"]) for r in one["reqs"]]


def test_compaction_request_reuses_the_conversation_prefix():
    """The runtime sends a compaction request with the agent's own system prompt and
    tools, so the server reuses the conversation's cached prefix instead of reading
    the whole conversation cold on another slot; it is therefore never pinned away."""
    run = _run(4, force_compaction=True)
    side = [r for r in run["reqs"] if "Preserve in the summary:" in json.dumps(r["body"])]
    assert side, "the runtime never issued a real compaction request"
    agent = [r for r in _agent_requests(run) if r not in side]
    assert agent, [r["name"] for r in run["reqs"]]
    assert all(r["sys_sha"] == agent[0]["sys_sha"] and r["tools_sha"] == agent[0]["tools_sha"] for r in side)
    for r in side:
        prior = [a for a in agent if a["name"] < r["name"]][-1]["body"]["messages"]
        assert r["body"]["messages"][: len(prior)] == prior, "compaction did not extend the cached conversation"
    assert all(r["id_slot"] is None for r in run["reqs"]), [(r["name"], r["id_slot"]) for r in run["reqs"]]
    assert all(t["rc"] == 0 for t in run["summary"]["turns"])


# ── Fidelity: the model is told the truth about itself ───────────────

def test_model_name_in_system_prompt(four):
    agent = _agent_requests(four)
    assert "- Name: canned-model" in agent[0]["system"]
    assert "__pending__" not in agent[0]["system"]


def test_date_reaches_the_model_outside_the_cached_prefix(four):
    """Today's date changed the system prompt every day; it rides on the session's first user message."""
    agent = _agent_requests(four)
    assert all("Today's date" not in r["system"] for r in agent)
    for r in agent:
        first_user = next(m for m in r["body"]["messages"] if m["role"] == "user")
        assert "Today's date: " in json.dumps(first_user["content"]), r["name"]


def test_no_todo_list_in_system_prompt(four):
    assert all("YOUR OPEN TODOS" not in r["system"] for r in four["reqs"])


# ── The check can fail: a plugin that stamps the time into the system prompt ──

def test_prefix_check_detects_a_changing_prompt():
    src = (REPO / "src/localcode/ui/plugin/localcode.ts").read_text()
    # Inject into the hook body independently of its TypeScript parameter types.
    match = re.search(r'"experimental\.chat\.system\.transform":\s*async\s*\([^)]*\)\s*=>\s*\{', src)
    assert match, "could not find the system prompt hook"
    mutated = src[:match.end()] + '\n      output.system.push("stamp " + String(Date.now()));' + src[match.end():]
    # Copy the whole plugin directory: the plugin imports its sibling modules.
    plugin_dir = Path(tempfile.mkdtemp(prefix="lc-mutant-")) / "plugin"
    shutil.copytree(REPO / "src/localcode/ui/plugin", plugin_dir)
    (plugin_dir / "localcode.ts").write_text(mutated)
    run = _run(4, plugin=str(plugin_dir))
    shas = [r["sys_sha"] for r in _agent_requests(run)]
    assert len(set(shas)) == len(shas), "mutant went undetected: prefixes were identical"


def test_forced_compaction_receives_constraints_and_checklist():
    run = _run(1, force_compaction=True)
    requests = [json.dumps(r["body"]) for r in run["reqs"]]
    compact = [r for r in requests if "Preserve in the summary:" in r]
    assert compact, "the runtime never invoked the compaction hook"
    assert any("do not edit a.py" in r for r in compact)
    assert all(t["rc"] == 0 for t in run["summary"]["turns"])


GOOD = "## Objective\n- Explain the calculator project.\n\n## Findings\n- It exports add().\n"
NO_SUMMARY = "could not be summarized"


@pytest.mark.parametrize("ctx", [None, 131072], ids=["small context", "large context"])
@pytest.mark.parametrize(("summary", "kept", "asked"), [
    ({"text": GOOD + "- half a li", "finish": "length"}, "It exports add()", 1),
    ({"text": GOOD + "- The same line again and again.\n" * 900}, "It exports add()", 1),
    ({"error": 400}, NO_SUMMARY, 1),
    ({"text": ""}, NO_SUMMARY, 2),
    ({"text": "", "reasoning": "hm " * 50, "finish": "length"}, NO_SUMMARY, 2),
], ids=["limit", "repetition", "model error", "empty", "only thinking"])
def test_the_chat_goes_on_after_a_summary_that_went_wrong(summary, kept, asked, ctx):
    from scenario_runner import run_scenario
    from scenarios import SCENARIOS
    sc = SCENARIOS["compaction"]
    if ctx:   # the same share of the context is full
        turns = [dataclasses.replace(t, responses=[{**r, **({"prompt_tokens": int(r["prompt_tokens"] * ctx / sc.ctx)} if "prompt_tokens" in r else {})}
                                                   for r in t.responses]) for t in sc.turns]
        sc = dataclasses.replace(sc, ctx=ctx, turns=turns)
    run = run_scenario(dataclasses.replace(sc, summary=summary), REPO)
    assert [t["rc"] for t in run["turns"]] == [0, 0], run["turns"]
    summaries = [r for r in run["requests"] if r["kind"] == "compaction"]
    assert len(summaries) == asked
    assert all(r["body"]["max_completion_tokens"] <= min(8192, sc.ctx // 4) for r in summaries)   # the room of one reply
    after = [r for r in run["requests"] if r["kind"].startswith("scripted") and r["n"] > summaries[-1]["n"]]
    said = json.dumps(after[0]["body"]["messages"])
    assert kept in said and "half a li" not in said and said.count("The same line again and again.") <= 1
    assert "do not edit calc.py" in said   # what the user wrote is there either way
    assert run["requests"][-1]["kind"].startswith("scripted")   # and the last question got its answer
