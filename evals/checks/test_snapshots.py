"""Request snapshots: every byte LocalCode sends the model, reviewed as a diff.

Each scenario (scenarios.py) drives the real `localcode-ui run` and plugin against a
scripted server (scenario_server.py). The captured requests are rendered as normalised
text (snapshot.py) and compared with evals/checks/snapshots/test_snapshots/test_requests_match_snapshot[<scenario>].snap
by syrupy.
No model, no GPU.

  python -m pytest evals/checks/test_snapshots.py -q                       check
  python -m pytest evals/checks/test_snapshots.py -q --snapshot-update     accept changes
  python -m pytest evals/checks/test_snapshots.py -q -k compaction         one scenario

A change to the system prompt, tool schemas, injected context or compaction output fails
here until the snapshot is updated, so it shows up in the PR as a snapshot diff. Early
prefix changes re-read the whole prompt for every user, every turn: review them as such.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from syrupy.extensions.single_file import SingleFileSnapshotExtension, WriteMode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scenario_runner import run_scenario  # noqa: E402
from scenarios import SCENARIOS, SCENARIOS_LIST  # noqa: E402
from snapshot import fingerprint, history_problems, normalised_system, prefix_problems, render, render_prefix  # noqa: E402

REPO = Path(os.environ.get("LOCALCODE_CHECK_REPO") or HERE.parents[1]).resolve()
NAMES = [s.name for s in SCENARIOS_LIST]


class ScenarioSnapshot(SingleFileSnapshotExtension):
    """One plain-text file per scenario, syrupy's own layout:
    evals/checks/snapshots/test_snapshots/test_requests_match_snapshot[<scenario>].snap"""
    _write_mode = WriteMode.TEXT
    file_extension = "snap"

    @classmethod
    def dirname(cls, *, test_location) -> str:
        return str(HERE / "snapshots" / test_location.basename)


@pytest.fixture
def snap(snapshot):
    return snapshot.use_extension(ScenarioSnapshot)


@pytest.fixture(scope="module")
def runs(request):
    """Run the selected scenarios in parallel, once per session (each takes a few seconds)."""
    wanted = sorted({item.callspec.params["name"] for item in request.session.items
                     if getattr(item, "callspec", None) and "name" in item.callspec.params
                     and item.module.__name__ == request.module.__name__})
    if "first_turn" not in wanted:
        wanted.append("first_turn")   # the reference prefix for the cross-scenario check
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {n: pool.submit(run_scenario, SCENARIOS[n], REPO) for n in wanted}
        return {n: f.result() for n, f in futures.items()}


def _run(runs, name):
    res = runs[name]
    for t in res["turns"]:
        if not t.get("interrupt"):
            assert t["rc"] == 0, f"turn {t['prompt']!r} exited {t['rc']}"
    return res


@pytest.mark.parametrize("name", NAMES)
def test_requests_match_snapshot(runs, snap, name):
    assert render(SCENARIOS[name], _run(runs, name)) == snap


def test_prefix_matches_snapshot(runs, snap):
    """The full system prompt and tool schemas, so a prefix change reads as text, not a hash."""
    assert render_prefix(_run(runs, "first_turn")) == snap


@pytest.mark.parametrize("name", NAMES)
def test_prefix_identical_within_and_across_sessions(runs, name):
    sc = SCENARIOS[name]
    problems = prefix_problems(_run(runs, name))
    if sc.known_issue and problems:
        pytest.xfail(sc.known_issue)
    assert not problems, problems


@pytest.mark.parametrize("name", NAMES)
def test_each_request_extends_the_previous(runs, name):
    """Within a session a request keeps the previous request's conversation as its prefix,
    except right after a compaction summary."""
    sc = SCENARIOS[name]
    problems = history_problems(_run(runs, name))
    if sc.known_issue and problems:
        pytest.xfail(sc.known_issue + " " + "; ".join(problems))
    assert not problems, problems
    assert not sc.known_issue, f"{name} is marked as a known issue but its prefix is now stable: remove the mark"


@pytest.mark.parametrize("name", [n for n in NAMES if n != "first_turn"])
def test_same_system_prompt_as_a_first_turn(runs, name):
    """Every scenario's normalised system prompt and tools match first_turn's: no feature
    (todos, images, compaction, errors) may reach into the cached prefix."""
    if SCENARIOS[name].own_system_prompt:
        pytest.skip("this scenario declares its own system prompt")
    ref, res = normalised_system(_run(runs, "first_turn")), normalised_system(_run(runs, name))
    if SCENARIOS[name].vision:
        # webfetch says what an image URL returns, which depends on whether the loaded model sees
        # images (UI patch 0045). Fixed for a model, so it never changes within a session's prefix.
        res = (res[0], _without_image_note(res[1])); ref = (ref[0], _without_image_note(ref[1]))
    assert fingerprint(res) == fingerprint(ref), (ref, res)


_IMAGE_NOTES = (" This model cannot see images, so fetching an image URL shows nothing.",
                " An image URL returns the picture for you to look at; pages end with a list of their image URLs.")


def _without_image_note(tools):
    text = json.dumps(tools)
    for note in _IMAGE_NOTES:
        text = text.replace(note, "")
    return json.loads(text)


def _user_text(message) -> str:
    c = message.get("content")
    return c if isinstance(c, str) else "\n".join(p.get("text", "") for p in c or [] if isinstance(p, dict))


@pytest.mark.parametrize("name", ["todo_flow"])
def test_todos_survive_continue_and_nudge_once_per_turn(runs, name):
    """Bugs found by this track: the open-todo nudge fired twice in a turn the user had limited to
    step 1, and `run --continue` (a new process) lost the open todos."""
    res = _run(runs, name)
    by_n = {r["n"]: r["body"] for r in res["requests"]}
    turn1, turn2 = res["turns"]
    last1 = by_n[turn1["requests"][-1]]["messages"]
    nudges = [m for m in last1 if m["role"] == "user" and "unfinished todo(s)" in _user_text(m)]
    assert len(nudges) == 1, [_user_text(m)[:80] for m in nudges]
    first2 = by_n[turn2["requests"][0]]["messages"]
    asked = [m for m in first2 if m["role"] == "user" and _user_text(m).startswith("Now do the rest.")]
    assert asked
    continued = _user_text(asked[-1])
    assert "\n\nOPEN TODOS FROM AN EARLIER REQUEST" in continued
    assert "2. [ ] Add sub(a, b)" in continued and "3. [ ] Run the tests" in continued


@pytest.mark.parametrize("name", ["compaction"])
def test_compaction_keeps_user_facts_and_the_date(runs, name):
    """The summary request asks for user-given facts word for word, and the first request after the
    compaction still carries the session's date (the checkpoint is its first user message)."""
    res = _run(runs, name)
    bodies = [r["body"] for r in res["requests"]]
    summary = [b for b in bodies if any("Summary guidance from LocalCode" in _user_text(m) for m in b["messages"])]
    assert summary and "Copy word for word" in json.dumps(summary[0])
    after = [b for b in bodies if b["messages"][1]["role"] == "user" and "<conversation-checkpoint>" in _user_text(b["messages"][1]).splitlines()]
    assert after, "no request after the compaction"
    assert all("Today's date: " in _user_text(b["messages"][1]) for b in after)


@pytest.mark.parametrize("name", ["compaction_facts"])
def test_user_facts_survive_lossy_summaries(runs, name):
    """Bench finding (survives_compaction): after a compaction the model no longer knew a port and a code word the
    user had asked it to remember. Two causes, both fixed: at windows under about 106K tokens the runtime sent the
    summarizer the history before the kept tail and cut LocalCode's guidance off with that tail; and a summary that
    leaves the facts out loses them for good. Here the scripted summaries drop every fact, as a weak model's can."""
    res = _run(runs, name)
    reqs = res["requests"]
    summaries = [r for r in reqs if r["kind"] == "compaction"]
    assert len(summaries) == 2, [r["kind"] for r in reqs]
    for r in summaries:
        text = json.dumps(r["body"]["messages"])
        assert "Summary guidance from LocalCode" in text and "Copy word for word" in text
        assert "That never applies to what the user stated or asked you to remember" in text
    after = [r for r in reqs if r["kind"] != "compaction" and "<conversation-checkpoint>" in _user_text(r["body"]["messages"][1])]
    assert len(after) >= 2, "no request after the compactions"
    first_said = "Keep in mind for this session: the staging host is stage-4.internal, and never edit calc.py. Read README.md."
    for r in after:
        checkpoint = _user_text(r["body"]["messages"][1])
        assert "<earlier-user-messages>\nWhat the user wrote earlier in this session, word for word" in checkpoint
        assert first_said in checkpoint and "Read SETUP.md and remember what it says." in checkpoint
    # The last turn's request is answered from the user's own words, not from the summary.
    last = res["turns"][-1]["requests"]
    final = next(r for r in reqs if r["n"] == last[-1])
    assert "stage-4.internal" not in json.dumps(final["body"]["messages"][1]).split("<summary>")[1].split("</summary>")[0]
    assert "stage-4.internal" in _user_text(final["body"]["messages"][1])
    # The second checkpoint's record adds the message that came after the first one.
    assert "What does test_calc.py check?" in _user_text(final["body"]["messages"][1])
    # Each finished turn's closing reply rides with the message it answered.
    assert "[Assistant]: Noted. README.md describes a tiny calculator project." in _user_text(final["body"]["messages"][1])


# ── The renderer itself (no UI) ──────────────────────────────────────

def _body(system="S", msgs=(), tools=({"type": "function", "function": {"name": "read"}},)):
    return {"model": "m", "messages": [{"role": "system", "content": system}, *msgs], "tools": list(tools)}


def test_divergence_marks_where_the_prefix_breaks():
    from snapshot import divergence
    u = {"role": "user", "content": "hi"}; a = {"role": "assistant", "content": "x" * 900}
    assert divergence(_body(msgs=[u]), _body(msgs=[u, a])) == ("extends", None)
    assert divergence(_body(msgs=[u, a]), _body(msgs=[u, {**a, "content": "x" * 10}])) == ("diverged", 1)
    assert divergence(_body(msgs=[u]), _body(system="S2", msgs=[u])) == ("diverged", -1)
    assert divergence(_body(msgs=[u]), _body(msgs=[u], tools=())) == ("diverged", -2)


def test_normaliser_hides_machine_and_run_specific_values():
    from snapshot import Normalizer
    n = Normalizer({"workspace": "/private/var/folders/ab/T/lcsnap-1/ws", "home": "/private/var/folders/ab/T/lcsnap-1/home"}, [51234])
    text = n("cd /var/folders/ab/T/lcsnap-1/ws && cat /private/var/folders/ab/T/lcsnap-1/home/x; "
             "Today's date: Thu Dec 17 2026; 127.0.0.1:51234; ses_0123456789abcdef; took 1.25s")
    assert text == "cd <WORKSPACE> && cat <HOME>/x; Today's date: <DATE>; 127.0.0.1:<PORT>; <SESSION_ID>; took <DURATION>"
    assert n("/Users/someone/.zshenv:.:4: no such file") == "<USER_HOME>/.zshenv:.:4: no such file"


def test_prefix_problems_catch_a_changed_system_prompt():
    from snapshot import prefix_problems
    u = {"role": "user", "content": "hi"}
    result = {"turns": [{"new_session": True, "requests": [1, 2]}],
              "requests": [{"n": 1, "kind": "x", "body": _body(msgs=[u])}, {"n": 2, "kind": "x", "body": _body(system="S at 12:01", msgs=[u])}]}
    assert prefix_problems(result) and "within a session" in prefix_problems(result)[0]
