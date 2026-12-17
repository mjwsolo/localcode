"""Snapshot scenarios: scripted model responses that drive the real UI and plugin.

Every scenario, file and reply here is synthetic. A turn is what the user types plus the
model's scripted replies for that turn, in order. The server answers compaction requests
from `summary` without consuming a reply, and answers anything past the script with
"Unscripted reply.", which the snapshot marks: a new request the UI starts sending shows
up as a snapshot diff.

`known_issue` marks a scenario whose prefix assertions fail today. Its snapshot still
records the current behaviour; the assertion is an expected failure (strict, so a fix
must remove the mark).
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field


@dataclass
class Turn:
    prompt: str
    responses: list[dict]
    files: list[str] = field(default_factory=list)   # attached with `run -f`
    new_session: bool = False                         # a fresh session in the same workspace
    interrupt: bool = False                           # SIGINT once the scripted stream stalls


@dataclass
class Scenario:
    name: str
    description: str
    turns: list[Turn]
    workspace: dict[str, str | bytes] = field(default_factory=dict)
    ctx: int = 32768
    vision: bool = False
    summary: str = "## Objective\n- Answer questions about the demo project.\n\n## Next Move\n1. (none)"
    known_issue: str = ""
    # The system prompt may legitimately differ from first_turn's (normalised) here.
    own_system_prompt: bool = False


def _png(w: int = 4, h: int = 4) -> bytes:
    """A tiny deterministic PNG (a red square)."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


BASE = {
    "README.md": "# demo\n\nA tiny calculator project used by the LocalCode snapshot scenarios.\n",
    "calc.py": "def add(a, b):\n    return a + b\n",
    "test_calc.py": "import unittest\n\nfrom calc import add\n\n\nclass AddTest(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
}
# A long, plain text file: its read result is long enough to be abbreviated in later turns.
NOTES = "".join(f"Note {i:03d}: the calculator keeps every intermediate value as an integer.\n" for i in range(1, 61))


def call(name: str, **args) -> dict:
    return {"name": name, "args": args}


def W(path: str) -> str:
    """A workspace-relative path; the runner passes absolute paths, as models do."""
    return "{WS}/" + path


SCENARIOS_LIST = [
    Scenario(
        "first_turn",
        "One question, one read, one answer: the request a new session starts with.",
        [Turn("What does calc.py do?", [
            {"tool_calls": [call("read", path=W("calc.py"))]},
            {"text": "calc.py defines add(a, b), which returns the sum of its two arguments."},
        ])],
        BASE,
    ),
    Scenario(
        "multi_turn",
        "Two turns in one session, then a new session in the same workspace. The prefix must not change.",
        [
            Turn("Read README.md and tell me what this project is.", [
                {"tool_calls": [call("read", path=W("README.md"))]},
                {"text": "It is a tiny calculator project."},
            ]),
            Turn("Which function does it export?", [
                {"tool_calls": [call("grep", pattern="^def ", path="{WS}")]},
                {"text": "It exports add(a, b), in calc.py."},
            ]),
            Turn("Hello again. Is the calculator tested?", [
                {"tool_calls": [call("glob", pattern="test_*.py")]},
                {"text": "Yes: test_calc.py tests add()."},
            ], new_session=True),
        ],
        BASE,
    ),
    Scenario(
        "todo_flow",
        "todowrite plans three steps; the user limits the first turn to step 1, so the plugin's "
        "open-todo nudge fires once, carrying the open todos (never in the system prompt). The model "
        "keeps the user's limit, so after the verification nudge's check the open-todo nudge stays quiet "
        "for the rest of the turn. The next turn is a new process (`run --continue`): the open todos are "
        "restored from the session's state on disk and ride on its user message, and the turn finishes the plan.",
        [
            Turn("Add a docstring to add() in calc.py, add a sub(a, b) function, then run the tests. Do only the first step for now.", [
                {"tool_calls": [call("todowrite", todos=[
                    {"content": "Add a docstring to add()", "status": "in_progress", "priority": "medium"},
                    {"content": "Add sub(a, b)", "status": "pending", "priority": "medium"},
                    {"content": "Run the tests", "status": "pending", "priority": "medium"}])]},
                {"tool_calls": [call("edit", path=W("calc.py"), oldString="def add(a, b):\n", newString='def add(a, b):\n    """Return a + b."""\n')]},
                {"tool_calls": [call("todowrite", todos=[
                    {"content": "Add a docstring to add()", "status": "completed", "priority": "medium"},
                    {"content": "Add sub(a, b)", "status": "pending", "priority": "medium"},
                    {"content": "Run the tests", "status": "pending", "priority": "medium"}])]},
                {"text": "Step 1 is done: add() has a docstring."},
                # The open-todo nudge: the user limited the work, so stop.
                {"text": "You asked for step 1 only. Still open: add sub(a, b), run the tests."},
                # The verification nudge: run the smallest relevant check.
                {"tool_calls": [call("shell", command="python3 -m unittest -q")]},
                # The model already kept the user's limit: no second open-todo nudge this turn.
                {"text": "The tests pass. Step 1 is done; as you asked, add sub(a, b) and run the tests are still open."},
            ]),
            Turn("Now do the rest.", [
                {"tool_calls": [call("edit", path=W("calc.py"), oldString="    return a + b\n", newString="    return a + b\n\n\ndef sub(a, b):\n    return a - b\n")]},
                {"tool_calls": [call("todowrite", todos=[
                    {"content": "Add a docstring to add()", "status": "completed", "priority": "medium"},
                    {"content": "Add sub(a, b)", "status": "completed", "priority": "medium"},
                    {"content": "Run the tests", "status": "in_progress", "priority": "medium"}])]},
                {"tool_calls": [call("shell", command="python3 -m unittest -q")]},
                {"tool_calls": [call("todowrite", todos=[
                    {"content": "Add a docstring to add()", "status": "completed", "priority": "medium"},
                    {"content": "Add sub(a, b)", "status": "completed", "priority": "medium"},
                    {"content": "Run the tests", "status": "completed", "priority": "medium"}])]},
                {"text": "All done: sub(a, b) is added and the tests pass."},
            ]),
        ],
        BASE,
    ),
    Scenario(
        "tool_error_recovery",
        "A read of a missing file fails; the model searches and recovers.",
        [Turn("What does helpers.py contain?", [
            {"tool_calls": [call("read", path=W("helpers.py"))]},
            {"tool_calls": [call("glob", pattern="*.py")]},
            {"tool_calls": [call("read", path=W("calc.py"))]},
            {"text": "There is no helpers.py. The only module is calc.py, which defines add(a, b)."},
        ])],
        BASE,
    ),
    Scenario(
        "outside_write_refused",
        "A write outside the project asks for permission; a headless run refuses it and the model reports that.",
        [Turn("Save a note saying 'hello' to ~/note.txt.", [
            {"tool_calls": [call("write", path="{HOME}/note.txt", content="hello\n")]},
            {"text": "I could not write ~/note.txt: writing outside the project needs your permission."},
        ])],
        BASE,
    ),
    Scenario(
        "compaction",
        "A small context fills up: the summary request and the first request after compaction.",
        [
            Turn("Read README.md and calc.py. Constraint: do not edit calc.py.", [
                {"tool_calls": [call("read", path=W("README.md"))], "prompt_tokens": 1200},
                {"tool_calls": [call("read", path=W("calc.py"))], "prompt_tokens": 15500},
                {"text": "README.md describes a calculator; calc.py defines add()."},
            ]),
            Turn("Now tell me what test_calc.py checks.", [
                {"tool_calls": [call("read", path=W("test_calc.py"))]},
                {"text": "It checks that add(2, 3) == 5."},
            ]),
        ],
        BASE,
        ctx=16384,
        summary="## Objective\n- Explain the calculator project. Do not edit calc.py.\n\n## Files\n- README.md, calc.py (read)\n\n## Next Move\n1. Answer the next question.",
    ),
    Scenario(
        "compaction_facts",
        "Facts given in chat and in a notes file, then two compactions whose summaries drop them (a lossy "
        "model): the user's own earlier messages ride word for word at the end of each checkpoint, fixed for "
        "that checkpoint, and the summary request asks for user-given facts in full.",
        [
            Turn("Keep in mind for this session: the staging host is stage-4.internal, and never edit calc.py. Read README.md.", [
                {"tool_calls": [call("read", path=W("README.md"))], "prompt_tokens": 1200},
                {"text": "Noted. README.md describes a tiny calculator project.", "prompt_tokens": 1300},
            ]),
            Turn("Read SETUP.md and remember what it says.", [
                {"tool_calls": [call("read", path=W("SETUP.md"))], "prompt_tokens": 1400},
                {"text": "Done.", "prompt_tokens": 15500},
            ]),
            Turn("What does test_calc.py check?", [
                {"tool_calls": [call("read", path=W("test_calc.py"))], "prompt_tokens": 1500},
                {"text": "It checks that add(2, 3) == 5.", "prompt_tokens": 15600},
            ]),
            Turn("Without opening any file: what is the staging host?", [
                {"text": "stage-4.internal"},
            ]),
        ],
        {**BASE, "SETUP.md": "# Setup\n\nThe build cache lives in .cache/build-7.\n"},
        ctx=16384,
        summary="## Objective\n- Answer questions about the calculator project.\n\n## Next Move\n1. Answer the next question.",
    ),
    Scenario(
        "lean_history",
        "Lean steps: earlier turns are only abbreviated when that reclaims enough context, so a "
        "short follow-up resends the previous turn unchanged and the cached prefix holds.",
        [
            Turn("Read NOTES.md and tell me how values are stored.", [
                {"tool_calls": [call("read", path=W("NOTES.md"))]},
                {"reasoning": "Every note says integers.", "text": "Every intermediate value is kept as an integer."},
            ]),
            Turn("And what does README.md say?", [
                {"tool_calls": [call("read", path=W("README.md"))]},
                {"text": "It says this is a tiny calculator project."},
            ]),
        ],
        {**BASE, "NOTES.md": NOTES},
    ),
    Scenario(
        "image_attachment",
        "An image attached with `run -f` while the supervisor reports a vision-capable model.",
        [Turn("What colour is this square?", [
            {"text": "The square is red."},
        ], files=["square.png"])],
        {**BASE, "square.png": _png()},
        vision=True,
    ),
    Scenario(
        "interrupt_resume",
        "The answer stream is interrupted mid-reply (Ctrl+C); the next turn resumes the session.",
        [
            Turn("Explain calc.py in detail.", [
                {"tool_calls": [call("read", path=W("calc.py"))]},
                {"text": "calc.py has one function. add(a, b) takes", "stall": True},
            ], interrupt=True),
            Turn("Go on.", [
                {"text": "add(a, b) takes two numbers and returns their sum."},
            ]),
        ],
        BASE,
    ),
    Scenario(
        "reopen_retrieval",
        "A session is reopened (the next turn is a new process, as `--continue` gives): the project's "
        "current source matching the question rides on the reopened user message, after the question, "
        "and is sent the same way in every later request, so the cached prefix holds. A question that "
        "names nothing in the project gets none.",
        [
            Turn("Read server.py and tell me the default port.", [
                {"tool_calls": [call("read", path=W("server.py"))]},
                {"text": "The default port is 8080 (DEFAULT_PORT in server.py)."},
            ]),
            Turn("How long is the request timeout, and what happens when a request exceeds it?", [
                {"text": "REQUEST_TIMEOUT_S is 30 seconds; handle() raises TimeoutError past it (server.py lines 5-10)."},
            ]),
            Turn("Thanks, that is all.", [
                {"text": "You're welcome."},
            ]),
        ],
        {**BASE, "server.py": (
            "import time\n\nDEFAULT_PORT = 8080\n\nREQUEST_TIMEOUT_S = 30\n\n\n"
            "def handle(request, started):\n"
            "    if time.monotonic() - started > REQUEST_TIMEOUT_S:\n"
            "        raise TimeoutError(\"request exceeded the timeout\")\n"
            "    return request.upper()\n"
        )},
    ),
    Scenario(
        "long_output_truncated",
        "A shell command prints far more than the preview limit; the model sees a truncated result and where the rest is saved.",
        [Turn("Print the numbers 1 to 20000 and tell me the last one.", [
            {"tool_calls": [call("shell", command="seq 1 20000")]},
            {"text": "The last number is 20000."},
        ])],
        BASE,
    ),
]

SCENARIOS = {s.name: s for s in SCENARIOS_LIST}
