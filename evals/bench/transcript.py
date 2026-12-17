"""Process metrics from one trial's UI events (`localcode-ui run --format json`).

The events are the ones the runner already saves as `.eval/events-turn<N>.jsonl`.
Every count here describes how the run went, not whether it passed: a trial is
graded on its final state by its own grader. Definitions:

- calls: tool calls that reached a final status (completed or error).
- loop_calls: a call identical to an earlier one (same tool, same arguments)
  with no state change in between, counted from its 5th occurrence in such a
  run. Running the same test again after an edit is not a loop: any successful
  write, edit or patch, or a shell command that is not read-only, resets the
  count. loops: how many such runs reached 5.
- invalid: calls that failed for a reason the model caused (bad arguments,
  unknown tool) and that are not one of the kinds below.
- printed: tool calls written out as text instead of emitted.
- refused: calls the harness refused (permission policy, path guards).
- missing_file: calls on a path that does not exist.
- edit_miss: edits whose old text was not found in the file.
- rewrites: a full-file write to a path this trial had already written or
  edited, or that existed before the trial (a whole-file rewrite where an
  edit would do).
- questions: turns that ended by asking the user whether or how to proceed,
  plus calls to the `question` tool.
- failed_calls: every call that ended in error, plus printed calls. A trial
  "survives a tight error budget" when it passed with fewer than 3.

Pure standard library: the same file runs in the scorer, the report and tests.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

WRITE_TOOLS = {"write"}
EDIT_TOOLS = {"edit", "multiedit", "patch", "apply_patch"}
READ_ONLY_SHELL = re.compile(
    r"^\s*(cd\s+\S+\s*&&\s*)?(ls|cat|head|tail|wc|grep|rg|find|pwd|echo|which|file|stat|tree|"
    r"git\s+(status|diff|log|show)|python3?\s+-m\s+pytest|pytest|node\s+--test|npm\s+test|"
    r"python3?\s+-c\s+['\"]import)\b")
NARRATED_CALL_RE = re.compile(
    r'<(?:tool_call|function_call|invoke|function=)[\s>]|"(?:name|tool_name|function)"\s*:\s*"[a-z_]+"\s*,\s*"(?:arguments|parameters|input)"\s*:', re.I)
MISSING_RE = re.compile(r"no such file|not found|does not exist|ENOENT|cannot find (the )?(file|path)|file not found", re.I)
EDIT_MISS_RE = re.compile(r"oldString|old_string|could not find|not found in (the )?(file|content)|no match|did not match|found multiple|appears \d+ times", re.I)
# "cannot ask the user for permission ... the request was rejected" is the current UI's headless refusal.
REFUSED_RE = re.compile(r"rejected permission|cannot ask the user for permission|the request was rejected|permission denied by|"
                        r"not allowed|outside (the )?(workspace|project)|refus", re.I)
ASK_RE = re.compile(
    r"(should i|shall i|would you like( me)? to|do you want( me)? to|want me to|may i|can i proceed|"
    r"let me know (if|whether|how) (you|i)|before i (proceed|continue)|please confirm|confirm (that|whether|if))[^.?!]*\?", re.I)


def _signature(tool: str, args) -> str:
    return hashlib.sha256(json.dumps([tool, args], sort_keys=True, default=str).encode()).hexdigest()


def _path_of(args: dict) -> str | None:
    for k in ("filePath", "file_path", "path", "file"):
        v = args.get(k) if isinstance(args, dict) else None
        if isinstance(v, str) and v:
            return v
    return None


def read_events(eval_dir: Path) -> list[list[dict]]:
    """Events per turn from `.eval/events-turn<N>.jsonl`, in turn order."""
    files = sorted(eval_dir.glob("events-turn*.jsonl"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    turns = []
    for f in files:
        rows = []
        for line in f.read_text(errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        turns.append(rows)
    return turns


def analyze(turns: list[list[dict]], existing_files: set[str] | None = None, workspace: str | None = None) -> dict:
    """Counts for one trial. `turns` is a list of event lists, one per turn."""
    existing = {p.lstrip("./") for p in (existing_files or set())}
    root = (workspace or "").rstrip("/") + "/" if workspace else None

    def rel(p: str) -> str:
        if root and p.startswith(root):
            p = p[len(root):]
        return p.lstrip("./")

    c = dict(calls=0, loop_calls=0, loops=0, invalid=0, printed=0, refused=0, missing_file=0, edit_miss=0,
             rewrites=0, questions=0, failed_calls=0, writes=0, edits=0)
    seen_ids: set[str] = set()
    written: set[str] = set()
    streak: dict[str, int] = {}          # signature -> occurrences since the last state change
    looped: set[str] = set()
    for events in turns:
        last_text = ""
        for e in events:
            kind = e.get("type")
            part = e.get("part") or {}
            if kind == "text":
                txt = str(part.get("text") or e.get("text") or "")
                if txt.strip():
                    last_text = txt
                if NARRATED_CALL_RE.search(txt):
                    c["printed"] += 1
                    c["failed_calls"] += 1
                continue
            if kind != "tool_use":
                continue
            st = part.get("state") or {}
            status = st.get("status")
            if status not in ("completed", "error"):
                continue
            cid = str(part.get("callID") or part.get("id") or "")
            if cid:
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
            tool = str(part.get("tool") or "tool")
            args = st.get("input") if isinstance(st.get("input"), dict) else {}
            c["calls"] += 1
            if tool == "question":
                c["questions"] += 1
            sig = _signature(tool, args)
            streak[sig] = streak.get(sig, 0) + 1
            if streak[sig] >= 5:
                c["loop_calls"] += 1
                if sig not in looped:
                    looped.add(sig); c["loops"] += 1
            changed = False
            if status == "error":
                c["failed_calls"] += 1
                msg = str(st.get("error") or "")
                if REFUSED_RE.search(msg) or msg.startswith("SYSTEM:"):
                    c["refused"] += 1
                elif tool in EDIT_TOOLS and EDIT_MISS_RE.search(msg):
                    c["edit_miss"] += 1
                elif MISSING_RE.search(msg):
                    c["missing_file"] += 1
                else:
                    c["invalid"] += 1
            else:
                path = _path_of(args)
                if tool in WRITE_TOOLS:
                    c["writes"] += 1; changed = True
                    if path:
                        r = rel(path)
                        if r in written or r in existing:
                            c["rewrites"] += 1
                        written.add(r)
                elif tool in EDIT_TOOLS:
                    c["edits"] += 1; changed = True
                    if path:
                        written.add(rel(path))
                elif tool == "bash":
                    cmd = str(args.get("command") or "")
                    changed = not READ_ONLY_SHELL.search(cmd)
            if changed:
                streak = {}
                looped = set()
        if last_text and ASK_RE.search(last_text[-600:]):
            c["questions"] += 1
    return c


RATE_KEYS = ("loop_calls", "invalid", "printed", "refused", "missing_file", "edit_miss", "rewrites", "questions")


def per_100_calls(rows: list[dict]) -> dict[str, float | None]:
    """Pooled rates over many trials: events per 100 tool calls."""
    calls = sum(r.get("calls", 0) or 0 for r in rows)
    return {k: (100.0 * sum(r.get(k, 0) or 0 for r in rows) / calls if calls else None) for k in RATE_KEYS}
