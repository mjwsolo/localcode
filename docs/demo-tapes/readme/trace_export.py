"""Export one real LocalCode session to the trace.jsonl format the demo prompt asked for.

Usage: python3 trace_export.py OPENCODE_DB OUT.jsonl
Reads the newest session in LocalCode's own store (opencode.db, read-only) and writes one line per step:
{"step": n, "kind": "user" | "model" | "tool", "name": ..., "detail": ..., "ms": ..., "tokens": ..., "diff": ...}
"diff" is set on file writes (every line added) and edits (old lines removed, new lines added), at most 60 lines.
"""
import json
import sqlite3
import sys

db, out = sys.argv[1], sys.argv[2]
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
sid = con.execute("select id from session_v2 where parent_id is null order by time_created desc limit 1").fetchone()[0]
rows = con.execute("select type, data from session_message where session_id=? order by seq", (sid,)).fetchall()


def detail_of(name, inp):
    if name == "todowrite" and isinstance(inp.get("todos"), list):
        todos = inp["todos"]
        done = sum(1 for t in todos if t.get("status") == "completed")
        return f"{done} of {len(todos)} done: " + "; ".join(t.get("content", "") for t in todos)[:120]
    for k in ("path", "filePath", "command", "pattern", "url", "query", "description"):
        if isinstance(inp.get(k), str) and inp[k]:
            return inp[k].splitlines()[0][:160]
    return json.dumps(inp)[:160]


def diff_of(name, inp):
    if name == "write" and isinstance(inp.get("content"), str):
        lines = ["+" + l for l in inp["content"].splitlines()]
    elif name == "edit" and isinstance(inp.get("newString"), str):
        lines = ["-" + l for l in (inp.get("oldString") or "").splitlines()] + ["+" + l for l in inp["newString"].splitlines()]
    else:
        return None
    return "\n".join(lines[:60] + ([f"... {len(lines) - 60} more lines"] if len(lines) > 60 else []))


steps = []
for kind, raw in rows:
    d = json.loads(raw)
    if kind == "user":
        steps.append({"kind": "user", "name": "prompt", "detail": d.get("text", "")[:400], "ms": 0, "tokens": 0})
        continue
    if kind != "assistant":
        continue
    t = d.get("time", {})
    out_tokens = (d.get("tokens") or {}).get("output", 0)
    items = d.get("content", [])
    first = True
    for it in items:
        if it.get("type") == "tool":
            st, tt = it.get("state", {}), it.get("time", {})
            ms = (tt.get("completed") or tt.get("ran") or tt.get("created", 0)) - tt.get("created", 0)
            inp = st.get("input") or {}
            step = {"kind": "tool", "name": it.get("name", "tool"), "detail": detail_of(it.get("name"), inp),
                    "ms": max(ms, 0), "tokens": out_tokens if first else 0}
            diff = diff_of(it.get("name"), inp)
            if diff:
                step["diff"] = diff
            steps.append(step)
            first = False
        elif it.get("type") == "text" and it.get("text", "").strip():
            ms = (t.get("completed") or t.get("created", 0)) - t.get("created", 0)
            steps.append({"kind": "model", "name": "reply", "detail": it["text"].strip()[:400], "ms": max(ms, 0),
                          "tokens": out_tokens if first else 0})
            first = False

with open(out, "w") as f:
    for i, s in enumerate(steps, 1):
        f.write(json.dumps({"step": i, **s}) + "\n")
print(f"{len(steps)} steps -> {out}")
