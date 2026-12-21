"""Export one real LocalCode session to the trace.jsonl format the demo prompt asked for.

Usage: python3 trace_export.py OPENCODE_DB OUT.jsonl
Reads the newest session in LocalCode's own store (opencode.db, read-only) and writes one line per step:
{"step": n, "kind": "user" | "model" | "tool", "name": ..., "detail": ..., "ms": ..., "tokens": ...}
"""
import json
import sqlite3
import sys

db, out = sys.argv[1], sys.argv[2]
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
sid = con.execute("select id from session_v2 where parent_id is null order by time_created desc limit 1").fetchone()[0]
rows = con.execute("select type, data from session_message where session_id=? order by seq", (sid,)).fetchall()


def detail_of(name, inp):
    for k in ("path", "filePath", "command", "pattern", "url", "query", "description"):
        if isinstance(inp.get(k), str) and inp[k]:
            return inp[k].splitlines()[0][:160]
    return json.dumps(inp)[:160]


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
            steps.append({"kind": "tool", "name": it.get("name", "tool"), "detail": detail_of(it.get("name"), st.get("input") or {}),
                          "ms": max(ms, 0), "tokens": out_tokens if first else 0})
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
