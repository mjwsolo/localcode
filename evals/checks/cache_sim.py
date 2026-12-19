#!/usr/bin/env python3
"""How much prompt a long session makes llama-server read again, without a model.

The real `localcode-ui run` (with LocalCode's plugin and launcher config) works through a scripted
coding session against a server that does only the cache arithmetic: the longest common prefix with
what the slot holds, cut back to the last context checkpoint as hybrid and sliding-window models
(Qwen 3.5+, Gemma 4) require. The budget in /status comes from ui/context_budget.py, for a given
prompt-reading speed.

  cache_sim.py --ctx 65536 --pp 150 --shape agent|chat [--steps 60] [--ui PATH]
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))
from http_fixture import LoopbackHTTPServer  # noqa: E402
from scenario_runner import _free_port, _wait, _write_workspace  # noqa: E402

CHARS_PER_TOKEN = 3.4          # code and JSON, as the Qwen and Gemma tokenizers count them
CHECKPOINTS = 8
MARKERS = ("[Summary guidance from LocalCode", "summarize the conversation", "Update the existing checkpoint")
SUMMARY = "## Objective\n- Port the billing package and keep its tests green.\n\n## Requirements\n- Keep the public names.\n\n## Work State\n" \
    + "".join(f"- module_{i:02d}.py was read and its handlers were updated; the tests for it pass.\n" for i in range(45)) + "\n## Next Move\n1. Continue with the next module.\n"


def module(i: int, lines: int) -> str:
    r = random.Random(i)
    return "".join(f"def handler_{i}_{n}(record, rate={r.randint(1, 99)}):\n    return record.amount * rate + {r.randint(1000, 9999)}\n" for n in range(lines // 2))


class Sim:
    def __init__(self, ctx: int, budget: int, steps_per_turn: int) -> None:
        self.ctx, self.budget, self.steps = ctx, budget, steps_per_turn
        self.slot, self.marks, self.calls, self.in_turn, self.rows = "", [], 0, 0, []
        self.lock = threading.Lock()

    @staticmethod
    def render(body: dict) -> str:
        system = [m for m in body["messages"] if m["role"] == "system"]
        rest = [m for m in body["messages"] if m["role"] != "system"]
        return json.dumps([system, body.get("tools") or []]) + "".join("\n" + json.dumps(m, sort_keys=True) for m in rest)

    def serve(self, body: dict) -> tuple[str, dict]:
        with self.lock:
            text = self.render(body)
            common = len(os.path.commonprefix([self.slot, text]))
            at = max((m for m in self.marks if m <= common), default=0)
            size = int(len(text) / CHARS_PER_TOKEN)
            last = body["messages"][-1]
            summary = last["role"] == "user" and any(m in json.dumps(last["content"]) for m in MARKERS)
            kind = "summary" if summary else "step"
            self.rows.append({"kind": kind, "prompt": size, "read": int((len(text) - at) / CHARS_PER_TOKEN),
                              "read_plain": int((len(text) - common) / CHARS_PER_TOKEN), "tools": len(body.get("tools") or [])})
            self.slot = text
            head = len(json.dumps([[m for m in body["messages"] if m["role"] == "system"], body.get("tools") or []]))
            self.marks = [m for m in self.marks if m <= common and m != head][-(CHECKPOINTS - 1):] + [head, len(text)]
            if size > self.ctx:
                return "overflow", {"n": size}
            if summary:
                return "text", {"text": SUMMARY, "prompt": size}
            self.in_turn += 1
            if self.in_turn > self.steps:
                self.in_turn = 0
                return "text", {"text": "Those modules are done and their tests pass.", "prompt": size}
            self.calls += 1
            i = self.calls
            if i % 3:
                call = ("read", {"path": f"{self.ws}/pkg/module_{i:03d}.py"})
            else:
                call = ("write", {"path": f"{self.ws}/out/port_{i:03d}.py", "content": module(1000 + i, 70)})
            return "call", {"name": call[0], "args": call[1], "id": f"call_{i:04d}", "prompt": size}


def handler(sim: Sim, alias: str, port: int):
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a): pass

        def _json(self, obj, code=200):
            d = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)

        def do_GET(self):
            p = self.path.split("?")[0]
            self._json({
                "/status": {"state": "ready", "model": alias, "detail": "", "pct": None, "current": alias, "port": port, "ctx": sim.ctx,
                            "budget": sim.budget, "group": None, "filename": None, "vision": False, "vision_available": False, "vision_size_gb": 0.0},
                "/slots": [{"id": 0, "n_ctx": sim.ctx, "is_processing": False}], "/health": {"status": "ok"}, "/progress": {},
                "/v1/models": {"object": "list", "data": [{"id": alias, "object": "model"}]}, "/voice/status": {"available": False},
                "/props": {"total_slots": 1, "default_generation_settings": {"n_ctx": sim.ctx}}}.get(p, {"ok": True}))

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if not self.path.endswith("/chat/completions"):
                return self._json({"ok": True})
            kind, r = sim.serve(json.loads(raw))
            if kind == "overflow":
                return self._json({"error": {"code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": r["n"], "n_ctx": sim.ctx,
                                             "message": f"request ({r['n']} tokens) exceeds the available context size ({sim.ctx} tokens), try increasing it"}}, 400)
            base = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": alias}
            if kind == "text":
                delta, finish, out = {"content": r["text"]}, "stop", len(r["text"])
            else:
                args = json.dumps(r["args"])
                delta, finish, out = {"tool_calls": [{"index": 0, "id": r["id"], "type": "function", "function": {"name": r["name"], "arguments": args}}]}, "tool_calls", len(args)
            n = int(out / CHARS_PER_TOKEN)
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close"); self.end_headers()
            for c in ({**base, "choices": [{"index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": None}]},
                      {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                       "usage": {"prompt_tokens": r["prompt"], "completion_tokens": n, "total_tokens": r["prompt"] + n}}):
                self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
    return H


def run(ctx: int, pp: float, shape: str, steps: int, ui: Path, budget: int | None = None) -> dict:
    from localcode.ui import context_budget as cb
    if budget is None:
        reserve = cb.step_reserve(ctx, cb.reply_reserve(ctx), cb.TOOL_RESULT_MAX_BYTES)
        budget, _ = cb.budget(ctx, reserve, [], pp)
    turns = 1 if shape == "agent" else max(1, steps // 6)
    sim = Sim(ctx, budget, steps if shape == "agent" else 6)
    root = Path(tempfile.mkdtemp(prefix="lcsim-")).resolve()
    home, ws, tmp = root / "home", root / "ws", root / "tmp"
    for d in (home, ws, tmp):
        d.mkdir()
    sim.ws = ws
    sizes = [60, 120, 180, 400, 90]
    _write_workspace(ws, {"README.md": "# billing\n", **{f"pkg/module_{i:03d}.py": module(i, sizes[i % 5]) for i in range(1, steps + 2)}})
    port = _free_port(); alias = "canned-model"
    server = LoopbackHTTPServer(("127.0.0.1", port), handler(sim, alias, port)); server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {**os.environ, "HOME": str(home), "TMPDIR": str(tmp) + "/", "SHELL": "/bin/zsh", "PYTHONPATH": str(REPO / "src")}
    for k in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME"):
        env.pop(k, None)
    try:
        _wait(f"http://127.0.0.1:{port}/health", root / "none")
        cfg = home / "session.json"
        code = ("import json\nfrom pathlib import Path\nfrom localcode.ui.launch import write_config, runtime_env\n"
                f"write_config(Path({str(cfg)!r}), port={port}, ctx={ctx}, alias={alias!r})\nprint(json.dumps(runtime_env(Path({str(cfg)!r}), {port})))\n")
        e = json.loads(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)
        e.update({"PWD": str(ws), "LOCALCODE_TEST_HOME": str(home), "LOCALCODE_AGENT_RUN_DIR": str(home / "run")})
        t0, err = time.time(), ""
        for t in range(turns):
            args = [str(ui), "run", "--format", "json", "-m", f"localcode/{alias}", *(["--continue"] if t else []),
                    "Port every module in pkg to out, one at a time, until all are done." if turns == 1 else f"Port batch {t + 1} of the modules in pkg to out."]
            p = subprocess.run(args, cwd=ws, env=e, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=900)
            err += p.stderr[-400:] if p.returncode else ""
        rows = sim.rows
        steps_ = [r for r in rows if r["kind"] == "step"]
        return {"ctx": ctx, "budget": budget, "shape": shape, "calls": sim.calls, "requests": len(rows),
                "compactions": sum(r["kind"] == "summary" for r in rows),
                "read": sum(r["read"] for r in rows), "read_summaries": sum(r["read"] for r in rows if r["kind"] == "summary"),
                "rewrites": sum(r["read"] > 0.5 * r["prompt"] for r in rows[1:]), "peak": max(r["prompt"] for r in rows),
                "mean_prompt": sum(r["prompt"] for r in steps_) // max(1, len(steps_)), "minutes_reading": round(sum(r["read"] for r in rows) / pp / 60, 1),
                "seconds": round(time.time() - t0), "err": err, "rows": rows}
    finally:
        server.shutdown(); shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=65536); ap.add_argument("--pp", type=float, default=150.0)
    ap.add_argument("--shape", choices=("agent", "chat"), default="agent"); ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--budget", type=int); ap.add_argument("--rows", action="store_true")
    ap.add_argument("--ui", type=Path, default=REPO / "src/localcode/bin/localcode-ui")
    a = ap.parse_args()
    out = run(a.ctx, a.pp, a.shape, a.steps, a.ui.resolve(), a.budget)
    rows = out.pop("rows")
    if a.rows:
        for i, r in enumerate(rows): print(i, r)
    print(json.dumps(out))
