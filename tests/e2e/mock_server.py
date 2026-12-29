#!/usr/bin/env python3
"""A deterministic mock for the e2e screenshot suite: one loopback port that is
both an OpenAI-compatible model server and the supervisor's control API.

No model, no llama-server. Replies are fixed so screenshots are stable:
  - requests without tools (title generation)   -> "E2E title"
  - a user message containing "run ls"          -> one scripted shell tool call
  - a user message containing "read outside"    -> a read of /tmp/lce-outside/notes.txt (asks permission)
  - a user message containing "make a plan"     -> three todowrite calls in one turn, each
                                                   marking the next step done (2 s apart)
  - a user message containing "e2e-steps: [...]" -> those tool calls in order, one per step (see script)
  - a tool result as the last message           -> "The command finished."
  - anything else                               -> a fixed two-line reply
Usage: mock_server.py <port> [--no-model]
"""
import http.server
import json
import os
import sys
import time
import uuid
from http.server import ThreadingHTTPServer
from socketserver import TCPServer
from urllib.parse import parse_qs, urlparse

PORT = int(sys.argv[1])
NO_MODEL = "--no-model" in sys.argv
# --vision=off-available: no projector loaded, one can be downloaded (0.9 GB)
# --vision=off-unavailable: no projector loaded and none exists for this model
# --vision=on: images are readable. Default is off-unavailable.
VISION = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--vision=")), "off-unavailable")
# --bench-history: /bench/history has saved runs. --import-hint: /status carries the one-time /import hint once.
BENCH_HISTORY = "--bench-history" in sys.argv
IMPORT_HINT = ["Found settings from Claude Code (and Codex). Bring over their MCP servers and skills with Import in /mcps or /skills."] if "--import-hint" in sys.argv else []
# A scripted slow benchmark: 4 steps, 2 s each. BENCH = {"t0": float, "cancelled": bool} while one exists.
BENCH = {}
# /server: the model server panel (state, address, measured speeds, start/stop, port).
SERVER = {"running": True, "port": 8123}


def server_info():
    running = SERVER["running"]
    return {"state": "ready" if running else "stopped", "server_ready": running, "server_running": running,
            "port": SERVER["port"], "preferred_port": None, "base_url": f"http://127.0.0.1:{SERVER['port']}/v1",
            "model": "localcode/" + ALIAS if running else None, "budget": 24000, "ctx": 32768, "warmup": "warm",
            "detail": "Serving " + ALIAS if running else "Stopped",
            "performance": {"decode_tps": 41.2, "prefill_tps": 812.0, "prompt_reuse_estimate_pct": 88},
            "machine": {"warnings": [], "swap_used_bytes": 0, "on_battery": False}}
BENCH_STEPS, BENCH_STEP_S = 4, 2.0
IMPORT_ITEMS = [
    {"id": "0", "kind": "mcp", "source": "claude", "label": "Claude Code", "name": "files", "status": "new", "final_name": "files",
     "warnings": [], "transport": "local", "command": "npx -y @example/files-server --root . --api-key ***", "env_names": ["API_TOKEN"]},
    {"id": "1", "kind": "skill", "source": "claude", "label": "Claude Code", "name": "tidy", "status": "new", "final_name": "tidy",
     "warnings": [], "description": "tidy things", "size_bytes": 2048, "size": "2 KB", "tokens": 12, "has_scripts": True},
    {"id": "2", "kind": "mcp", "source": "codex", "label": "Codex", "name": "docs", "status": "new", "final_name": "docs",
     "warnings": [], "transport": "remote", "url": "https://docs.example/mcp", "header_names": []},
]
# --import-many: thirty more skills, so the import list is longer than the screen.
if "--import-many" in sys.argv:
    IMPORT_ITEMS = IMPORT_ITEMS + [
        {"id": str(10 + i), "kind": "skill", "source": "claude", "label": "Claude Code", "name": f"skill-{i:02d}",
         "status": "new", "final_name": f"skill-{i:02d}", "warnings": [], "size": "4 KB", "tokens": 20, "has_scripts": False}
        for i in range(30)
    ]
HISTORY = [
    {"id": "bench-20260102-100000.json#0", "date": "2026-01-02T10:00:00", "version": "0.5.0", "model": "alpha-Q4_K_M", "display": "alpha",
     "quant": "Q4_K_M", "machine": "Apple M3, 32 GB", "ttft_s": 1.2, "prefill_1k": 480.0, "prefill_8k": 450.0, "gen_1k": 33.0,
     "gen_8k": 31.0, "peak_memory_mb": 9216.0, "warnings": [], "throttled": False, "on_battery": False},
    {"id": "bench-20260101-100000.json#0", "date": "2026-01-01T10:00:00", "version": "0.4.0", "model": "beta-Q8_0", "display": "beta",
     "quant": "Q8_0", "machine": "Apple M3, 32 GB", "ttft_s": 2.0, "prefill_1k": 300.0, "prefill_8k": 280.0, "gen_1k": 20.0,
     "gen_8k": 18.0, "peak_memory_mb": 16384.0, "warnings": ["on battery power"], "throttled": False, "on_battery": True},
]


def bench_status():
    if not BENCH:
        return {"state": "idle"}
    if BENCH.get("cancelled"):
        return {"state": "cancelled", "model": ALIAS}
    el = time.time() - BENCH["t0"]
    step = int(el // BENCH_STEP_S)
    if step >= BENCH_STEPS:
        row = dict(HISTORY[0], id="bench-new.json#0", model=ALIAS, gen_1k=36.3)
        cmp = [dict(HISTORY[0], relation="best run", delta={"gen_pct": 10, "prefill_pct": 4, "ttft_pct": -5}, mismatch=[]),
               dict(HISTORY[1], relation="best run", delta={"gen_pct": 82, "prefill_pct": 60, "ttft_pct": 40}, mismatch=["LocalCode 0.4.0", "on battery"])]
        rep = {"model": ALIAS, "status": "ok", "reason": "", "context": 32768, "skipped_sizes": [], "warnings": [], "peak_memory_mb": 9216.0,
               "sizes": {"1024": {"prompt_tokens": 1000, "ttft_s": 1.1, "prefill_tps": 500.0, "gen_tps": 36.3},
                         "8192": {"prompt_tokens": 8000, "ttft_s": 9.0, "prefill_tps": 450.0, "gen_tps": 34.0}}}
        return {"state": "done", "model": ALIAS, "report": rep, "power": None, "compare": cmp, "current": row}
    return {"state": "running", "model": ALIAS, "progress": f"  ~1K prompt, run {step + 1}/4", "step": step,
            "total": BENCH_STEPS, "started_at": BENCH["t0"], "elapsed_s": round(el, 1)}


# Every POST path and chat request the mock saw, for tests (GET /_log).
LOG = []
ALIAS = "e2e-model"

# A background download started from the picker: it runs for DOWNLOAD_SECONDS.
DOWNLOAD = {}
DOWNLOAD_SECONDS = 12


def download():
    if not DOWNLOAD:
        return None
    if DOWNLOAD["state"] == "downloading":
        done = (time.time() - DOWNLOAD["t0"]) / DOWNLOAD_SECONDS
        if done >= 1:
            DOWNLOAD.update(state="done", pct=None, eta_s=None, detail="downloaded")
        else:
            DOWNLOAD["pct"] = int(done * 100)
            DOWNLOAD["eta_s"] = 180  # fixed so screens stay stable
    return {k: v for k, v in DOWNLOAD.items() if k != "t0"}


REPLY = "Hello from the mock model.\nThis reply is fixed so screenshots stay stable."


def _group(key, name, maker, lic, repo, rec, installed, vision="none", vision_gb=0.0):
    return {"key": key, "display_name": name, "maker": maker, "license": lic, "hf_repo": repo,
            "recommended": rec, "current": False, "loaded": False, "installed_count": installed,
            "downloading": False, "pct": None, "vision": vision, "vision_size_gb": vision_gb}


GROUPS = [
    _group("alpha", "Alpha 4 12B", "Acme", "apache-2.0", "acme/alpha-gguf", True, 1, "ready", 0.9),
    _group("beta", "Beta 3 8B", "Thinking Machines", "mit", "globex/beta-gguf", False, 0, "download", 1.2),
    _group("gamma", "Gamma 2 30B", "Initech", "apache-2.0", "initech/gamma-gguf", False, 0),
]


if "--community-installed" in sys.argv:
    GROUPS.append({**_group("hf:someone/alpha", "Alpha Variant", "Someone", "mit", "someone/alpha", False, 1),
                   "community": True, "section": "community"})

if "--many-models" in sys.argv:
    GROUPS.extend(_group(f"extra{i}", f"Extra {i}", "Acme", "mit", f"acme/extra{i}", False, 0)
                  for i in range(4, 14))


def quants(key):
    g = next((g for g in GROUPS if g["key"] == key), GROUPS[0])
    rows = [
        ("Q3_K_M", 5.1, "fits", 41.0, False, False, True, 21.4),
        ("Q4_K_M", 6.9, "fits", 33.5, True, True, True, 19.6),
        ("Q6_K", 9.8, "fits", 24.0, False, False, True, 16.7),
        ("Q8_0", 12.7, "fits", 19.5, False, False, False, 6.8),
    ]
    return {"group": g["key"], "display_name": g["display_name"], "maker": g["maker"],
            "license": g["license"], "ram_gb": 32, "listing": False, "drafter_size_gb": 0.0,
            "vision_size_gb": 0.0, "largest_fit_idx": 3,
            "quants": [{"filename": f"{key}-{label}.gguf", "alias": f"{key}-{label}", "label": label,
                        "size_gb": size, "fit": fit, "tok_s": tok, "recommended": rec,
                        "comfortable": comfy, "free_gb": free,
                        "downloaded": dl or (DOWNLOAD.get("state") == "done" and DOWNLOAD.get("filename") == f"{key}-{label}.gguf"),
                        "current": False, "loaded": False,
                        "downloading": DOWNLOAD.get("state") == "downloading" and DOWNLOAD.get("filename") == f"{key}-{label}.gguf",
                        "pct": DOWNLOAD.get("pct")}
                       for label, size, fit, tok, rec, dl, comfy, free in rows]}


QUERY = ""


HANDOFF = "idle"


def status():
    if HANDOFF != "idle":
        # Deliberately put the UI's hint poll ahead of the provider catalog.
        ready = HANDOFF == "ready" or (HANDOFF == "ui" and "hint=1" in QUERY)
        return {"state": "ready" if ready else "loading", "current": ALIAS if ready else None,
                "model": ALIAS, "server_ready": ready, "port": PORT, "ctx": 32768}

    return {"computer_enabled": plugins()["plugins"][0]["enabled"], "state": "idle" if NO_MODEL else "ready", "model": None if NO_MODEL else ALIAS,
            "detail": "", "pct": None, "server_running": not NO_MODEL, "server_ready": not NO_MODEL,
            "version": "0.0.0", "process_id": 1, "warmup": "idle",
            "current": None if NO_MODEL else ALIAS, "port": PORT, "inference_port": PORT,
            "ctx": 32768, "group": None, "filename": None, "vision": VISION == "on",
            "vision_available": VISION == "off-available", "vision_size_gb": 0.9 if VISION == "off-available" else 0.0, "download": download(),
            "bench_running": bench_status()["state"] == "running", "import_hint": IMPORT_HINT.pop() if IMPORT_HINT and "hint=1" in QUERY else None}


PLAN_STEPS = ["Alpha step", "Beta step", "Gamma step"]


def plan(done):
    """Steps before `done` are completed, step `done` is in progress."""
    return [{"content": c, "status": "completed" if i < done else "in_progress" if i == done else "pending",
             "priority": "medium"} for i, c in enumerate(PLAN_STEPS)]


def script(body):
    msgs = body.get("messages", [])
    if "reviewer for the session's goal" in json.dumps(msgs[-1:]):
        first = "Continue working toward the active goal" not in json.dumps(msgs)
        if "goal fixture" in json.dumps(msgs):
            verdict = "continue" if first else "done"
            return {"text": json.dumps({"verdict": verdict, "reason": "fixture evidence", "next_step": "Check again"})}
        return {"text": json.dumps({"verdict": "blocked", "reason": "Need input"})}
    if "slow goal test" in json.dumps(msgs[-1:]) and body.get("tools"):
        return {"text": "Slow task finished", "delay": 4}
    if not body.get("tools"):
        return {"text": "E2E title"}
    last = msgs[-1] if msgs else {}
    users = [m for m in msgs if m.get("role") == "user"]
    if "recover project path fixture" in json.dumps(users):
        if last.get("role") != "tool":
            return {"tool": "shell", "args": {"command": "cd /tmp/lce-outside && cat notes.txt", "description": "Read notes"}}
        if "use relative paths" in json.dumps(last):
            return {"tool": "read", "args": {"path": "README.md"}}
        return {"text": "Finished."}
    if "numbered plan fixture" in json.dumps(users):
        project = "nested project"
        path = project + "/calc.py"
        tasks = ["Inspect the existing calculation", "Correct the addition operator", "Verify the arithmetic tests"]
        # Each update is the full list, as models send it to todowrite.
        def todos(done):
            return [{"content": task, "status": "completed" if i < done else "in_progress" if i == done else "pending"}
                    for i, task in enumerate(tasks)]
        steps = [
            [{"tool": "todowrite", "args": {"todos": todos(0)}},
             {"tool": "read", "args": {"path": path}}],
            [{"tool": "todowrite", "args": {"todos": todos(1)}},
             {"tool": "edit", "args": {"path": path, "oldString": "return a - b", "newString": "return a + b"}}],
            [{"tool": "todowrite", "args": {"todos": todos(2)}},
             {"tool": "shell", "args": {"command": "python3 -m unittest discover", "workdir": project, "description": "Check arithmetic"}}],
            [{"tool": "todowrite", "args": {"todos": todos(3)}}],
        ]
        index = sum(1 for m in msgs if m.get("tool_calls"))
        return {"calls": steps[index]} if index < len(steps) else {"text": "Calculation verified."}
    if users and "make a plan" in json.dumps(users[-1].get("content")).lower():
        start = max(i for i, m in enumerate(msgs) if m.get("role") == "user")
        done = sum(1 for m in msgs[start:] if m.get("role") == "tool")
        if done < len(PLAN_STEPS):
            if done:
                return {"tool": "todowrite", "args": {"todos": plan(done)}, "delay": 2}
            return {"tool": "todowrite", "args": {"todos": plan(0)}}
        if done == len(PLAN_STEPS):
            return {"tool": "todowrite", "args": {"todos": plan(len(PLAN_STEPS))}, "delay": 2}
        return {"text": "Plan finished.", "delay": 2}
    if "recover printed search" in json.dumps(users):
        if "printed a tool call" in json.dumps(last):
            return {"text": "Recovered with existing evidence."}
        if last.get("role") == "tool":
            return {"text": "<websearch>\n<parameter=query>UNSENT_FIXTURE</parameter>\n</function>\n</tool_call>"}
        return {"tool": "read", "args": {"path": os.path.join(os.environ["E2E_WS"], "README.md")}}
    # `e2e-steps: [{"tool": ..., "args": {...}, "delay": s}, ...]` scripts a whole turn: step k runs
    # after k tool results, counted from the last user message that carries the directive, so a
    # later message containing "e2e-steer" (typed mid-turn) or a "SYSTEM:" nudge continues the same
    # script. Then a fixed answer.
    directed = [i for i, m in enumerate(msgs) if m.get("role") == "user" and "e2e-steps:" in json.dumps(m.get("content"))]
    later = [json.dumps(m.get("content")) for m in msgs[directed[-1] + 1:] if m.get("role") == "user"] if directed else []
    if directed and all("e2e-steer" in t or "SYSTEM:" in t for t in later):
        m = msgs[directed[-1]]
        text = m.get("content") if isinstance(m.get("content"), str) else " ".join(
            p.get("text", "") for p in m.get("content") or [] if isinstance(p, dict))
        steps = json.loads(text.split("e2e-steps:", 1)[1].strip().splitlines()[0])
        done = sum(1 for m in msgs[directed[-1]:] if m.get("role") == "tool")
        if done < len(steps):
            return steps[done]
        return {"text": "Steps finished."}
    if last.get("role") == "tool":
        return {"text": "The command finished."}
    # `e2e-tool: {"tool": ..., "args": {...}}` makes the model call exactly that tool.
    # HOME in the arguments is replaced with the session's throwaway home.
    said = json.dumps(last.get("content"))
    if "read three independent fixtures" in said:
        return {"calls": [{"tool": "read", "args": {"path": os.path.join(os.environ["E2E_WS"], f"sample-{i}.txt")}}
                          for i in range(3)]}
    if "e2e-tool:" in said:
        text = last.get("content") if isinstance(last.get("content"), str) else " ".join(
            p.get("text", "") for p in last.get("content") or [] if isinstance(p, dict))
        spec = json.loads(text.split("e2e-tool:", 1)[1].strip())
        home = os.environ.get("E2E_HOME", "")
        spec["args"] = json.loads(json.dumps(spec["args"]).replace("HOME", home).replace("WS", os.environ.get("E2E_WS", "")))
        return spec
    if "read outside" in json.dumps(last.get("content")).lower():
        return {"tool": "read", "args": {"path": "/tmp/lce-outside/notes.txt"}}
    if "run ls" in json.dumps(last.get("content")).lower():
        return {"tool": "shell", "args": {"command": "ls", "description": "List files"}}
    return {"text": REPLY}


def chunks(rid, model, action):
    base = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model}
    usage = {"prompt_tokens": 100, "completion_tokens": 8, "total_tokens": 108}
    if "text" in action:
        yield {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": action["text"]}, "finish_reason": None}]}
        yield {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage}
        return
    for index, item in enumerate(action.get("calls", [action])):
        call = {"index": index, "id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                "function": {"name": item["tool"], "arguments": ""}}
        delta = {"tool_calls": [call]}
        if index == 0:
            delta["role"] = "assistant"
        yield {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        args = {"index": index, "function": {"arguments": json.dumps(item["args"])}}
        yield {**base, "choices": [{"index": 0, "delta": {"tool_calls": [args]}, "finish_reason": None}]}
    yield {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "usage": usage}


def _plugin_marker():
    return os.path.join(os.environ.get("E2E_HOME", "/nonexistent"), ".local/share/localcode/plugins/computer-use/installed.json")


def plugins():
    """/plugins as the supervisor reports it, from the test home's marker (permissions granted)."""
    try:
        with open(_plugin_marker()) as f:
            marker = json.load(f)
    except (OSError, ValueError):
        marker = None
    on = bool(marker) and marker.get("enabled") is True
    return {"plugins": [{"key": "computer-use", "name": "Computer use", "download_mb": 73,
                         "summary": "Experimental. Uses your Mac's apps, asking first.",
                         "installed": bool(marker), "enabled": on, "experimental": True, "version": "test", "ours": False,
                         "permissions": {"accessibility": True, "screen_recording": True} if on else None,
                         "detail": "Ready." if on else ("Off." if marker else "Runs only on this Mac. Sends nothing anywhere."),
                         "busy": False, "phase": "", "progress": "", "error": ""}]}


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        if p == "/health":
            return self._json({"status": "ok"})
        if p == "/v1/models":
            return self._json({"object": "list", "data": [{"id": ALIAS, "object": "model"}]})
        if p == "/props":
            return self._json({"total_slots": 1, "default_generation_settings": {"n_ctx": 32768}})
        if p == "/slots":
            return self._json([{"id": 0, "n_ctx": 32768, "is_processing": False}])
        if p == "/status":
            global QUERY
            QUERY = u.query
            return self._json(status())
        if p == "/plugins":
            return self._json(plugins())
        if p == "/catalog":
            return self._json({"ram_gb": 32, "current": None if NO_MODEL else ALIAS, "groups": GROUPS,
                               "models_dir": "~/models"})
        if p == "/hf/search":
            return self._json({"results": [{"repo": "ExampleAI/future-6gb", "key": "hf:ExampleAI/future-6gb",
                "display_name": "future-6gb", "downloads": 0, "params": "27B", "status": "community",
                "architecture": "qwen35"}]})
        if p == "/quants" and parse_qs(u.query).get("group") == ["hf:ExampleAI/future-6gb"]:
            return self._json({"quants": [{"filename": "future-6gb.gguf", "label": "TQ1_0", "alias": "future-6gb",
                "size_gb": 6.164, "unsupported": "Unsupported Hadamard mode (future)"}],
                "community": True})
        if p == "/quants":
            return self._json(quants(parse_qs(u.query).get("group", ["alpha"])[0]))
        if p == "/_log":
            return self._json(LOG)
        if p == "/voice/status":
            return self._json({"available": False})
        if p == "/bench":
            return self._json(bench_status())
        if p == "/bench/history":
            return self._json({"runs": HISTORY if BENCH_HISTORY else []})
        if p == "/import/detect":
            return self._json({"items": IMPORT_ITEMS, "notes": []})
        if p == "/progress":
            return self._json({"phase": "idle"})
        if p == "/models_dir":
            return self._json({"path": "~/models", "exists": True})
        if p == "/server":
            return self._json(server_info())
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        ln = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(ln) if ln else b"{}"
        LOG.append(self.path)
        if self.path in ("/_loading", "/_ui", "/_ready"):
            global HANDOFF
            HANDOFF = self.path[2:]
            return self._json({"ok": True})
        if os.environ.get("E2E_DUMP") and self.path.endswith("/chat/completions"):
            with open(os.environ["E2E_DUMP"], "ab") as f:   # the exact requests the UI sends, for size checks
                f.write(raw + b"\n")
        if self.path == "/plugins/enable":
            with open(_plugin_marker()) as f:
                marker = json.load(f)
            marker["enabled"] = json.loads(raw or b"{}").get("on") is True
            with open(_plugin_marker(), "w") as f:
                json.dump(marker, f)
            return self._json(plugins()["plugins"][0])
        if self.path == "/compaction":   # /compact off, auto, a size or status
            choice = json.loads(raw or b"{}").get("set")
            if choice == "5k":
                return self._json({"error": "5,000 tokens is too small."}, 400)
            return self._json({"compact": choice, "message": f"Mock: summaries set to {choice}."})
        if self.path == "/support/report":
            # A path that does not exist, so revealing it in Finder does nothing during tests.
            return self._json({"ok": True, "path": "/nonexistent/localcode-support-e2e.txt",
                               "display": "~/Desktop/localcode-support-e2e.txt", "text": "LocalCode support report\n"})
        if self.path == "/vision/install":
            global VISION
            VISION = "on"
            return self._json({"ok": True})
        if self.path == "/bench":
            if bench_status()["state"] == "running":
                return self._json({"error": "a benchmark is already running", "status": bench_status()}, 409)
            BENCH.clear()
            BENCH.update(t0=time.time(), cancelled=False)
            return self._json({"ok": True})
        if self.path == "/bench/cancel":
            if bench_status()["state"] != "running":
                return self._json({"error": "no benchmark is running"}, 409)
            BENCH["cancelled"] = True
            return self._json({"ok": True})
        if self.path == "/import/apply":
            ids = json.loads(raw or b"{}").get("items", [])
            picked = [i for i in IMPORT_ITEMS if i["id"] in ids]
            return self._json({"ok": True, "servers": [i["name"] for i in picked if i["kind"] == "mcp"],
                               "skills": [i["name"] for i in picked if i["kind"] == "skill"], "backup": None})
        if self.path in ("/server/start", "/server/stop"):
            SERVER["running"] = self.path.endswith("start")
            return self._json({"ok": True, "state": "ready" if SERVER["running"] else "stopped"})
        if self.path == "/server/port":
            SERVER["port"] = json.loads(raw or b"{}").get("port") or 8123
            return self._json({"ok": True, "base_url": f"http://127.0.0.1:{SERVER['port']}/v1"})
        if self.path == "/select":
            req = json.loads(raw or b"{}")
            name = req.get("filename", "")
            alias = name.removesuffix(".gguf")
            if name.endswith("Q4_K_M.gguf"):  # the downloaded quant
                return self._json({"ok": True, "model": alias, "state": "loading"})
            DOWNLOAD.clear()
            DOWNLOAD.update(group=req.get("group"), filename=name, model=alias, state="downloading", pct=0, detail="",
                            size_gb=5.1, eta_s=None, t0=time.time())
            return self._json({"ok": True, "model": alias, "state": "downloading", "background": True})
        if self.path == "/cancel" and DOWNLOAD.get("state") == "downloading":
            DOWNLOAD.update(state="cancelled", pct=None)
            return self._json({"ok": True})
        if not self.path.endswith("/chat/completions"):
            return self._json({"ok": True})
        body = json.loads(raw or b"{}")
        action = script(body)
        time.sleep(action.get("delay", 0))
        rid = "chatcmpl-" + uuid.uuid4().hex[:12]
        model = body.get("model", ALIAS)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for c in chunks(rid, model, action):
                self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        msg = {"role": "assistant", "content": action.get("text")}
        if "tool" in action or "calls" in action:
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                 "function": {"name": item["tool"], "arguments": json.dumps(item["args"])}}
                for item in action.get("calls", [action])]}
        self._json({"id": rid, "object": "chat.completion", "created": int(time.time()), "model": model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if "tool_calls" in msg else "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}})


class Loopback(ThreadingHTTPServer):
    def server_bind(self):
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


Loopback(("127.0.0.1", PORT), H).serve_forever()
