#!/usr/bin/env python3
"""A scripted OpenAI-compatible model server for the snapshot scenarios.

No model. Every /v1/chat/completions body is written to <outdir>/req-NN.json and
answered from <script.json>, in order, the way Codex's tests mount scripted SSE
responses on a mock server:

  {"responses": [<response>, ...], "summary": "<text for compaction requests>" or <response>}

  <response> = {
    "text": "...",                         optional answer text
    "reasoning": "...",                    optional reasoning_content, streamed first
    "tool_calls": [{"name": "read", "args": {...}}],
    "prompt_tokens": 120,                  usage the server reports (drives compaction)
    "finish": "stop" | "tool_calls" | "length",   default from the content
    "error": 500,                          answer with this HTTP status instead
    "stall": true                          stream the text, then hold the stream open
  }

A compaction request (its last message is the summarizer guidance) is answered with
"summary" and does not consume a response. When the script runs out, the reply is
"Unscripted reply." and the request is marked unscripted, so an extra request the UI
started sending shows up in the snapshot instead of hanging the run.

<outdir>/req-NN.meta.json records how each request was answered.
Usage: scenario_server.py <port> <outdir> <script.json>
"""
import http.server, json, os, sys, threading, time

from http_fixture import LoopbackHTTPServer

PORT = int(sys.argv[1]); OUT = sys.argv[2]; SCRIPT = json.load(open(sys.argv[3]))
os.makedirs(OUT, exist_ok=True)
CTX = int(os.environ.get("SCENARIO_CTX", "32768"))
LOCK = threading.Lock()
STATE = {"n": 0, "next": 0, "calls": 0}
COMPACTION_MARKERS = ("[Summary guidance from LocalCode", "summarize the conversation", "Summarize the conversation",
                      "Update the existing checkpoint", "did not fill in the required summary template")


def is_compaction(body):
    msgs = body.get("messages") or []
    last = msgs[-1] if msgs else {}
    return last.get("role") == "user" and any(m in json.dumps(last.get("content")) for m in COMPACTION_MARKERS)


def plan(body):
    """Pick the reply for this request; returns (number, kind, response)."""
    with LOCK:
        STATE["n"] += 1
        n = STATE["n"]
        if is_compaction(body):
            summary = SCRIPT.get("summary", "## Summary\n- (none)")
            return n, "compaction", {"prompt_tokens": 400, **(summary if isinstance(summary, dict) else {"text": summary})}
        responses = SCRIPT.get("responses", [])
        if STATE["next"] < len(responses):
            r = responses[STATE["next"]]; STATE["next"] += 1
            return n, f"scripted #{STATE['next']}", r
        return n, "unscripted", {"text": "Unscripted reply."}


def call_ids(response):
    with LOCK:
        ids = []
        for _ in response.get("tool_calls") or []:
            STATE["calls"] += 1; ids.append(f"call_{STATE['calls']:03d}")
        return ids


def chunks(n, model, r, ids):
    base = {"id": f"chatcmpl-{n:03d}", "object": "chat.completion.chunk", "created": 1700000000 + n, "model": model}
    def delta(d, finish=None, **extra):
        return {**base, "choices": [{"index": 0, "delta": d, "finish_reason": finish}], **extra}
    yield delta({"role": "assistant", "content": ""})
    if r.get("reasoning"):
        yield delta({"reasoning_content": r["reasoning"]})
    if r.get("text"):
        yield delta({"content": r["text"]})
    for i, (call, cid) in enumerate(zip(r.get("tool_calls") or [], ids)):
        yield delta({"tool_calls": [{"index": i, "id": cid, "type": "function", "function": {"name": call["name"], "arguments": ""}}]})
        yield delta({"tool_calls": [{"index": i, "function": {"arguments": json.dumps(call["args"])}}]})
    if r.get("stall"):
        yield "STALL"
        return
    finish = r.get("finish") or ("tool_calls" if r.get("tool_calls") else "stop")
    pt = int(r.get("prompt_tokens", 100)); ct = int(r.get("completion_tokens", 20))
    yield delta({}, finish, usage={"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                timings={"prompt_n": pt, "prompt_ms": 10.0, "predicted_n": ct, "predicted_ms": 10.0, "cache_n": 0})


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _json(self, obj, code=200):
        data = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/slots": return self._json([{"id": 0, "n_ctx": CTX, "is_processing": False}])
        if p == "/health": return self._json({"status": "ok"})
        if p == "/v1/models": return self._json({"object": "list", "data": [{"id": "canned-model", "object": "model"}]})
        if p == "/props": return self._json({"total_slots": 1, "default_generation_settings": {"n_ctx": CTX}})
        return self._json({"error": "not found"}, 404)
    def do_POST(self):
        ln = int(self.headers.get("Content-Length") or 0); raw = self.rfile.read(ln) if ln else b"{}"
        if not self.path.endswith("/chat/completions"):
            return self._json({"ok": True})
        body = json.loads(raw or b"{}")
        n, kind, r = plan(body)
        with open(os.path.join(OUT, f"req-{n:02d}.json"), "wb") as f: f.write(raw)
        with open(os.path.join(OUT, f"req-{n:02d}.meta.json"), "w") as f: json.dump({"kind": kind, "stall": bool(r.get("stall"))}, f)
        if r.get("error"):
            return self._json({"error": {"message": "the model failed", "code": r["error"]}}, r["error"])
        ids = call_ids(r); model = body.get("model", "canned-model")
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.end_headers()
        try:
            for c in chunks(n, model, r, ids):
                if c == "STALL":
                    open(os.path.join(OUT, f"stalled-{n:02d}"), "w").close()
                    # Hold the stream open until the client goes away (the driver interrupts it).
                    for _ in range(600):
                        time.sleep(0.1)
                        self.wfile.write(b": keep-alive\n\n"); self.wfile.flush()
                    return
                self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n"); self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


LoopbackHTTPServer(("127.0.0.1", PORT), H).serve_forever()
