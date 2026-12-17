#!/usr/bin/env python3
"""A fake OpenAI-compatible endpoint for trying the inference bench with no model.

    python -m localcode_bench.inference.fake_server <port> <generated task dir> [--answers oracle|wrong|empty]

Streams llama-server-style chunks with a `timings` object (fixed, made-up speeds) and, for a fresh-code request,
answers with the task's own oracle file (or its first wrong implementation, or nothing). Used by the tests to drive
the real Inspect tasks end to end on loopback. The numbers it reports are not measurements of anything.
"""
from __future__ import annotations

import argparse
import http.server
import json
import re
import socketserver
import time
from pathlib import Path


def answers(root: Path, mode: str) -> dict[str, str]:
    """{file name: file body} from each task's oracle (or first mutant) heredoc."""
    out = {}
    for d in sorted(p for p in root.iterdir() if (p / "tests" / "spec.json").is_file()):
        spec = json.loads((d / "tests" / "spec.json").read_text())
        if "file" not in spec:
            continue
        src = d / "solution" / "solve.sh"
        if mode == "wrong":
            src = next(p for p in sorted((d / "solution" / "mutants").glob("*.sh")) if "wrong-" in p.name)
        m = re.search(r"<<'LOCALCODE_BENCH_EOF'\n(.*?)\nLOCALCODE_BENCH_EOF", src.read_text(), flags=re.S)
        out[spec["file"]] = m.group(1) if m else ""
    return out


def make_handler(table: dict[str, str], mode: str):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/props"):
                return self._json({"default_generation_settings": {"n_ctx": 32768}, "total_slots": 1})
            if self.path.startswith("/health"):
                return self._json({"status": "ok"})
            return self._json({"data": [{"id": "fake"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            prompt = json.dumps(body.get("messages") or [])
            m = re.search(r"complete contents of ([\w.]+)", prompt)
            if m and mode != "empty":
                lang = "python" if m.group(1).endswith(".py") else "javascript"
                text = f"```{lang}\n{table.get(m.group(1), '')}\n```"
            elif m:
                text = ""
            else:
                text = "word " * min(int(body.get("max_tokens") or 16), 64)
            n_prompt = max(1, len(prompt) // 4)
            n_out = int(body.get("max_tokens") or 16) if body.get("ignore_eos") else max(1, len(text) // 4)
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            base = {"id": "fake", "object": "chat.completion.chunk", "created": int(time.time()), "model": body.get("model")}
            for i in range(0, len(text), 40):
                self.wfile.write(f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': {'content': text[i:i + 40]}}]})}\n\n".encode())
            timings = {"prompt_n": n_prompt, "prompt_ms": n_prompt / 2.0, "prompt_per_second": 2000.0,
                       "predicted_n": n_out, "predicted_ms": n_out * 20.0, "predicted_per_second": 50.0,
                       "draft_n": n_out // 2, "draft_n_accepted": n_out // 4}
            final = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "timings": timings,
                     "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out}}
            self.wfile.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())
            self.wfile.flush()

    return Handler


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("tasks", type=Path)
    ap.add_argument("--answers", choices=("oracle", "wrong", "empty"), default="oracle")
    a = ap.parse_args()
    Server(("127.0.0.1", a.port), make_handler(answers(a.tasks, a.answers), a.answers)).serve_forever()


if __name__ == "__main__":
    main()
