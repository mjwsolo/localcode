"""A real LocalCode service for tests: the supervisor as its own process, with a small stand-in for
llama-server, in a throwaway home folder. Windows and other apps talk to it as they do on a user's Mac."""
from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# What it does is read from <model>.mode: ok, slow (it keeps loading until that changes), fail, and from
# <models>/answer while it runs: "hang" makes it accept requests and never answer.
FAKE = '''#!{python}
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
if "--port" not in args:
    sys.exit(0)
model = args[args.index("--model") + 1]
def mode():
    return open(model + ".mode").read().strip() if os.path.exists(model + ".mode") else "ok"
if mode() == "fail":
    print("llama_model_load: error loading model: unknown model architecture: 'nope'", flush=True); sys.exit(1)
answer = os.path.join(os.path.dirname(model), "answer")
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if mode() == "slow":
            return self.say({{"error": {{"message": "Loading model"}}}}, 503)
        how = open(answer).read().strip() if os.path.exists(answer) else ""
        if how == "hang" or (how == "slow-slots" and self.path == "/slots"):
            time.sleep(60)
        if self.path == "/slots":
            return self.say([{{"id": 0, "is_processing": how == "busy", "id_task": 1, "n_prompt_tokens": 100}}])
        if self.path == "/props":
            return self.say({{"default_generation_settings": {{"n_ctx": 16384}}, "total_slots": 1}})
        self.say({{"status": "ok"}})
    do_POST = do_GET
    def say(self, body, code=200):
        data = json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
ThreadingHTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), H).serve_forever()
'''


class Session:
    def __init__(self, home: Path) -> None:
        self.home, self.models, self.run = home, home / "models", home / "run"
        self.models.mkdir(parents=True)
        self.server = home / "llama-server"
        self.server.write_text(FAKE.format(python=sys.executable))
        self.server.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("LOCALCODE", "XDG"))}
        self.env.update(HOME=str(home), LOCALCODE_AGENT_RUN_DIR=str(self.run), LOCALCODE_MODEL_DIR=str(self.models),
                        LOCALCODE_LLAMA_SERVER=str(self.server), PYTHONPATH=str(ROOT / "src"))
        self.proc: subprocess.Popen | None = None
        self.port = 0

    def model(self, name: str, mode: str = "ok") -> str:
        (self.models / f"{name}.gguf").write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0) + bytes(64))
        (self.models / f"{name}.gguf.mode").write_text(mode)
        return name

    def answer(self, how: str) -> None:
        (self.models / "answer").write_text(how)

    def start(self, model: str = "", *, wait: str | None = "ready") -> None:
        # From the system, not "the first free one": two test runs on one Mac would both take that.
        with socket.create_server(("127.0.0.1", 0)) as a, socket.create_server(("127.0.0.1", 0)) as b:
            free = [a.getsockname()[1], b.getsockname()[1]]
        self.port = free[1]
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "localcode.ui.supervisor", "--model", model, "--port", str(free[0]), "--control-port", str(self.port),
             "--server", str(self.server), "--models-dir", str(self.models), "--parent-pid", str(os.getpid())], env=self.env)
        self.until(lambda: (self.run / "supervisor.json").exists() and self.status())
        if wait:
            self.until(lambda: self.status().get("state") == (wait if model else "idle"))

    def token(self) -> str:
        return json.loads((self.run / "auth.json").read_text())["control_token"]

    def call(self, path: str, body: dict | None = None, timeout: float = 30) -> dict:
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", None if body is None else json.dumps(body).encode(),
                                     {"X-Localcode-Token": self.token(), "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as error:
            return json.load(error)

    def status(self) -> dict:
        with contextlib.suppress(OSError, ValueError):
            return self.call("/status")
        return {}

    def model_pid(self) -> int:
        """The stand-in model itself, under the process guard (once the guard has started it)."""
        return self.until(lambda: int((subprocess.run(["pgrep", "-P", str(self.status().get("process_id"))], capture_output=True,
                                                      text=True, check=False).stdout.split() or ["0"])[0]))

    @staticmethod
    def until(ready, seconds: float = 40):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            got = ready()
            if got:
                return got
            time.sleep(0.1)
        raise AssertionError("it did not get there in time")

    def python(self, code: str, **options) -> subprocess.Popen:
        """Another program on this Mac that uses LocalCode."""
        code = (f"import localcode.ui.ports as p; f = p.find_running.__defaults__; p.find_running.__defaults__ = (range({self.port}, {self.port + 1}),)\n"
                + code)
        return subprocess.Popen([sys.executable, "-c", code], env=self.env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
