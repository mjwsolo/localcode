#!/usr/bin/env python3
"""Local shipping-server gate. No downloads, remote runner, or project writes.

Run from the candidate checkout: python scripts/verify_models.py --strict
Receipts stay local by default. --publish-status records the result on the exact
clean commit in GitHub; it never connects GitHub Actions to this Mac.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import secrets
import socket
import shutil
import subprocess
import sys
import tempfile
import time
import threading
import types
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

if not __debug__:
    raise RuntimeError("Model verification requires assertions; do not run with python -O")

ROOT = Path(__file__).resolve().parents[1]
# Default: the checkout. With --installed the interpreter's own installed
# package is gated instead (its Python modules and bundled binaries), which is
# what a release candidate pulled from PyPI is tested as.
INSTALLED = "--installed" in sys.argv
if not INSTALLED:
    sys.path.insert(0, str(ROOT / "src"))
from localcode import models_catalog as catalog
from localcode.ui import auth
from localcode.ui.server_cmd import server_command
import localcode as _package

BIN = Path(_package.__file__).resolve().parent / "bin"
if INSTALLED:
    assert ROOT not in BIN.parents, "--installed needs a package installed outside the checkout (run with the venv's python)"
else:
    assert BIN == (ROOT / "src/localcode/bin").resolve(), "the checkout's package was not the one imported"

REQUIRED_KEYS = {"gemma-12b", "qwen", "qwen38", "diffusiongemma", "north-mini-code", "muse-glimmer", "kolibri", "openjev", "flint", "flint-1.1", "inkling-2-mini", "qwen4", "sabi-noema"}
# Models too large to share the Mac with anything else (DeepSeek V4 Flash needs about
# 97 GB of a 128 GB Mac). The release gate leaves them out, so it can run while the
# owner's localcode has a model loaded; check them on their own on an idle Mac:
#   python scripts/verify_models.py --models deepseek-v4-flash
SEPARATE_KEYS = {"deepseek-v4-flash"}
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Get weather in a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _hash_stream(f)


def _hash_stream(f) -> str:
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def environment(values):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def fresh_home(models_dir: Path):
    """Run with a temporary HOME, XDG dirs and LOCALCODE state.

    A release gate must not read the developer's configuration, UI preferences
    or sessions. The downloaded models are found through an explicit absolute
    models directory, so nothing else from the real home is visible. Every
    LOCALCODE_* and OPENCODE_* variable of the caller is dropped too: they are
    settings in another form.
    """
    models_dir = Path(models_dir).resolve()
    with tempfile.TemporaryDirectory(prefix="localcode-gate-home-") as tmp:
        home = Path(tmp).resolve()
        for sub in (".config", ".local/share", ".cache", ".local/state", "state"):
            (home / sub).mkdir(parents=True, exist_ok=True)
        saved = dict(os.environ)
        try:
            for k in list(os.environ):
                if k.startswith(("LOCALCODE_", "OPENCODE_")):
                    del os.environ[k]
            os.environ.update(HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"), XDG_DATA_HOME=str(home / ".local/share"),
                              XDG_CACHE_HOME=str(home / ".cache"), XDG_STATE_HOME=str(home / ".local/state"),
                              LOCALCODE_HOME=str(home / "state"), LOCALCODE_MODEL_DIR=str(models_dir))
            yield home
        finally:
            os.environ.clear()
            os.environ.update(saved)


class Server:
    def __init__(self, choice, work: Path, *, turbo=False, cache_v=None, legacy_metal=False):
        self.choice, self.work, self.turbo = choice, work, turbo
        self.cache_v = cache_v or ("turbo4" if turbo else None)
        self.legacy_metal = legacy_metal
        self.key = secrets.token_urlsafe(32)
        self.proc = None
        self.log = None

    def __enter__(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.base = f"http://127.0.0.1:{self.port}"
        env = {auth.KEY_ENV: self.key, "LOCALCODE_AGENT_RUN_DIR": str(self.work / "run"), "LOCALCODE_INTERNAL_THINKING_MODE": "off"}
        if self.cache_v:
            env.update(LOCALCODE_KV_CACHE_TYPE_K="q8_0", LOCALCODE_KV_CACHE_TYPE_V=self.cache_v)
        if self.legacy_metal:
            env["GGML_METAL_TENSOR_DISABLE"] = "1"
        with environment(env):
            self.command = server_command(str(self.choice.local_path), self.port, self.choice.key)
        # A user's custom binary must not redirect a test of the shipped binary.
        self.command[0] = str(BIN / "llama-server")
        self.log = (self.work / "server.log").open("wb")
        try:
            child_env = {k: v for k, v in {**os.environ, **env}.items() if k not in {"GH_TOKEN", "GITHUB_TOKEN"}}
            if not self.legacy_metal:
                child_env.pop("GGML_METAL_TENSOR_DISABLE", None)
            self.proc = subprocess.Popen(self.command, stdout=self.log, stderr=subprocess.STDOUT, env=child_env)
            deadline = time.monotonic() + 420
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError("shipping server exited during model load")
                try:
                    self.request("/health", timeout=2)
                    return self
                except (OSError, ValueError):
                    time.sleep(1)
            raise TimeoutError("model load exceeded 420 seconds")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def request(self, endpoint, body=None, *, authenticated=True, timeout=240):
        headers = {"Content-Type": "application/json"}
        if authenticated:
            headers.update(auth.server_headers(self.key))
        req = urllib.request.Request(self.base + endpoint, data=None if body is None else json.dumps(body).encode(), headers=headers)
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as res:
            return json.load(res)

    def __exit__(self, *exc):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=15)
        if self.log is not None:
            self.log.close()


def validate_tool(message):
    calls = message.get("tool_calls") or []
    assert calls, "tool request returned no tool call"
    call = calls[0]
    assert call["function"]["name"] == "get_weather", "wrong tool selected"
    args = json.loads(call["function"]["arguments"])
    assert isinstance(args.get("city"), str) and "paris" in args["city"].lower(), "wrong tool arguments"
    assert call.get("id"), "tool call has no correlation ID"
    return call


def validate_decisions(data):
    answers = data["answers"]
    probs = answers["route"]["probabilities"]
    assert set(probs) == {"billing", "shipping", "technical"}
    assert all(isinstance(p, (float, int)) and math.isfinite(p) and 0 <= p <= 1 for p in probs.values())
    assert abs(sum(probs.values()) - 1) < 0.01
    assert answers["route"]["choice"] in probs
    assert 0 <= answers["angry"]["noul"] <= 1
    assert 0 <= answers["urgency"]["score"] <= 2


def runtime_turn(server, prompt="Reply with exactly OK."):
    """Drive the actual bundled OpenCode client and plugin in a disposable project."""
    from localcode.ui.launch import write_config, runtime_env
    config = server.work / "runtime.json"
    with environment({auth.KEY_ENV: server.key}):
        ctx = int(server.command[server.command.index("--ctx-size") + 1])
        write_config(config, port=server.port, ctx=ctx, alias=server.choice.key)
    env = {**{k: v for k, v in runtime_env(config, 1).items() if k not in {"GH_TOKEN", "GITHUB_TOKEN"}}, "OPENCODE_CONFIG": str(config), "XDG_DATA_HOME": str(server.work / "data"), "XDG_CONFIG_HOME": str(server.work / "config"), "XDG_CACHE_HOME": str(server.work / "cache"), "LOCALCODE_CONTROL_PORT": "1", "LOCALCODE_AUTO_CHECK": "0"}
    result = subprocess.run([str(BIN / "localcode-ui"), "run", "--format", "json", prompt], cwd=server.work, env=env, capture_output=True, text=True, timeout=240)
    events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert result.returncode == 0, "bundled runtime failed"
    assert not any(e.get("type") == "error" for e in events), "bundled runtime returned an error"
    assert any(e.get("type") == "text" and e.get("part", {}).get("text", "").strip() for e in events), "bundled runtime returned no text"


# Real agent work through the shipped client, for every coding model: the model has to decide on its own to use a
# tool (nothing in the prompt names one), with LocalCode's full system prompt and tool list. A single forced
# "use get_weather" call passed for North-Mini-Code while, in real use, its thinking-off reasoning swallowed the call
# and no tool ever ran. Each task's answer can only be right if a tool actually ran.
AGENT_FILES = {
    "README.md": "# inventory\nA small inventory service.\n",
    "src/inventory/pricing.py": "def apply_discount(price, rate):\n    return round(price * (1 - rate), 2)\n",
    "src/inventory/ports.py": "def resolve_listen_port(env):\n    return int(env.get('INVENTORY_PORT', 8417))\n",
    "config/limits.toml": "[limits]\nmax_open_orders = 7391\n",
}
AGENT_TASKS = [
    ("locate", "Which file defines the function that decides which port the service listens on? Reply with the path.",
     lambda text, work: "src/inventory/ports.py" in text),
    ("read", "What is max_open_orders set to in this project? Reply with the number only.",
     lambda text, work: "7391" in text),
    ("edit", "Create a file named STATUS.txt in the project root containing exactly the word ready.",
     lambda text, work: (work / "STATUS.txt").is_file() and (work / "STATUS.txt").read_text().strip().lower() == "ready"),
]


def agent_turns(server):
    """Three small real tasks through the bundled client; each must call a tool and get the result right."""
    from localcode.ui.launch import write_config, runtime_env
    config = server.work / "agent-runtime.json"
    with environment({auth.KEY_ENV: server.key}):
        ctx = int(server.command[server.command.index("--ctx-size") + 1])
        write_config(config, port=server.port, ctx=ctx, alias=server.choice.key)
    failures = []
    for name, prompt, check in AGENT_TASKS:
        work = server.work / f"agent-{name}"
        shutil.rmtree(work, ignore_errors=True)
        for rel, content in AGENT_FILES.items():
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            (work / rel).write_text(content)
        subprocess.run(["git", "init", "-q"], cwd=work, check=True)
        env = {**{k: v for k, v in runtime_env(config, 1).items() if k not in {"GH_TOKEN", "GITHUB_TOKEN"}},
               "OPENCODE_CONFIG": str(config), "XDG_DATA_HOME": str(server.work / "data"),
               "XDG_CONFIG_HOME": str(server.work / "config"), "XDG_CACHE_HOME": str(server.work / "cache"),
               "LOCALCODE_CONTROL_PORT": "1", "LOCALCODE_AUTO_CHECK": "0",
               # The client takes the project folder from PWD, not the process's working directory.
               "PWD": str(work)}
        result = subprocess.run([str(BIN / "localcode-ui"), "run", "--format", "json", "-m", f"localcode/{server.choice.key}", prompt],
                                cwd=work, env=env, capture_output=True, text=True, timeout=600)
        events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        tools = [e for e in events if e.get("type") == "tool_use" and ((e.get("part") or {}).get("state") or {}).get("status") == "completed"]
        text = "\n".join(str((e.get("part") or {}).get("text") or "") for e in events if e.get("type") == "text")
        if result.returncode != 0:
            failures.append(f"{name}: client exited {result.returncode}")
        elif not tools:
            # A call that ran and failed (a refused permission, a bad path) is not the same as no call.
            failed = [((e.get("part") or {}).get("tool"), str(((e.get("part") or {}).get("state") or {}).get("error") or "")[:120])
                      for e in events if e.get("type") == "tool_use"]
            failures.append(f"{name}: " + (f"tool call failed: {failed[0][0]}: {failed[0][1]}" if failed else "no tool ran"))
        elif not check(text, work):
            failures.append(f"{name}: wrong result after {len(tools)} tool call(s): {text.strip()[:120]!r}")
        if failures and failures[-1].startswith(name):
            # Keep the turn for diagnosis next to the gate's other logs (no model output leaves the Mac).
            keep = ROOT / ".localcode-gate" / f"agent-{server.choice.key}-{name}.jsonl"
            keep.parent.mkdir(parents=True, exist_ok=True)
            keep.write_text(result.stdout + "\n--- stderr ---\n" + result.stderr[-4000:])
    assert not failures, "agent: " + "; ".join(failures)


def decision_control(server, body):
    """Verify the shipped authenticated bridge, not only the model endpoint."""
    from localcode.decision import post, validate_response
    from localcode.ui.supervisor import Supervisor, make_handler
    token = secrets.token_urlsafe(32)
    sup = types.SimpleNamespace(control_token=token, control_port=0,
                                current=server.choice.filename.removesuffix(".gguf"),
                                proc=server.proc, port=server.port, state={"state": "ready"})
    sup.decision = lambda request: Supervisor.decision(sup, request)
    with environment({auth.KEY_ENV: server.key}):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(sup))
        sup.control_port = httpd.server_address[1]
        worker = threading.Thread(target=httpd.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{sup.control_port}/decision"
            result = post(url, body, auth.control_headers(token))
            validate_response(result, body)
            assert result["model"] == sup.current
        finally:
            httpd.shutdown()
            httpd.server_close()
            worker.join(timeout=5)


VISION_KEYS = {c.key for c in catalog.CHOICES if getattr(c, "mmproj_filename", None)}


def _red_png_data_uri():
    """A 64x64 solid red PNG, built here so the gate needs no fixture file."""
    import base64, struct, zlib
    w = h = 64
    raw = b"".join(b"\x00" + bytes((220, 30, 30)) * w for _ in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def verify(server, *, runtime=False):
    messages = [{"role": "system", "content": "You are a helpful assistant.\n\nAnswer briefly."}, {"role": "user", "content": "Reply with exactly OK."}]
    body = {"model": server.choice.key, "messages": messages, "temperature": 0, "max_tokens": 8192, "cache_prompt": True}
    # Authentication is checked on inference, not the intentionally public health endpoint.
    try:
        server.request("/v1/chat/completions", body, authenticated=False)
    except urllib.error.HTTPError as exc:
        assert exc.code == 401, f"unauthenticated request returned {exc.code}"
    else:
        raise AssertionError("unauthenticated inference was accepted")
    assert server.request("/apply-template", {"messages": messages})["prompt"]
    message = server.request("/v1/chat/completions", body)["choices"][0]["message"]
    assert (message.get("content") or "").strip(), "empty chat response"
    checks = ["auth", "template", "chat"]
    if server.choice.key.startswith("sabi-noema"):
        # Sabi-Noema runs its middle layers twice (patch 0040). An unpatched server refuses the file's
        # router tensors at load; this names the cause. The model info log line is below the shipped verbosity.
        assert b".loopres.num_loops" in Path(server.command[0]).read_bytes(), "the shipped server lacks the LoopRes patch (0040)"
        checks.append("loopres")
    if "--mmproj" in server.command:
        # The shipping launch includes the vision projector: an image request
        # must be answered from the image, not refused or ignored.
        vision_body = {**body, "max_tokens": 64, "messages": [body["messages"][0], {"role": "user", "content": [
            {"type": "text", "text": "What colour is this image? Answer with one word."},
            {"type": "image_url", "image_url": {"url": _red_png_data_uri()}}]}]}
        answer = (server.request("/v1/chat/completions", vision_body)["choices"][0]["message"].get("content") or "").lower()
        assert "red" in answer, f"vision answer did not name the colour: {answer[:80]!r}"
        checks.append("vision")
    if server.choice.key == "openjev":
        decision_body = {"state": "The customer was charged twice.", "questions": {"route": {"type": "choice", "instructions": "Which team should handle this?", "criteria": {"billing": None, "shipping": None, "technical": None}}, "angry": {"type": "noul", "instructions": "Is the customer angry?"}, "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["low", "medium", "high"]}}}
        data = server.request("/v1/systemone", decision_body)
        validate_decisions(data)
        checks.append("systemone")
        decision_control(server, decision_body)
        checks.append("decision-control")
    else:
        body["messages"][-1]["content"] = "What is the weather in Paris? Use get_weather."
        body["tools"] = [TOOL]
        tool_message = server.request("/v1/chat/completions", body)["choices"][0]["message"]
        call = validate_tool(tool_message)
        body["messages"] += [tool_message, {"role": "tool", "tool_call_id": call["id"], "content": "Paris weather: sunny, 20 Celsius."}]
        final = server.request("/v1/chat/completions", body)["choices"][0]["message"]
        assert (final.get("content") or "").strip(), "empty response after tool result"
        checks.append("tool-loop")
        # Real agent work on what users run: every model's shipped KV cache (q8_0). The turbo KV builds are opt-in
        # through a config setting and keep their load, tool-loop and long-context checks; turbo4 measurably flips
        # tokens on code, which is why it is not a default.
        if server.cache_v in (None, "q8_0"):
            agent_turns(server)
            checks.append("agent")
    drafter = getattr(server.choice, "drafter", None)
    if drafter is not None:
        # The shipping configuration includes the vendor drafter: it must be on
        # disk (exact size) and the launcher must have loaded it.
        assert drafter.local_path.is_file() and drafter.local_path.stat().st_size == drafter.size_bytes, "drafter missing or incomplete"
        spec = server.command[server.command.index("--spec-type") + 1].split(",") if "--spec-type" in server.command else []
        assert "--model-draft" in server.command and drafter.spec_type in spec, "drafter not launched"
        timings = server.request("/v1/chat/completions", {**body, "messages": [body["messages"][0], {"role": "user", "content": "Write a Python function that reverses a string. No explanation."}], "max_tokens": 120}).get("timings", {})
        assert timings.get("draft_n", 0) > 0 and timings.get("draft_n_accepted", 0) > 0, "drafter produced no accepted drafts"
        checks.append("drafter")
    if runtime:
        runtime_turn(server)
        checks.append("runtime")
    return checks


def verify_long_context(server):
    """Cross vector-tuning buckets, then decode after a long prefill."""
    for repeats in (160, 520, 1000):
        body = {"model": server.choice.key, "messages": [{"role": "user", "content":
                "Synthetic context for a local inference test. " * repeats + "\nReply with just OK."}],
                "temperature": 0, "max_tokens": 32, "cache_prompt": True}
        result = server.request("/v1/chat/completions", body)
        assert server.proc.poll() is None, "model server exited after long prefill/decode"
        message = result["choices"][0]["message"]
        assert (message.get("content") or "").strip().upper().rstrip(".!") == "OK", "incorrect long-context response"
        assert result.get("usage", {}).get("prompt_tokens", 0) >= repeats * 4, "long-context test did not process enough tokens"


def status(commit, state, description):
    # gh uses local credentials; GitHub tokens are not passed to inference subprocesses.
    subprocess.run(["gh", "api", "repos/mjwsolo/localcode/statuses/" + commit, "-f", "state=" + state, "-f", "context=local model gate", "-f", "description=" + description], check=True, stdout=subprocess.DEVNULL)
    if state != "pending":
        rerun_promotion(commit)


def rerun_promotion(commit):
    """The CI promotion check waits for this status, but if it already gave up (it ran
    before the gate started, or timed out), rerun it now that the result is posted."""
    try:
        runs = json.loads(subprocess.run(
            ["gh", "run", "list", "-R", "mjwsolo/localcode", "--workflow", "model-gate.yml", "--commit", commit,
             "--json", "databaseId,status,conclusion", "-L", "20"],
            check=True, capture_output=True, text=True).stdout)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return
    for run in runs:
        if run.get("status") == "completed" and run.get("conclusion") in ("failure", "timed_out", "cancelled"):
            subprocess.run(["gh", "run", "rerun", str(run["databaseId"]), "-R", "mjwsolo/localcode", "--failed"],
                           check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def validate_receipt(receipt, commit, hashes, keys):
    assert receipt.get("success") is True and receipt.get("strict") is True
    assert receipt.get("dirty") is False and receipt.get("commit") == commit
    assert receipt.get("binaries") == hashes, "candidate binaries changed since verification"
    normal = {r["key"]: set(r["checks"]) for r in receipt["models"] if not r.get("matrix", False) and not r["turbo4"]}
    assert set(normal) == keys and REQUIRED_KEYS <= keys, "model coverage changed"
    for key, checks in normal.items():
        expected = {"auth", "template", "chat", *({"systemone"} if key == "openjev" else {"tool-loop", "agent"})}
        if key in {"qwen38", "openjev", "diffusiongemma"}:
            expected.add("runtime")
        if key == "openjev":
            expected.add("decision-control")
        if key in VISION_KEYS:
            expected.add("vision")
        if key.startswith("sabi-noema"):
            expected.add("loopres")
        assert expected <= checks, "missing checks for " + key
    expected_matrix = {(cache, legacy) for cache in ("q8_0", "turbo2", "turbo3", "turbo4") for legacy in (False, True)}
    actual_matrix = {(r.get("cache_v"), r.get("legacy_metal")) for r in receipt["models"]
                     if r["key"] == "qwen" and r.get("matrix") and {"tool-loop", "long-context", "runtime-greeting"} <= set(r["checks"])}
    assert expected_matrix <= actual_matrix, "mixed-KV/legacy Metal long-context coverage missing"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", help="catalog keys (default: every downloaded catalog model)")
    p.add_argument("--installed", action="store_true", help="gate the package installed in this interpreter's environment, not the checkout")
    p.add_argument("--strict", action="store_true", help="fail when required shipping configurations are absent")
    p.add_argument("--receipt", type=Path, default=ROOT / ".localcode-gate/receipt.json")
    p.add_argument("--publish-status", action="store_true", help="record strict gate status for the exact clean commit")
    p.add_argument("--publish-receipt", action="store_true", help="publish a successful strict receipt after pushing its exact commit")
    args = p.parse_args(argv)
    choices = [c for c in catalog.CHOICES if c.local_path.is_file()
               and (c.key in args.models if args.models else c.key not in SEPARATE_KEYS)]
    expected = set(args.models or []) | (REQUIRED_KEYS if args.strict else set())
    missing = expected - {c.key for c in choices}
    if missing or not choices:
        p.error("required models missing: " + ", ".join(sorted(missing or {"any downloaded model"})))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
    if args.publish_receipt and (dirty or args.models or args.publish_status):
        p.error("receipt publication requires a clean full checkout, without --models or --publish-status")
    if args.publish_receipt:
        hashes = {name: sha256(BIN / name) for name in ["llama-server", "localcode-ui"]}
        validate_receipt(json.loads(args.receipt.read_text()), commit, hashes, {c.key for c in choices})
        status(commit, "success", "Strict local shipping launcher and runtime gate passed")
        return 0
    if args.publish_status and (not args.strict or args.models or dirty):
        p.error("publishing requires --strict, the full model set, and a clean tracked checkout")
    if args.publish_status:
        status(commit, "pending", "Local shipping launcher, inference and runtime verification running")
    receipt = {"commit": commit, "dirty": dirty, "strict": args.strict, "binaries": {name: sha256(BIN / name) for name in ["llama-server", "localcode-ui"]}, "models": [], "success": False}
    # Models were located with the real configuration above; the run itself sees none of it.
    isolation = contextlib.ExitStack()
    isolation.enter_context(fresh_home(catalog.model_dir()))
    try:
        runs = [(c, None, False) for c in choices]
        qwen_choice = next((c for c in choices if c.key == "qwen"), None)
        if qwen_choice:
            runs.extend((qwen_choice, cache, legacy) for cache in ("q8_0", "turbo2", "turbo3", "turbo4") for legacy in (False, True))
        for choice, cache, legacy in runs:
            label = choice.key + (f"/{cache}/{'legacy-metal' if legacy else 'native-metal'}" if cache else "")
            print("VERIFY " + label, flush=True)
            with tempfile.TemporaryDirectory(prefix="localcode-gate-") as tmp:
                with Server(choice, Path(tmp), cache_v=cache, legacy_metal=legacy) as server:
                    if cache:
                        runtime_turn(server, "Hi")
                        assert server.proc.poll() is None, "model server exited on the first harness greeting"
                    checks = verify(server, runtime=choice.key in {"qwen38", "openjev", "diffusiongemma"} and cache is None)
                    if cache:
                        verify_long_context(server)
                        checks.extend(["runtime-greeting", "long-context"])
            receipt["models"].append({"key": choice.key, "turbo4": cache == "turbo4", "cache_v": cache,
                                      "legacy_metal": legacy, "matrix": cache is not None, "checks": checks})
            print("PASS " + label + " " + ", ".join(checks), flush=True)
        receipt["success"] = True
    except Exception as exc:
        print("FAIL " + type(exc).__name__ + ": " + str(exc), file=sys.stderr)
    finally:
        isolation.close()
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
        if args.publish_status:
            status(commit, "success" if receipt["success"] else "failure", "Local shipping launcher and runtime gate " + ("passed" if receipt["success"] else "failed"))
    return 0 if receipt["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
