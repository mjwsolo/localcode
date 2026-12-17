"""Prompt warm-up: have the fixed prefix of the first request ready at model load.

The first message of a session pays for the whole system prompt + tool
schemas (5-7.5k tokens: ~3 s on an M5, 20-250 s on a 16 GB M4). Later turns
are free because llama-server keeps the longest common prefix per slot.

A fresh process has nothing cached. So, once per session, after the first
turn settles, the supervisor asks llama-server for a temporary token-only
slot capture. It cuts the ids before the first user message, removes the
capture and keeps only the reusable prefix (a few KB). On the next load of the
same model it either restores a saved state of exactly that prefix from disk
(one read, about a second) or, when there is none, replays the ids through
/completion with n_predict=1 and then saves that prefix-only state for the
next load.

The saved state carries the context checkpoints (the server appends them to
slot files), which hybrid and sliding-window models need to continue from
it. The state is bound to the exact launch command, server binary and model
file; anything else falls back to the replay.

Two sessions' captures are merged to their common prefix, so the stored
tokens converge on the part that never changes. Text that differs per
session (a date, a folder) inside the system prompt shortens that prefix;
when the common prefix is under half of the new capture the new one replaces
it.
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import struct
import time
import uuid
import threading
import urllib.request
from localcode.ui.http import local_urlopen
from pathlib import Path

from localcode.ui import fork_commit, run_dir

MIN_CAPTURE_TOKENS = 512     # below this it is the title request, not the agent prompt
MAX_TOKENS = 12288           # never replay more than this (bounds the launch-time prefill)
SETTLE_S = 3.0               # the slot must stay idle on the same task this long before we capture
CAPTURE_WINDOW_S = 20 * 60   # give up capturing if no turn happens within this


PREFIX_REVISION = "user-cut-v1"   # captures end before the first user message
MAX_STATE_FILES = 2              # saved prefix states kept on disk (the most recently used models)


def enabled() -> bool:
    # On in every context mode: a capture ends before the first user message
    # (user_start), so it holds the instructions and tool schemas only.
    # LOCALCODE_PROMPT_WARMUP=0 exists for the test suite's fixed launch commands.
    return os.environ.get("LOCALCODE_PROMPT_WARMUP", "1").strip().lower() not in {"0", "false", "no", "off"}


def slot_save_dir() -> Path:
    return run_dir() / "slots"


def warm_dir() -> Path:
    return run_dir() / "warm"


def _warm_file(alias: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in alias)
    return warm_dir() / f"{safe}.json"


# ---- pure helpers ----------------------------------------------------------

def parse_slot_tokens(path: Path) -> list[int]:
    """Read LCT1 token captures or legacy full slot saves.

    Layout: u32 magic, u32 version, u32 n, then n u32 entries, then the KV
    state. The entries are server_tokens::serialize's packed form
    (LLAMA_TOKEN_NULL marker, format version, u32 count, the ids, media
    keys) or, from older servers, the plain id list.
    """
    with path.open("rb") as f:
        magic, _version, n = struct.unpack("<III", f.read(12))
        if magic == 0x3154434C:  # LCT1
            if _version != 1 or n > 4 * 1024 * 1024 or path.stat().st_size != 12 + 4 * n:
                raise ValueError("invalid token capture")
            return list(struct.unpack(f"<{n}I", f.read(4 * n)))
        if magic != 0x67677371:  # 'ggsq'
            raise ValueError("not a llama slot save file")
        packed = list(struct.unpack(f"<{n}I", f.read(4 * n)))
    if packed and packed[0] == 0xFFFFFFFF:
        if len(packed) < 3:
            raise ValueError("truncated token header")
        count = packed[2]
        toks = packed[3:3 + count]
        if len(toks) != count:
            raise ValueError("truncated token list")
        return toks
    return packed


def common_prefix(a: list[int], b: list[int]) -> list[int]:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return a[:n]


def merge_tokens(old: list[int] | None, new: list[int]) -> list[int]:
    """Keep what two captures share; replace when they share too little."""
    new = new[:MAX_TOKENS]
    if not old:
        return new
    lcp = common_prefix(old, new)
    if len(lcp) >= MIN_CAPTURE_TOKENS and len(lcp) * 2 >= len(new):
        return lcp
    return new


class CaptureTracker:
    """Decides when the first turn has settled enough to capture the slot.

    Feed it /slots snapshots; it answers with the slot id to save once a slot
    has been idle on the same task, with a prompt of agent size, for
    SETTLE_S. Tasks seen before `baseline` (the warm-up replay itself) are
    ignored.
    """

    def __init__(self, baseline_task: int | None = None, settle_s: float = SETTLE_S) -> None:
        self.baseline_task = baseline_task
        self.settle_s = settle_s
        self._idle_since: float | None = None
        self._idle_task: int | None = None

    def observe(self, slots: list[dict], now: float) -> int | None:
        if any(s.get("is_processing") for s in slots):
            self._idle_since = None
            return None
        best = None
        for s in slots:
            try:
                n = int(s.get("n_prompt_tokens") or 0)
                task = int(s.get("id_task") if s.get("id_task") is not None else -1)
            except (TypeError, ValueError):
                continue
            if n < MIN_CAPTURE_TOKENS or task < 0:
                continue
            if self.baseline_task is not None and task <= self.baseline_task:
                continue
            if best is None or n > best[1]:
                best = (int(s.get("id", 0)), n, task)
        if best is None:
            self._idle_since = None
            return None
        if self._idle_task != best[2]:
            self._idle_task, self._idle_since = best[2], now
            return None
        if self._idle_since is not None and now - self._idle_since >= self.settle_s:
            return best[0]
        return None


# Saved token IDs are bound to the model file. UI updates do not change the
# tokenizer; llama-server recomputes the common prefix for each actual request.
# ---- store -------------------------------------------------------------------

def model_identity(path: Path) -> dict:
    """Invalidate token IDs when the model file changes, not when the UI changes."""
    st = path.stat()
    return {"path": str(path.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def load(alias: str, model_path: Path | None = None) -> list[int] | None:
    try:
        data = json.loads(_warm_file(alias).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("prefix_revision") != PREFIX_REVISION:
        # An older capture may run past the first user message: never keep it.
        forget(alias)
        return None
    if data.get("context") != os.environ.get("LOCALCODE_CONTEXT", "minimal"):
        return None
    if model_path is not None:
        try:
            identity = model_identity(model_path)
            if "model" in data:
                if data["model"] != identity:
                    return None
            # Legacy captures predate model fingerprints. Only reuse when the
            # named model has not been modified since the capture was written.
            elif not isinstance(data.get("saved"), (int, float)) or identity["mtime_ns"] > data["saved"] * 1e9:
                return None
        except OSError:
            return None
    elif data.get("fork") != fork_commit():
        return None
    toks = data.get("tokens")
    if not isinstance(toks, list) or not all(isinstance(t, int) for t in toks) or len(toks) < MIN_CAPTURE_TOKENS:
        return None
    return toks[:MAX_TOKENS]


def store(alias: str, tokens: list[int], model_path: Path | None = None) -> None:
    path = _warm_file(alias)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    data = {"fork": fork_commit(), "saved": time.time(), "tokens": tokens,
            "prefix_revision": PREFIX_REVISION, "context": os.environ.get("LOCALCODE_CONTEXT", "minimal")}
    if model_path is not None:
        data["model"] = model_identity(model_path)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def forget(alias: str) -> None:
    for path in (_warm_file(alias), *_state_files(alias)):
        try:
            path.unlink()
        except OSError:
            pass


# ---- saved prefix state (restored at load instead of replaying the tokens) ----

def _safe(alias: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in alias)


def state_name(alias: str) -> str:
    """Bare file name inside --slot-save-path (the server only accepts a plain name)."""
    return f"prefix-{_safe(alias)}.bin"


def _state_files(alias: str) -> tuple[Path, Path]:
    d = slot_save_dir()
    return d / state_name(alias), d / f"prefix-{_safe(alias)}.json"


def launch_signature(cmd: list[str]) -> str:
    """What a saved slot state depends on: the server binary, the model file and every launch flag
    except the per-launch port, host, key and alias and the prompt cache sizes (measured at each
    launch). A different context size, cache type, checkpoint count, projector or drafter makes a
    saved state unusable."""
    import hashlib
    from localcode.prompt_cache import FLAGS as _cache_flags
    skip = {"--port", "--host", "--api-key", "--alias", *_cache_flags}
    kept: list[str] = []
    it = iter(range(len(cmd)))
    for i in it:
        if cmd[i] in skip:
            next(it, None)
            continue
        kept.append(cmd[i])
    from localcode.split_gguf import shard_paths

    # A new file at the same path can produce different KV state for identical tokens.
    files = [Path(cmd[0])]
    for flag, value in zip(kept, kept[1:]):
        if flag in {"--model", "-m", "--mmproj", "--model-draft", "--shard"}:
            files.extend(shard_paths(Path(value)))
    ident = list(kept)
    for path in files:
        try:
            st = path.stat()
        except OSError:
            ident.append(None)
        else:
            ident.append((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns))
    return hashlib.sha256(json.dumps(ident).encode()).hexdigest()


def state_matches(alias: str, signature: str, tokens: list[int]) -> bool:
    """A saved state exists for exactly these tokens under this launch."""
    data_file, meta_file = _state_files(alias)
    try:
        meta = json.loads(meta_file.read_text())
    except (OSError, ValueError):
        return False
    return (isinstance(meta, dict) and data_file.is_file() and meta.get("signature") == signature
            and meta.get("n_tokens") == len(tokens) and meta.get("tokens_hash") == _tokens_hash(tokens))


def _tokens_hash(tokens: list[int]) -> str:
    import hashlib
    return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def drop_state(alias: str) -> None:
    for path in _state_files(alias):
        try:
            path.unlink()
        except OSError:
            pass


def _prune_states(keep: str) -> None:
    """Keep the saved states of the MAX_STATE_FILES most recently used models (hundreds of MB each)."""
    keep_stem = f"prefix-{_safe(keep)}"
    metas = sorted(slot_save_dir().glob("prefix-*.json"), key=lambda q: q.stat().st_mtime, reverse=True)
    others = [m for m in metas if m.stem != keep_stem]
    for meta in others[max(0, MAX_STATE_FILES - 1):]:
        for path in (meta, meta.with_suffix(".bin")):
            try:
                path.unlink()
            except OSError:
                pass


def slot_is_fresh(port: int, slot_id: int = 0) -> bool:
    """No request is running and the slot holds nothing yet: a restore cannot overwrite a turn.
    (The server defers a restore aimed at a busy slot and would apply it after that turn.)"""
    snap = slots(port)
    if not snap:
        return False
    if any(s.get("is_processing") for s in snap):
        return False
    slot = next((s for s in snap if s.get("id") == slot_id), None)
    return slot is not None and not int(slot.get("n_prompt_tokens") or 0)


def restore_state(port: int, alias: str, tokens: list[int]) -> float:
    """Load the saved prefix into slot 0. Returns the server's restore time in ms.
    Raises when the server refuses the file or restores a different prompt."""
    r = _post(port, "/slots/0?action=restore", {"filename": state_name(alias)}, 120)
    if not isinstance(r, dict) or r.get("n_restored") != len(tokens):
        raise OSError("restored a different prompt")
    data_file, meta_file = _state_files(alias)
    try:
        os.utime(meta_file)   # most recently used, for _prune_states
    except OSError:
        pass
    timings = r.get("timings") or {}
    return float(timings.get("restore_ms") or 0.0)


def save_state(port: int, alias: str, tokens: list[int], signature: str) -> int:
    """Save slot 0 right after the replay, when it holds exactly ``tokens`` (the prefix and
    nothing else). If a user turn got there first the file holds more, and it is deleted."""
    d = slot_save_dir()
    d.mkdir(parents=True, exist_ok=True)
    data_file, meta_file = _state_files(alias)
    snap = slots(port)
    if not snap or any(s.get("is_processing") for s in snap):
        raise OSError("a request is running")   # the user's turn comes first; the next load replays again
    try:
        _post(port, "/slots/0?action=save", {"filename": state_name(alias)}, 300)
        if parse_slot_tokens(data_file) != tokens:
            raise ValueError("the slot held more than the prefix")
        meta = {"signature": signature, "n_tokens": len(tokens), "tokens_hash": _tokens_hash(tokens)}
        tmp = meta_file.with_suffix(f".{uuid.uuid4().hex}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(meta, f)
        os.replace(tmp, meta_file)
        os.chmod(data_file, 0o600)
    except BaseException:
        drop_state(alias)
        raise
    _prune_states(alias)
    return data_file.stat().st_size


# ---- server I/O --------------------------------------------------------------

def _post(port: int, path: str, body: dict, timeout: float) -> dict:
    from localcode.ui.auth import server_headers
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **server_headers()})
    with local_urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def slots(port: int) -> list[dict] | None:
    try:
        from localcode.ui.auth import server_headers
        req = urllib.request.Request(f"http://127.0.0.1:{port}/slots", headers=server_headers())
        with local_urlopen(req, timeout=2) as r:
            data = json.loads(r.read().decode())
        return data if isinstance(data, list) else None
    except Exception:  # noqa: BLE001
        return None


class Replay:
    """One in-flight prefill of the stored prefix, cancellable from another thread.

    llama-server drops a task whose client went away (checked between
    batches), so closing the socket is the cancel: the tokens read so far
    stay in the slot as a partial prefix. The plugin asks for this the moment
    the user submits, so a still-running warm-up never delays a real turn by
    more than one batch.
    """

    def __init__(self, port: int, timeout: float = 900.0) -> None:
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        self.cancelled = False
        self._lock = threading.Lock()

    def run(self, tokens: list[int]) -> dict:
        body = json.dumps({"prompt": tokens, "n_predict": 1, "cache_prompt": True, "temperature": 0, "id_slot": 0})
        from localcode.ui.auth import server_headers
        with self._lock:
            if self.cancelled:
                raise InterruptedError("Warm-up cancelled")
            self.conn.request("POST", "/completion", body=body, headers={"Content-Type": "application/json", **server_headers()})
        response = self.conn.getresponse()
        r = json.loads(response.read().decode())
        if response.status != 200 or not isinstance(r, dict) or r.get("error") or not r.get("timings"):
            raise OSError("Warm-up did not complete")
        return r.get("timings") or {}

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
        # shutdown() is what unblocks the reader thread; close() alone is
        # deferred while http.client's file wrapper holds the socket.
        sock = getattr(self.conn, "sock", None)
        try:
            if sock is not None:
                sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.conn.close()
        except Exception:  # noqa: BLE001, S110
            pass


def replay(port: int, tokens: list[int], timeout: float = 900.0) -> dict:
    """Prefill the stored prefix. Returns llama-server's timings."""
    return Replay(port, timeout).run(tokens)


def capture(port: int, slot_id: int) -> list[int]:
    """Keep only the prefix. Older servers ignore tokens_only and write a full slot."""
    d = slot_save_dir()
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"warm-{uuid.uuid4().hex}.tokens"
    try:
        _post(port, f"/slots/{slot_id}?action=save", {"filename": path.name, "tokens_only": True}, 120)
        toks = parse_slot_tokens(path)
    finally:
        try:
            path.unlink()
        except OSError:
            pass
    cut = user_start(lambda body: _post(port, "/apply-template", body, 30),
                     lambda ids: str(_post(port, "/detokenize", {"tokens": ids}, 30).get("content") or ""), toks)
    if cut is None or cut < MIN_CAPTURE_TOKENS:
        raise ValueError("no first user message found in the capture")
    return toks[:cut]


# Two marker words rendered through the model's own chat template: the text between them is
# what the template puts between the end of a system message and the user's own words.
_SYSTEM_MARK = "LOCALCODESYSTEMMARK"
_USER_MARK = "LOCALCODEUSERMARK"


def user_header(apply_template) -> str | None:
    """The template's text from the end of the system message to the start of the user's text
    (e.g. "<|im_end|>\n<|im_start|>user\n"). ``apply_template(body) -> {"prompt": str}``."""
    r = apply_template({"messages": [{"role": "system", "content": _SYSTEM_MARK},
                                     {"role": "user", "content": _USER_MARK}]})
    prompt = str((r or {}).get("prompt") or "")
    i, j = prompt.find(_SYSTEM_MARK), prompt.find(_USER_MARK)
    if i < 0 or j <= i:
        return None
    sep = prompt[i + len(_SYSTEM_MARK):j]
    return sep if sep.strip() else None


def user_start(apply_template, detokenize, tokens: list[int]) -> int | None:
    """Number of leading ``tokens`` that come before the first user message's own text: the
    system prompt, tool schemas and the user turn's header, and nothing the user wrote.
    None when the template's user header is not found. ``detokenize(ids) -> str``."""
    sep = user_header(apply_template)
    if not sep or not tokens or sep not in detokenize(tokens):
        return None
    lo, hi = 1, len(tokens)            # smallest k whose text contains the whole header
    while lo < hi:
        mid = (lo + hi) // 2
        if sep in detokenize(tokens[:mid]):
            hi = mid
        else:
            lo = mid + 1
    text = detokenize(tokens[:lo])
    end = text.find(sep) + len(sep)
    # The last token may also carry the start of the user's text (a newline merged with a word).
    return lo - 1 if len(text) > end else lo
