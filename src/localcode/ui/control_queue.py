"""Requests to change LocalCode from outside its window (`localcode mcp serve`).

The supervisor only passes them on: an open window takes the request, runs the same actions as
the chat's `localcode` tool (plugin/control.ts), asks the person there, and posts the answer.
"""
from __future__ import annotations

import os
import threading
import time
import uuid

NO_WINDOW = "No LocalCode window is open. Open LocalCode, then try again."
BUSY_WINDOW = "The open LocalCode window is not responding. Check it, then try again."
CLOSED_WINDOW = "The LocalCode window working on this was closed."
NO_ANSWER = "No answer in the LocalCode window."


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class ControlQueue:
    def __init__(self, alive=pid_alive):
        self._changed = threading.Condition()
        self._waiting: list[dict] = []
        self._tokens: dict[str, str] = {}
        self._progress: dict[str, dict] = {}
        self._asked: dict[str, dict | None] = {}    # id -> the answer, None until it arrives
        self._taken: dict[str, int] = {}            # id -> the window (pid) that took it
        self._windows: set[int] = set()             # the windows that have asked for requests
        self._alive = alive

    def submit(self, request: dict, *, pickup: float = 6.0, answer: float | None = 300.0, token: str = "") -> dict:
        """Hand `request` to a window and wait for its answer. `pickup` bounds how long a window may
        take to collect it, `answer` how long the person may take to decide (None: until it is done or
        its window closes). `token` names it for cancel()."""
        key = uuid.uuid4().hex
        item = {"id": key, "request": request}
        with self._changed:
            self._asked[key] = None
            if token:
                self._tokens[token] = key
            self._waiting.append(item)
            self._changed.notify_all()
            try:
                if not self._changed.wait_for(lambda: item not in self._waiting, pickup):
                    self._windows = {pid for pid in self._windows if self._alive(pid)}
                    return {"ok": False, "message": BUSY_WINDOW if self._windows else NO_WINDOW}
                deadline = None if answer is None else time.monotonic() + answer
                while self._asked[key] is None:
                    left = 1.0 if deadline is None else min(1.0, deadline - time.monotonic())
                    if left <= 0:
                        return {"ok": False, "message": NO_ANSWER}
                    self._changed.wait(left)
                    window = self._taken.get(key, 0)
                    if self._asked[key] is None and window and not self._alive(window):
                        return {"ok": False, "message": CLOSED_WINDOW}
                return self._asked[key]
            finally:
                # The key goes away, which tells the window that nobody waits any more.
                if item in self._waiting:
                    self._waiting.remove(item)
                del self._asked[key]
                self._taken.pop(key, None)
                self._tokens.pop(token, None)
                self._progress.pop(key, None)

    def cancel(self, token: str) -> bool:
        """The app that sent this request gave up on it."""
        with self._changed:
            key = self._tokens.get(token)
            if key is None:
                return False
            self._asked[key] = {"ok": False, "message": "Cancelled."}
            self._changed.notify_all()
            return True

    def next(self, wait: float, window: int = 0) -> dict | None:
        """The next request for a window (its pid), or None after `wait` seconds."""
        deadline = time.monotonic() + wait
        with self._changed:
            if window > 0:
                self._windows.add(window)
            while not self._waiting:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._changed.wait(left)
            item = self._waiting.pop(0)
            if window > 0:
                self._taken[item["id"]] = window
            self._changed.notify_all()
            return item

    def progress(self, token: str) -> dict | None:
        """What the window last said about the running task `token`."""
        with self._changed:
            return self._progress.get(self._tokens.get(token, ""))

    def pending(self, key: str, progress: dict | None = None) -> bool:
        """Whether someone still waits for this answer: a late yes must not change anything."""
        with self._changed:
            if key in self._asked and isinstance(progress, dict):
                self._progress[key] = {"text": str(progress.get("text") or ""), "tokens": progress.get("tokens")}
            return key in self._asked

    def finish(self, key: str, ok: bool, message: str, confirm: str = "", **more: str) -> bool:
        with self._changed:
            if key not in self._asked:
                return False
            self._asked[key] = {"ok": ok, "message": message, **({"confirm": confirm} if confirm else {}),
                                **{name: value for name, value in more.items() if value}}
            self._changed.notify_all()
            return True
