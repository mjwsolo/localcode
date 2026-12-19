"""Requests to change LocalCode from outside its window (`localcode mcp serve`).

The supervisor only passes them on: an open window takes the request, runs the same actions as
the chat's `localcode` tool (plugin/control.ts), asks the person there, and posts the answer.
"""
from __future__ import annotations

import threading
import time
import uuid

TASK_TIMEOUT_S = 3600   # a task sent from another app
NO_WINDOW = "No LocalCode window is open. Open LocalCode, then try again."


class ControlQueue:
    def __init__(self):
        self._changed = threading.Condition()
        self._waiting: list[dict] = []
        self._tokens: dict[str, str] = {}
        self._asked: dict[str, dict | None] = {}    # id -> the answer, None until it arrives

    def submit(self, request: dict, *, pickup: float = 6.0, answer: float = 300.0, token: str = "") -> dict:
        """Hand `request` to a window and wait for its answer. `pickup` bounds how long a window may
        take to collect it, `answer` how long the person may take to decide. `token` names it for cancel()."""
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
                    return {"ok": False, "message": NO_WINDOW}
                self._changed.wait_for(lambda: self._asked[key] is not None, answer)
                # Cancelled or timed out: the key goes away, which tells the window that nobody waits any more.
                return self._asked[key] or {"ok": False, "message": "No answer in the LocalCode window."}
            finally:
                if item in self._waiting:
                    self._waiting.remove(item)
                del self._asked[key]
                self._tokens.pop(token, None)

    def cancel(self, token: str) -> bool:
        """The app that sent this request gave up on it."""
        with self._changed:
            key = self._tokens.get(token)
            if key is None:
                return False
            self._asked[key] = {"ok": False, "message": "Cancelled."}
            self._changed.notify_all()
            return True

    def next(self, wait: float) -> dict | None:
        """The next request for a window, or None after `wait` seconds."""
        deadline = time.monotonic() + wait
        with self._changed:
            while not self._waiting:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._changed.wait(left)
            item = self._waiting.pop(0)
            self._changed.notify_all()
            return item

    def pending(self, key: str) -> bool:
        """Whether someone still waits for this answer: a late yes must not change anything."""
        with self._changed:
            return key in self._asked

    def finish(self, key: str, ok: bool, message: str, confirm: str = "") -> bool:
        with self._changed:
            if key not in self._asked:
                return False
            self._asked[key] = {"ok": ok, "message": message, **({"confirm": confirm} if confirm else {})}
            self._changed.notify_all()
            return True
