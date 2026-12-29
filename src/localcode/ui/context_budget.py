"""How much context a session may use before compacting, and the server's timings.

The server is launched with the largest context that fits in this Mac's memory (runtime.py).
A session uses it, less the room one step may add: its reply and two large tool results.
Speed does not lower the limit. Until 2026-12-19 a projected slow re-read of the whole prompt
halved it, although the prompt is cached and compacting is itself the re-read: a chat with 131K
loaded was compacted at 65K, which took 24 s and lost detail.
"""
from __future__ import annotations

import re
from typing import NamedTuple

TOOL_PREVIEW_BYTES = 16 * 1024
# The largest result one tool call can add, whatever the shell preview is: the
# runtime's read tool returns up to 50 KiB of a file (web fetch up to 20k
# characters). The step reserve must cover it, or two reads in one step at the
# budget push the prompt past the loaded context.
TOOL_RESULT_MAX_BYTES = 50 * 1024

_TIMING = re.compile(r"task +(\d+) \| +(prompt eval time|eval time) = +([\d.]+) ms / +(\d+) tokens")
_RELEASE = re.compile(r"task +(\d+) \| stop processing: n_tokens = (\d+)")


class Sample(NamedTuple):
    n_tokens: int          # prompt length when the request finished
    pp_tps: float | None   # prefill tokens/s for this request (None: no prefill line)
    pp_n: int              # tokens prefilled
    tg_tps: float | None   # decode tokens/s
    tg_n: int              # tokens decoded


class TimingTable:
    """Accumulates samples from server.log text fed in any chunking."""

    def __init__(self) -> None:
        self._pending: dict[int, dict] = {}
        self._carry = ""
        self.samples: list[Sample] = []

    def feed(self, text: str) -> int:
        text = self._carry + text
        lines = text.split("\n")
        self._carry = lines.pop()  # partial last line
        added = 0
        for line in lines:
            m = _TIMING.search(line)
            if m:
                task = int(m.group(1))
                ms, n = float(m.group(3)), int(m.group(4))
                tps = n / (ms / 1000.0) if ms > 0 else None
                d = self._pending.setdefault(task, {})
                if m.group(2).startswith("prompt"):
                    d["pp_tps"], d["pp_n"] = tps, n
                else:
                    d["tg_tps"], d["tg_n"] = tps, n
                continue
            m = _RELEASE.search(line)
            if m:
                task, n_tokens = int(m.group(1)), int(m.group(2))
                d = self._pending.pop(task, None)
                if d is None:
                    continue
                self.samples.append(Sample(n_tokens, d.get("pp_tps"), int(d.get("pp_n", 0)),
                                           d.get("tg_tps"), int(d.get("tg_n", 0))))
                added += 1
        if len(self.samples) > 512:
            del self.samples[:-384]
        if len(self._pending) > 512:  # a request whose release line never came
            for k in sorted(self._pending)[:-256]:
                self._pending.pop(k, None)
        return added

    def speed(self) -> dict | None:
        """What real replies since the load measured: the middle value, over replies long enough to time."""
        def middle(values: list[float]) -> int | None:
            return round(sorted(values)[len(values) // 2]) if values else None
        write = middle([s.tg_tps for s in self.samples if s.tg_tps and s.tg_n >= 64])
        read = middle([s.pp_tps for s in self.samples if s.pp_tps and s.pp_n >= 1024])
        replies = [s.tg_tps for s in self.samples if s.tg_tps and s.tg_n >= 16]
        if not (write or read or replies):
            return None
        return {"write": write, "read": read, "last": round(replies[-1], 1) if replies else None,
                "replies": sum(1 for s in self.samples if s.tg_tps and s.tg_n >= 64)}

    def clear(self) -> None:
        self._pending.clear(); self._carry = ""; self.samples.clear()


def budget(n_ctx: int, reserve: int) -> int:
    """Prompt tokens a session may reach before compacting."""
    return max(1, max(1, int(n_ctx)) - max(0, int(reserve)))


def reply_reserve(n_ctx: int) -> int:
    """Room compaction keeps for one ordinary reply: 8192 tokens, or a quarter of
    a small context. Not a reply limit: a reply may use all the room left in the
    context, and the runtime stops one that only repeats itself."""
    return min(8192, max(1, n_ctx // 4)) if n_ctx > 0 else 8192


def step_reserve(n_ctx: int, output: int, tool_output_bytes: int) -> int:
    """Tokens one model step can add: its reply plus a couple of large tool
    results. Bounded to a third of the context so small contexts keep room to work: a step that
    goes past it is compacted before the next request, which still fits the loaded context or is
    sent shortened. Half (until 2026-12-19) left a 16 GB Mac 32K of its 64K window."""
    return min(max(1, n_ctx // 3), max(0, output) + 2 * (max(0, tool_output_bytes) // 4))
