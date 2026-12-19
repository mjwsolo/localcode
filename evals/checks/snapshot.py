"""Readable, normalised text for the requests a scenario sent the model.

Modelled on Codex's context snapshots (codex-rs/core/tests/common/context_snapshot.rs):
each request is rendered as roles, content and tool calls; tool schemas are listed with a
fingerprint each; volatile values (dates, temp paths, ports, ids, durations) are replaced
by placeholders. A request that extends the one before it shows only its new messages; a
request that does not is marked where it first diverges, because everything after that
point is re-read by the server instead of coming from its prompt cache.

Storing, updating and diffing the text is syrupy's job (see test_snapshots.py).
"""
from __future__ import annotations

import hashlib
import json
import re

MAX_INLINE = 2400          # longer text shows its head, tail and a fingerprint of the whole
HEAD, TAIL = 1200, 400


def fingerprint(value) -> str:
    data = value if isinstance(value, str) else json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()[:12]


# ── Normalising ───────────────────────────────────────────────────────

_DATE_WORDS = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{1,2} \d{4}"
_PATTERNS = [
    # A real account name must never reach a committed snapshot.
    (re.compile(r"/(?:Users|home)/[^/\s:\"']+"), "<USER_HOME>"),
    (re.compile(_DATE_WORDS), "<DATE>"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"), "<DATE>"),
    (re.compile(r"\b(?:127\.0\.0\.1|localhost):\d{2,5}\b"), "127.0.0.1:<PORT>"),
    (re.compile(r"\bses_[0-9A-Za-z]{8,}\b"), "<SESSION_ID>"),
    (re.compile(r"\b(?:msg|prt|tool|sh|call)_[0-9A-Za-z]{10,}\b"), "<ID>"),
    (re.compile(r"\b[0-9a-f]{32,}\b"), "<HASH>"),
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"), "<UUID>"),
    (re.compile(r"\b\d+(?:\.\d+)?\s?(?:ms|s|sec|seconds)(?![\w])"), "<DURATION>"),
]


class Normalizer:
    """Replaces this run's paths and other volatile values with stable placeholders."""

    def __init__(self, paths: dict[str, str], ports: list[int] = ()):
        aliases: list[tuple[str, str]] = []
        for key, tag in (("workspace", "<WORKSPACE>"), ("home", "<HOME>"), ("tmp", "<TMPDIR>"), ("root", "<ROOT>")):
            p = paths.get(key)
            if not p:
                continue
            p = p.rstrip("/")
            forms = {p, p.replace("/private/var/", "/var/", 1), p.replace("/private/tmp/", "/tmp/", 1)}
            if p.startswith("/var/") or p.startswith("/tmp/"):
                forms.add("/private" + p)
            aliases += [(f, tag) for f in forms]
        # Longest first, so the workspace wins over the root that contains it.
        self.aliases = sorted(aliases, key=lambda a: -len(a[0]))
        self.ports = [str(p) for p in ports]

    def __call__(self, text: str) -> str:
        if not isinstance(text, str):
            return text
        for raw, tag in self.aliases:
            text = text.replace(raw, tag)
        for port in self.ports:
            text = re.sub(rf"(?<![0-9]){port}(?![0-9])", "<PORT>", text)
        for rx, tag in _PATTERNS:
            text = rx.sub(tag, text)
        return text

    def json(self, value):
        if isinstance(value, str):
            return self(value)
        if isinstance(value, list):
            return [self.json(v) for v in value]
        if isinstance(value, dict):
            return {k: self.json(v) for k, v in value.items()}
        return value


# ── Request structure ─────────────────────────────────────────────────

def system_text(body: dict) -> str:
    return "\n".join(m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
                     for m in body.get("messages", []) if m.get("role") == "system")


def conversation(body: dict) -> list[dict]:
    return [m for m in body.get("messages", []) if m.get("role") != "system"]


def settings(body: dict) -> dict:
    return {k: v for k, v in body.items() if k not in ("messages", "tools")}


def first_difference(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def divergence(prev: dict, cur: dict) -> tuple[str, int | None]:
    """How `cur` relates to `prev` as a token prefix: ('extends', None) or ('diverged', at).
    at = -2 for the tools, -1 for the system prompt, else the conversation message index."""
    if json.dumps(prev.get("tools"), sort_keys=True) != json.dumps(cur.get("tools"), sort_keys=True):
        return "diverged", -2
    if system_text(prev) != system_text(cur):
        return "diverged", -1
    a, b = conversation(prev), conversation(cur)
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return "diverged", i
    if len(b) < len(a):
        return "diverged", len(b)
    return "extends", None


# ── Rendering ─────────────────────────────────────────────────────────

def _indent(text: str, pad: str = "    ") -> str:
    return "\n".join((pad + line).rstrip() for line in text.split("\n"))


def _bounded(text: str) -> str:
    if len(text) <= MAX_INLINE:
        return text
    return (text[:HEAD] + f"\n<... {len(text) - HEAD - TAIL} chars elided; whole text {len(text)} chars, sha={fingerprint(text)} ...>\n"
            + text[-TAIL:])


def _content(content, norm: Normalizer) -> list[str]:
    if content is None:
        return []
    if isinstance(content, str):
        return [_bounded(norm(content))] if content else ["<empty>"]
    out = []
    for part in content:
        kind = part.get("type")
        if kind == "text":
            out.append(_bounded(norm(part.get("text", ""))))
        elif kind == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            head, _, data = url.partition(",")
            out.append(f"<image {head.removeprefix('data:')} {len(data)} base64 chars, sha={fingerprint(data)}>")
        else:
            out.append(f"<{kind} part, sha={fingerprint(part)}>")
    return out


def render_message(index: int, m: dict, norm: Normalizer) -> str:
    role = m.get("role")
    head = f"[{index:02d}] {role}"
    if role == "tool":
        head += f" ({m.get('tool_call_id')})"
    extra = sorted(set(m) - {"role", "content", "tool_calls", "tool_call_id", "reasoning_content"})
    if extra:
        head += " {" + ", ".join(f"{k}={json.dumps(norm.json(m[k]))}" for k in extra) + "}"
    lines = []
    if m.get("reasoning_content"):
        lines.append("reasoning: " + _bounded(norm(m["reasoning_content"])))
    lines += _content(m.get("content"), norm)
    for tc in m.get("tool_calls") or []:
        f = tc.get("function", {})
        args = f.get("arguments", "")
        try:
            args = json.dumps(norm.json(json.loads(args)), ensure_ascii=False)
        except (TypeError, ValueError):
            args = norm(args)
        lines.append(f"-> {f.get('name')} {_bounded(args)} ({tc.get('id')})")
    if len(lines) > 1 and any("\n" in l for l in lines):
        return head + ":\n" + _indent("\n---\n".join(lines))
    return head + ":\n" + _indent("\n".join(lines) if lines else "<no content>")


def render_tool_line(tool: dict) -> str:
    f = tool.get("function", tool)
    desc = " ".join(str(f.get("description", "")).split())
    desc = desc if len(desc) <= 90 else desc[:87] + "..."
    args = sorted((f.get("parameters") or {}).get("properties", {}))
    return f"  - {f.get('name')}: {desc}; args=[{', '.join(args)}]; sha={fingerprint(tool)}"


def render_tools(tools: list[dict], norm: Normalizer) -> str:
    tools = norm.json(tools)
    return f"tools ({len(tools)}; sha={fingerprint(tools)}):\n" + "\n".join(render_tool_line(t) for t in tools)


def _describe_divergence(prev: dict, cur: dict, at: int, norm: Normalizer) -> str:
    if at == -2:
        return "tool schemas changed"
    if at == -1:
        a, b = norm(system_text(prev)), norm(system_text(cur))
        i = first_difference(a, b)
        return f"system prompt changed at char {i}: {a[max(0, i - 30):i + 40]!r} -> {b[max(0, i - 30):i + 40]!r}"
    pa, pb = conversation(prev), conversation(cur)
    if at >= len(pb):
        return f"history truncated to {len(pb)} of {len(pa)} messages"
    a = json.dumps(norm.json(pa[at]), ensure_ascii=False); b = json.dumps(norm.json(pb[at]), ensure_ascii=False)
    i = first_difference(a, b)
    return f"message {at:02d} ({pa[at].get('role')}) changed at char {i}: {a[max(0, i - 30):i + 50]!r} -> {b[max(0, i - 30):i + 50]!r}"


def render(scenario, result: dict) -> str:
    """The snapshot text for one scenario run."""
    norm = Normalizer(result["paths"], result.get("ports", []))
    out = [f"Scenario: {scenario.name}", scenario.description]
    if scenario.known_issue:
        out.append(f"KNOWN ISSUE: {scenario.known_issue}")
    reqs = result["requests"]
    turn_of = {n: i for i, t in enumerate(result["turns"], 1) for n in t["requests"]}
    session_start = {t["requests"][0] for t in result["turns"] if t["new_session"] and t["requests"]}
    out.append("")
    out.append("## Turns")
    for i, t in enumerate(result["turns"], 1):
        flags = [f"exit {t['rc']}" if not t.get("interrupt") else f"interrupted, exit {t['rc']}"]
        if t["new_session"]:
            flags.append("new session")
        if t.get("auto_rejected"):
            flags.append("a permission request was auto-rejected")
        reqlist = ", ".join(str(n) for n in t["requests"]) or "none"
        out.append(f"{i}. {norm(t['prompt'])!r} ({'; '.join(flags)}) -> requests {reqlist}")
    if result.get("changed"):
        out.append("workspace changes: " + ", ".join(result["changed"]))
    if not reqs:
        out.append("\n(no requests)")
        return "\n".join(out) + "\n"

    first = reqs[0]["body"]
    out += ["", "## Prefix (request 1)",
            f"system prompt: {len(norm(system_text(first)))} chars, sha={fingerprint(norm(system_text(first)))}",
            f"settings: {json.dumps(norm.json(settings(first)), sort_keys=True)}",
            render_tools(first.get("tools") or [], norm)]
    out += ["", "## Requests"]
    prev = None
    for r in reqs:
        body = r["body"]
        label = [f"turn {turn_of.get(r['n'], '?')}", r["kind"]]
        convo = conversation(body)
        start = 0
        notes = []
        if prev is not None:
            how, at = divergence(prev, body)
            if r["n"] in session_start and how == "diverged" and at is not None and at >= 0:
                # A new session: what matters is that it reuses the cached system prompt and tools.
                label.append(f"new session; system prompt and tools identical to request {r['n'] - 1}")
                start = 0
            elif how == "extends":
                start = len(conversation(prev))
                label.append(f"extends request {r['n'] - 1} (+{len(convo) - start})")
            else:
                label.append(f"DIVERGES from request {r['n'] - 1}" + ("; new session" if r["n"] in session_start else ""))
                notes.append("!! " + _describe_divergence(prev, body, at, norm))
                if at == -1:
                    notes.append(f"system prompt: {len(norm(system_text(body)))} chars, sha={fingerprint(norm(system_text(body)))}")
                if at == -2:
                    notes.append(render_tools(body.get("tools") or [], norm))
                start = max(at, 0)
            if settings(prev) != settings(body):
                notes.append(f"settings: {json.dumps(norm.json(settings(body)), sort_keys=True)}")
        out.append(f"-- request {r['n']} ({'; '.join(label)}) --")
        out += notes
        if prev is not None and start and start == len(convo):
            out.append("<no new messages>")
        for i in range(start, len(convo)):
            out.append(render_message(i, convo[i], norm))
        prev = body
    return "\n".join(out) + "\n"


def normalised_system(result: dict) -> tuple[str, list]:
    """The normalised system prompt and tools of a run's first request that carries tools."""
    norm = Normalizer(result["paths"], result.get("ports", []))
    body = next(r["body"] for r in result["requests"] if r["body"].get("tools"))
    return norm(system_text(body)), norm.json(body["tools"])


def render_prefix(result: dict) -> str:
    """The full normalised system prompt and tool schemas of a run's first request."""
    norm = Normalizer(result["paths"], result.get("ports", []))
    body = result["requests"][0]["body"]
    sysp = norm(system_text(body)); tools = norm.json(body.get("tools") or [])
    return ("# The cached prefix every session starts with: the system prompt, then the tool schemas.\n"
            "# A change here re-reads the whole prompt for every user on their next turn.\n\n"
            f"## System prompt ({len(sysp)} chars, sha={fingerprint(sysp)})\n{sysp}\n\n"
            f"## Tools ({len(tools)}; sha={fingerprint(tools)})\n{json.dumps(tools, indent=2, ensure_ascii=False)}\n")


# ── Prefix assertions ─────────────────────────────────────────────────

def history_problems(result: dict) -> list[str]:
    """Within a session, each request should extend the one before it, so the server reuses
    its whole cache. Allowed exceptions: the first request after a compaction summary (the
    history is replaced by design), and the compaction request itself (it extends)."""
    problems = []
    new = {t["requests"][0] for t in result["turns"] if t["new_session"] and t["requests"]}
    reqs = result["requests"]
    for prev, cur in zip(reqs, reqs[1:]):
        if cur["n"] in new or prev["kind"] == "compaction":
            continue
        how, at = divergence(prev["body"], cur["body"])
        if how == "extends":
            continue
        where = {-2: "the tool schemas", -1: "the system prompt"}.get(at, f"message {at:02d}")
        kept = max(at, 0)
        problems.append(f"request {cur['n']} re-reads from {where}: it keeps {kept} "
                        f"of request {prev['n']}'s {len(conversation(prev['body']))} conversation messages")
    return problems

def prefix_problems(result: dict) -> list[str]:
    """System prompt and tools must be byte-identical across every request of a session that
    carries tools, and across sessions in the same workspace."""
    problems = []
    reqs = [r for r in result["requests"] if r["body"].get("tools")]
    if not reqs:
        return ["no request carried tools"]
    sess_of = {}
    s = 0
    for t in result["turns"]:
        if t["new_session"]:
            s += 1
        for n in t["requests"]:
            sess_of[n] = s
    base = reqs[0]
    for r in reqs[1:]:
        where = "across sessions" if sess_of.get(r["n"]) != sess_of.get(base["n"]) else "within a session"
        if system_text(r["body"]) != system_text(base["body"]):
            i = first_difference(system_text(base["body"]), system_text(r["body"]))
            problems.append(f"system prompt of request {r['n']} differs from request {base['n']} ({where}) at char {i}")
        if json.dumps(r["body"]["tools"], sort_keys=True) != json.dumps(base["body"]["tools"], sort_keys=True):
            problems.append(f"tool schemas of request {r['n']} differ from request {base['n']} ({where})")
    return problems
