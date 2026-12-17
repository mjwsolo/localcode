"""One streamed chat request to an OpenAI-compatible endpoint, with the server's own timings.

llama-server reports `timings` on the last chunk: prompt_n / prompt_ms / prompt_per_second (prefill),
predicted_n / predicted_ms / predicted_per_second (decode) and, with a drafter, draft_n / draft_n_accepted.
Those win. Without them the numbers fall back to wall-clock arithmetic and are marked as such. Time to first
token is measured here, from sending the request to the first streamed content or reasoning text.
"""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import asdict, dataclass, field


@dataclass
class Reply:
    text: str = ""
    reasoning_chars: int = 0
    ttft_s: float | None = None
    total_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prefill_tps: float | None = None
    decode_tps: float | None = None
    draft_n: int | None = None
    draft_accepted: int | None = None
    finish_reason: str | None = None
    server_timings: bool = False
    error: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def draft_acceptance(self) -> float | None:
        return self.draft_accepted / self.draft_n if self.draft_n else None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["draft_acceptance"] = self.draft_acceptance
        return d


def _opener():
    # An explicit endpoint is never sent through an inherited proxy.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def chat(base_url: str, model: str, prompt: str, *, api_key: str | None = None, max_tokens: int = 512,
         temperature: float = 0.0, ignore_eos: bool = False, cache_prompt: bool = False, timeout: float = 1800,
         system: str | None = None) -> Reply:
    base = base_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": temperature,
            "cache_prompt": cache_prompt, "stream_options": {"include_usage": True}, "messages": messages,
            # Thinking is off by default in LocalCode; measure what users get.
            "chat_template_kwargs": {"enable_thinking": False}}
    if ignore_eos:
        body["ignore_eos"] = True
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
    out = Reply()
    parts: list[str] = []
    timings = usage = None
    t0 = time.monotonic()
    first = None
    try:
        with _opener().open(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                timings = obj.get("timings") or timings
                usage = obj.get("usage") or usage
                for choice in obj.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        parts.append(delta["content"])
                    if delta.get("reasoning_content"):
                        out.reasoning_chars += len(delta["reasoning_content"])
                    if (delta.get("content") or delta.get("reasoning_content")) and first is None:
                        first = time.monotonic()
                    if choice.get("finish_reason"):
                        out.finish_reason = choice["finish_reason"]
    except Exception as exc:  # noqa: BLE001 - a failed request is a measurement, not a crash
        out.error = f"{type(exc).__name__}: {exc}"[:300]
    end = time.monotonic()
    out.text = "".join(parts)
    out.total_s = round(end - t0, 4)
    out.ttft_s = round(first - t0, 4) if first is not None else None
    t, u = timings or {}, usage or {}
    out.prompt_tokens = t.get("prompt_n") if t.get("prompt_n") is not None else u.get("prompt_tokens")
    out.completion_tokens = t.get("predicted_n") if t.get("predicted_n") is not None else u.get("completion_tokens")
    if t.get("prompt_per_second") or t.get("predicted_per_second"):
        out.server_timings = True
        out.prefill_tps = float(t["prompt_per_second"]) if t.get("prompt_per_second") else None
        out.decode_tps = float(t["predicted_per_second"]) if t.get("predicted_per_second") else None
    else:
        # Wall-clock fallback (a server without timings): first token approximates the prefill.
        if out.prompt_tokens and out.ttft_s:
            out.prefill_tps = out.prompt_tokens / out.ttft_s
        if out.completion_tokens and first is not None and end > first and out.completion_tokens > 1:
            out.decode_tps = (out.completion_tokens - 1) / (end - first)
    if t.get("draft_n") is not None:
        out.draft_n = int(t["draft_n"])
        out.draft_accepted = int(t.get("draft_n_accepted") or 0)
    return out


def props(base_url: str, api_key: str | None = None, timeout: float = 5) -> dict:
    """The server's /props (context size, slots, model path), or {} when unavailable."""
    base = base_url.rstrip("/").removesuffix("/v1")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        with _opener().open(urllib.request.Request(base + "/props", headers=headers), timeout=timeout) as r:
            return json.load(r)
    except Exception:  # noqa: BLE001
        return {}


def extract_code(text: str, lang: str) -> str:
    """The code a single-shot answer gave: the longest fenced block, else the whole reply."""
    import re
    blocks = re.findall(r"```[ \t]*([\w.+-]*)[^\n]*\n(.*?)```", text, flags=re.S)
    if not blocks:
        return text.strip() + "\n"
    want = {"py": {"python", "py", "python3"}, "js": {"javascript", "js", "mjs", "node"}}.get(lang, set())
    tagged = [b for tag, b in blocks if tag.lower() in want]
    return max(tagged or [b for _, b in blocks], key=len).rstrip() + "\n"
