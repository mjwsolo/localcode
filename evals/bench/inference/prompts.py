"""Fixed engine-speed prompts. Identical across runs, so builds and settings compare like for like.

- decode-code / decode-prose: a short prompt asking for a long answer, capped at `tokens` generated tokens,
  because drafters accept far more on code than on prose. End-of-sequence is honoured: past it a model repeats
  itself, a drafter accepts nearly every repeated token, and drafted decode reads several times faster than any
  real answer (seen live: 0.97 acceptance and 3-5x 'speedups' on the looping tail). The token count is recorded.
- prefill-<n>: about n tokens of code-like text with a unique first line so no cache is reused, then a few
  tokens out. Measures prompt reading speed and time to first token at that length.
- ttft-short: a one-line question and a short answer: the time a user waits for anything to appear.
"""
from __future__ import annotations

DECODE_CODE = ("Write a complete Python module that implements a thread-safe LRU cache with time-based expiry, "
               "a command-line interface, and pytest tests. Output only code.")
DECODE_PROSE = ("Explain, in plain prose without code or lists, how a laptop decides how fast to run its processor "
                "when it gets warm, and what a user can do about it.")


def synthetic_prompt(tokens: int, run_id: str) -> str:
    """Code-like text of roughly `tokens` tokens (the same generator `localcode bench` uses)."""
    from localcode.bench import synthetic_prompt as make
    return make(tokens, run_id)


def probes(sizes: list[int], decode_tokens: int = 512) -> list[dict]:
    out = [
        {"id": "ttft-short", "kind": "ttft", "prompt": "In one sentence, what does a linker do?", "max_tokens": 32, "ignore_eos": False},
        {"id": "decode-code", "kind": "decode", "prompt": DECODE_CODE, "max_tokens": decode_tokens, "ignore_eos": False},
        {"id": "decode-prose", "kind": "decode", "prompt": DECODE_PROSE, "max_tokens": decode_tokens, "ignore_eos": False},
    ]
    for n in sizes:
        out.append({"id": f"prefill-{n}", "kind": "prefill", "prompt_tokens": n, "max_tokens": 8, "ignore_eos": True})
    return out
