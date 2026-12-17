"""Tool-call validity per quant: identical tasks whose tool arguments are easy to get wrong.

Quotes and backslashes inside strings, non-ASCII text, paths with spaces, nested JSON and JavaScript template
literals. Run the same variants across 2, 4 and 8 bit quants (tiers.toml lists them) and across server builds.

Evidence: a community GGUF never executed one tool call in 28 trials; Gemma 4 12B had invalid arguments in 12%
of calls. Graded on final state; invalid, printed and malformed calls are process metrics.
"""
from . import controls, generator  # noqa: F401
