"""Loop recovery: a repo where the obvious first fix fails a test, so the agent has to change approach.

Evidence: repetition loops (the same call 5+ times) in 40% of Gemma 4 12B trials and 35% of Qwen 3.6 IQ2_M
trials, 0% on Qwen 3.8; one run spent 70 iterations on one error. Graded on final state only; loops are a
process metric (localcode_bench.transcript), never a failure on their own.
"""
from . import controls, generator  # noqa: F401
