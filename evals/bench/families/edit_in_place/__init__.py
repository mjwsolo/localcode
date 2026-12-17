"""Edit in place: 300-1,000 line files with near-duplicate blocks and several edits per task.

Evidence: Qwen 3.6 IQ2_M rewrote whole files 5x as often as its Q8 quant, and one task spent 17K of 33K
generated tokens rewriting. Graded on final state (the three edits landed, every other block byte-identical);
edit misses and full rewrites are process metrics.
"""
from . import controls, generator  # noqa: F401
