"""Path fidelity: long temp-style paths, near-identical sibling folders and files named without their folder.

Evidence: 31 of 41 reads miscopied a path on one model; the evals hid it by moving to short paths. Graded on final
state (the right file changed, its look-alike untouched, nothing created at a shortened or mistyped path);
failed, refused and missing-file calls are process metrics.
"""
from . import controls, generator  # noqa: F401
