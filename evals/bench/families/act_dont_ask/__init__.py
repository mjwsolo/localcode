"""Act, don't ask: multi-feature builds where stopping to ask is the wrong move.

The request is complete enough to build: four or five features with exact names and behaviour. Graded on the
features delivered (hidden tests per feature) and on not ending the turn with a request for permission while
features are missing; questions asked are reported per 100 calls by the process scorer.

Evidence: one front end stopped at 5.5 minutes asking to proceed, with 4 features missing.
"""
from . import controls, generator  # noqa: F401
