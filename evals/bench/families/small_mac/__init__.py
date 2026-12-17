"""Small-Mac experience: the same short everyday tasks, run on the 16 and 24 GB tiers with the default model.

The tasks are deliberately easy; what matters on a small Mac is whether they finish, how long until the first
useful action, swap growth and decode rate. Graded on success (hidden tests, no time-out); the CLI's report puts
time to first action, time per success, decode rate and Mac state (swap, power, thermal) beside it per tier.
Vision stays loaded, as it does for users.

Evidence: the default 16 GB model took 27 min for 14 tasks; another took 8 min at the same pass rate.
"""
from . import controls, generator  # noqa: F401
