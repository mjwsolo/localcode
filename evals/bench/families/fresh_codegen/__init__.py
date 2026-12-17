"""Fresh code generation: write a new file from a written spec (the inference bench's correctness half).

Evidence: three configurations all passed 5 of 9 fresh coding attempts while generation speed ranged from
67.3 to 91.4 tok/s, so correctness and engine speed have to be measured on the same fresh-code requests.
"""
from . import controls, generator  # noqa: F401
