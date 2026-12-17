"""The inference bench: engine speed on fixed prompts, and fresh code generation scored by hidden tests.

It separates how fast the engine runs (decode, prefill, time to first token, drafter acceptance) from how the
model behaves as an agent. Both halves talk to an OpenAI-compatible endpoint: a `localcode serve` or llama-server
already running, or one the runner starts for an installed model.
"""
