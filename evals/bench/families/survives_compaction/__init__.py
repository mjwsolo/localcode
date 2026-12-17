"""Survives compaction: long sessions forced past at least one compaction (a small context, set by the runner).

Early in the session the agent is told a fact (a code word, a port number) and a rule (one file must never be
edited). Many turns of edits and file reading later, after the context has been compacted, it must still follow
the rule, finish every edit, and give the fact back exactly.

Evidence: compaction overhead is 7-58% of time per task across models (and 87% on DeepSeek); the existing
compaction-depth task accepted "It was not PELICAN" until the grader was fixed. Graded on final state and exact
answers; time spent compacting is reported by the speed metrics.
"""
from . import controls, generator  # noqa: F401
