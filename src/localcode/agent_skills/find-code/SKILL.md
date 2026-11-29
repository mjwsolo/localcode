---
name: find-code
description: Find where something is in this project's code (a function, setting or behaviour). Use for "where is", "where does", "which file" questions and before editing unfamiliar code.
---

Search fast and answer precisely. At most 3 rounds of searching.

1. Turn the question into 3-5 search terms: likely names (snake_case and camelCase), key words, synonyms. Run all the grep searches **in one message**, as separate tool calls, so they run together.
2. From the matches, pick the 1-2 most likely **definitions** (`def`, `class`, `function`, a constant), not every mention.
3. Read about 40 lines around each pick to confirm it does what was asked.
4. Answer with the place that actually does it: one `path:start-end`, the function or block you read. Add a second only when the work is really split across two places. Leave out callers, wrappers, tests and related code unless the question asks for them: every extra location is noise the user must check.
5. Never cite a file you did not read, and never guess a path or line.

If nothing matches after 3 rounds, say what you searched for and ask for a hint.
