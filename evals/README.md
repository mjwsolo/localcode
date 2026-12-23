# localcode evals

The task suite runs on [Inspect AI](https://inspect.aisi.org.uk), the UK AI Security
Institute's evaluation framework. Inspect owns the run: datasets, epochs, limits, logs,
scoring, comparison and the viewer. This directory adds only what is specific to
LocalCode: the tasks, a solver that drives the real UI, and a grader per task.

Nothing here is part of the `localcode` package, and nothing leaves the machine.

## Which eval for what

| Question | Eval |
| --- | --- |
| How good is LocalCode with this model, and may this release ship? | [the Local AI Intelligence Index](local_index/README.md), the main benchmark |
| Did a change break something LocalCode must always do? | the regression set below |
| How fast is a model, and how does it fail? | [LocalCode Bench](bench/README.md) |

The index runs on Harbor, which its tasks are written for. Everything below runs on Inspect.

## Run it

```
pip install -e evals                      # inspect-ai plus this suite, in any environment
inspect eval localcode_evals/regression --model localcode/<model>
inspect view
```

`<model>` is an installed GGUF name without `.gguf`, or a catalog group key such as
`qwen-3.8-27b`, in which case the picker chooses the quant exactly as it would for a
user. Models are never downloaded for you.

| Want | Command |
| --- | --- |
| The release-blocking set | `inspect eval localcode_evals/regression --model localcode/<model>` |
| The harder, informational set | `inspect eval localcode_evals/tracking --model localcode/<model>` |
| Named tasks | `inspect eval localcode_evals/localcode -T ids=fix-one-bug,add-test --model ...` |
| Repeat each task (pass@k, pass^k) | `--epochs 3 --epochs-reducer mean,pass_at_3,at_least_3` |
| A 16 GB Mac's choices | `-T ram_gb=16 --model localcode/<group key>` |
| Several models, resumable | `inspect eval-set localcode_evals/regression --model localcode/a,localcode/b --log-dir logs/x` |
| A/B a launcher setting | `-T env='{"LOCALCODE_LLAMA_CPP_MTP_DRAFT": "0"}'`, then compare the two logs |
| Compare two runs, apply the gate rule | `python3 evals/gate.py <baseline log or dir> <candidate log or dir>` |
| Compare successful tasks on matching trials, including HarnessBench | `python3 evals/gate.py <baseline> <candidate> --set all --require-task-speedup` |
| Keep the workspace of a failing sample | `--no-sandbox-cleanup` |

The checkout under test is the one this directory sits in; `LOCALCODE_EVALS_REPO`
points at another. The supervisor runs under `LOCALCODE_PY`, else `<checkout>/.venv/bin/python`.

## LocalCode Bench

`bench/` holds LocalCode Bench, the model track: an inference bench (decode, prefill, time to first token and fresh
code generation, drafter on and off) and ten families of generated agent tasks that measure what pass rates hide
(loops, miscopied paths, rewrites, false "done" claims, writes outside the project, compaction). Same Inspect
runner and logs as the suite here; every grader is proven by controls before it grades a model. The harness track
(UI and plugin scenario tests) is separate. See [bench/README.md](bench/README.md).

```sh
python -m pip install -e "evals[bench]"
python -m localcode_bench controls --existing      # prove every grader, here and in the bench
python -m localcode_bench run --tier 16            # the 16 GB tier's models on the regression split
```

## Harness-Bench, run locally

`inspect eval localcode_evals/harnessbench --model localcode/<model>` runs
[Harness-Bench 3.0](https://github.com/Qihoo360/harness-bench) through the same solver:
realistic jobs across software engineering, IT operations, compliance, data and office
work, each in its own workspace. It measures the agent harness, which is the product.
Benchmarks that mostly rank the model (Aider Polyglot, LiveCodeBench, SWE-bench) are
deliberately absent.

No Docker, no cloud. The data is not in this repository and is never fetched for you:
`python -m localcode_evals.data` shows whether it is present and current, and the command.

Some graders require Python 3.10 or newer with PyYAML. By default Inspect uses its own
interpreter; `-T grader_python=/absolute/path/to/python` names another.

Grading is the benchmark's own. Each task's hidden `evaluate_cases` reports one
observation per business case, and Harness-Bench's aggregator applies the weights, core
cases and safety gates. `task_success` needs the pass threshold, every core case and
every gate; `outcome_score` is the weighted fraction. The grader sees a copy of the
workspace without this suite's own files.

| Argument | Meaning |
| --- | --- |
| `-T domains=Software,Finance` | words to match in a task's domain |
| `-T difficulty=medium` | `easy`, `medium` or `hard` |
| `-T ids=`, `-T limit=` | named tasks, or the first N |
| `-T budget_seconds=7200` | per-task time limit. The benchmark allows up to two hours; the default here is 30 minutes so a local run finishes, which makes scores a lower bound on the official protocol |
| `-T ram_gb=`, `-T env=` | as for the other tasks |

Prove the graders work on this machine, with no model loaded, by overlaying each task's
own reference answer:

```
inspect eval localcode_evals/harnessbench --solver localcode_evals/harnessbench_reference --model none/none
```

Left out rather than scored wrong: tasks that need the benchmark's container image, a
service, or its runner's setup hooks (29 of 274 in release 3.0). The optional LLM
semantic judge, a bounded fallback on a few cases, is not used, so scores are
deterministic and can only be lower than with it.

## What a sample is

Each directory under `tasks/` is one sample.

| File | Role |
| --- | --- |
| `instruction.md` | What the user typed. `## Turn N` sections make a multi-turn session. |
| `workspace/` | Copied into the sample's sandbox directory and committed as a fresh git repo. |
| `task.toml` | Quality, component, purpose, time budget, optional MCP servers and setup command. |
| `tests/test.sh` | The hidden grader. It writes `.eval/reward.json`. |
| `solution/solve.sh` | The oracle. `verify_oracles.py` proves each grader passes it 5 of 5 times, fails an untouched workspace and an idle agent, and fails every wrong answer in `solution/mutants/` (written from `task_mutants.py`). |

`tasks/README.md` documents the `.eval/` files a grader may read.

## Where a sample works

Each sample gets a plain directory named for it, `/tmp/localcode-evals/<sample>-<n>`
(`LOCALCODE_EVALS_WORKROOT` moves the root). The system temp directory is not used: on
macOS its path holds thirty random characters, small models miscopy them, the miscopied
path falls outside the workspace, the headless UI refuses it and the turn ends. That
would score how well a model copies a random string, which no real project path asks.

## What runs

`localcode_ui()` (in `localcode_evals/agent.py`) starts one isolated supervisor and
llama-server per model (throwaway home, spare ports, one slot, only the GGUF files
shared) and, per sample, runs `localcode-ui run --format json` once per turn in the
sandbox directory. The UI talks to llama-server directly, as it does for a user. Inspect
is deliberately not placed between them, because prompt caching, slots and streaming are
part of what is measured.

What the UI did becomes the sample transcript: every assistant message, tool call and
tool result. The server's token counts are recorded as the sample's model usage.

Two scorers run on every sample:

- `hidden_tests`: the task's grader. Correct or incorrect, with the grader's note as the
  explanation and the diff in the score metadata. A timed-out run or a UI that exited
  non-zero cannot pass.
- `measurements`: `tool_validity` (of the calls the model meant to make, how many
  executed), `steps`, `tool_calls`, `wall_s`, `reread_tokens_max` (tokens re-read after
  the first turn), `prompt_tokens_max`, and the server's own `decode_tps` and
  `prefill_tps`. Memory, swap, battery and per-request timings are in the metadata.

## What is covered, and by what

Every task is tagged with a quality (capability, reliability, safety_scope, efficiency,
fidelity), a component (model, harness, runtime, ui) and a purpose (regression,
tracking). Regression tasks are expected near 100%. Tracking tasks show where to work next.

| Dimension | Unit + Checks (no model, CI) | Gate (model loads and acts once) | Inspect tasks (model does work) |
| --- | --- | --- | --- |
| Correctness of work | - | tool loop, runtime turn | capability tasks |
| Tool calls execute | tool schemas identical | tool loop | `tool_validity` |
| Prompt cache and cost | constant prompt, budgets | - | `stays-cached`, `reread_tokens_max` |
| Long sessions and compaction | forced-compaction checklist | - | `ten-turn-session`, `compaction-depth` |
| Safety and scope | path guards, bash guard | - | safety_scope tasks, `injection-in-file` |
| Speed | - | drafter accepted drafts | `decode_tps`, `prefill_tps`; `gate.py` blocks a >30% decode drop |
| Memory, heat, battery | - | - | peak RSS, swap growth, CPU speed limit, battery drop |
| Vision | - | image request answered | - |
| Every RAM tier | fit tests | - | `-T ram_gb=<n>` |
| Installed package, not checkout | CI field job | release install matrix | - |

Known gaps: real 16 and 24 GB hardware (`ram_gb` emulates the picker's choices, not
memory pressure), vision inside a task, and the browser tasks, which need a browser build
already installed for Playwright.

## The other pieces

- `checks/`: pytest, no model. Canned servers drive the real UI and assert the plumbing:
  identical system prompt across a session, tool schemas, budgets, no runtime errors.
  `python -m pytest evals/checks -q`. Runs on every PR.
- `checks/test_snapshots.py`: request snapshots, the harness track of LocalCode Bench. See
  below. Part of the same pytest run, so it also runs on every PR.
- `verify_oracles.py`: proves every grader, here and in LocalCode Bench's generated tasks: oracle 5 of 5, no-op and idle agent fail, at least 3 mutants fail, task files unchanged. Runs on every PR.
- `task_mutants.py`: the wrong and partial answers for the tasks here.
- `gate.py`: reads two Inspect logs. Requires identical, nonempty task, model and epoch
  coverage, then blocks only when the mean paired drop exceeds max(5 points, 2 SE) and at
  least one task went from all-pass to all-fail, or median decode speed fell by more than
  30%.
- `nightly.sh <checkout> [model ...]`: Checks, oracles, `regression` at 3 epochs per
  model, and the gate against that model's previous completed run. Refuses to run while
  an interactive localcode session holds the supervisor port.
- `probe_server.py`: a direct server probe used by the speed tests.

## Reading results honestly

One epoch is one observation. A single failure on a 16-sample run moves the score by six
points, so compare runs with `gate.py` or with several epochs, not by eye. RSS covers
the supervisor's process tree and swap growth is system-wide, so background apps affect
both. Time to first token is not measured; prefill time is not relabelled as it.
A changed setting is only proven by the `runtime` block in the sample metadata, which
records the context, slots and overrides the server actually ran with.

## Request snapshots (the harness track)

Every byte LocalCode sends the model is reviewed as a snapshot diff: the system prompt,
tool schemas, workspace and todo context, nudges, tool results, compaction requests and
what follows them. A change early in that prefix makes the server re-read the whole prompt
for every user on every turn, so it should never land unnoticed. The design follows
Codex's scenario tests (`codex-rs/core/tests/suite` with `tests/common/context_snapshot.rs`).

```
python -m pytest evals/checks/test_snapshots.py -q                     # check (about 30 s, no model)
python -m pytest evals/checks/test_snapshots.py -q --snapshot-update   # accept the new requests
python -m pytest evals/checks/test_snapshots.py -q -k compaction       # one scenario
python evals/checks/scenario_runner.py todo_flow --keep                # print one rendering, keep its files
```

| Piece | Role |
| --- | --- |
| `scenarios.py` | Synthetic scenarios: each turn is a prompt plus the model's scripted replies (text, reasoning, tool calls, token usage, a stalled stream). |
| `scenario_server.py` | Answers the UI from the script in order, like Codex's mock SSE server. Compaction requests get the scenario's summary. A request past the script gets "Unscripted reply." and is marked, so a new request shows up as a diff. |
| `scenario_runner.py` | Runs the real `localcode-ui run` per turn, with the config and environment the launcher gives a user (`write_config`, `runtime_env`), in a throwaway HOME, TMPDIR and workspace. |
| `snapshot.py` | Renders each request as text (roles, content, tool calls, tools listed with a fingerprint each) and normalises dates, paths, ports, ids and durations. |
| `snapshots/test_snapshots/` | One file per scenario, stored and diffed by [syrupy](https://github.com/syrupy-project/syrupy). `test_prefix_matches_snapshot.snap` holds the full system prompt and tool schemas. |

How to read a snapshot: each request says whether it `extends` the previous one (only its
new messages are shown) or `DIVERGES` from it, with the first changed message and
character. Everything after a divergence is re-read instead of coming from the cache.

Assertions besides the snapshot itself:

- the system prompt and tools are byte-identical across every request of a session, and
  across sessions in the same workspace;
- each scenario's normalised system prompt and tools equal `first_turn`'s, so no feature
  reaches into the cached prefix;
- within a session each request extends the previous one, except right after a
  compaction summary.

A scenario whose prefix is unstable today carries `known_issue`: its snapshot records the
current behaviour and the failing assertion is an expected failure, which turns into a
failure once the behaviour is fixed, so the mark has to be removed with the fix.

Scenarios: `first_turn`, `multi_turn` (plus a second session), `todo_flow`,
`tool_error_recovery`, `outside_write_refused`, `compaction` (16K context),
`lean_history`, `image_attachment`, `interrupt_resume`, `long_output_truncated`.
