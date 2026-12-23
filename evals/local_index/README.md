# The Local AI Intelligence Index, with LocalCode as the agent

LocalCode's main benchmark, and its release eval. Hugging Face's OpenEvals team publishes the
[index](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) for the exact GGUF files people run on
their own machines. It is the mean of two halves:

| Half | What it is |
| --- | --- |
| Terminal-Bench 2.1 | 88 jobs in a Linux terminal: builds, data, security, science |
| DeepSWE | 113 features and fixes in real repositories; OpenEvals' fixed 40 stand for all of them, 39 of which can be solved offline |

[Harbor](https://github.com/harbor-framework/harbor) runs every task in its own container and grades it with the
task's own tests. This directory only picks the tasks, starts LocalCode's model server on the Mac, puts LocalCode
in the container, and turns Harbor's results into a score. Nothing leaves the machine except what a task itself
downloads.

## Run it

```sh
pip install -e "evals[index]"                                  # Python 3.12 or newer; also start Docker
hf auth login                                                  # DeepSWE is gated: accept its terms on its page first
python evals/local_index/index.py fetch --set standard
scripts/build_ui_binary.sh --linux /tmp/localcode-linux        # LocalCode's UI for the containers
python evals/local_index/index.py run --set standard --model <gguf name> --ui-linux /tmp/localcode-linux --out runs/<name>
python evals/local_index/index.py compare runs/<before> runs/<after>
```

`--only terminal-bench` runs one half, `--tasks a,b` named tasks. The same command continues an interrupted run.
Images a task pulled are removed after it.

| Set | Tasks | For |
| --- | --- | --- |
| `release` | 12 + 12 | every release: `scripts/release_eval.sh` |
| `standard` | 82 + 39 | a new model, quant or engine |

`results/` holds the last release's result for each model. `scripts/release_eval.sh --model <name> --record`
makes the first one.

## How it differs from the leaderboard

Do not put a score from here beside a published one without saying so:

- the agent is LocalCode, the leaderboard's is Pi: that difference is what this measures;
- LocalCode answers without hidden thinking unless the user turns it on;
- the context is what LocalCode gives this Mac, and the Mac's speed counts against the time limits
  (2.5 times the tasks' own, as the leaderboard);
- the x86 images run under emulation. `reference_fails` in `index.toml` names the tasks whose own reference solution
  fails here, so no agent is blamed for them.

One attempt a task is noisy. The intervals printed are 95%, and `compare` blocks only on a drop that chance does
not explain. A run that opened the benchmark's own sources fails that task.
