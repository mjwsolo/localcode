---
title: Install
description: Install localcode, open a repo, pick a model, make one change.
---

```sh
uv tool install localcode
```

Upgrade later with `uv tool upgrade localcode`. (`uv pip install -U localcode` does not upgrade a `uv tool` install. If you installed with pip, use `pip install -U localcode`.) After an upgrade, close any open LocalCode windows before launching again.

| | |
| --- | --- |
| Machine | Mac with Apple Silicon |
| macOS | 13 or newer |
| Unified memory | At least 16 GB |
| Python | 3.10 or newer |
| Disk | Space for one model - the smallest recommended GGUF is about 7.4 GB |

The wheel is built for `macosx_13_0_arm64` and ships two binaries, with the model server's GPU kernels precompiled so the first start is quick: `llama-server` for inference and `localcode-ui` for the interface. Nothing else needs to be installed.

Older Macs are not supported. If launch fails with a `dyld` "Library not loaded" error, the Mac is below the minimum macOS. See [Error Codes](/localcode/reference/error-codes).

## Open your repo

```sh
cd ~/work/some-project
localcode
```

Choose a project with a runnable test suite. localcode uses your repo's own checks as proof.

`localcode` opens the prompt. The first time, no model is loaded yet.

## Choose a model

With no model loaded, the model picker opens when you send your first message, or when you type `/models`. The first level lists the models already **On this Mac**, then the ones **Available to download**, with a star on the best fit for your Mac's unified memory. Models that can read images carry an **images** tag. Press Enter on a model to see every quant its Hugging Face repo ships, with its size and the memory left free once it is loaded. Enter on a quant under **Available to download** starts the download and shows a live percentage. Nothing downloads until you choose it and see its size.

![The localcode model picker: the model list and the quant options for one model](/localcode/demo/step-2-choose-model.gif?v=865d9449)

When the download finishes, the included `llama-server` loads the model on a localhost port and the interface connects to it. Type `/models` at any time to open the picker again. Esc goes back one level.

Learn more in [Models](/localcode/start-here/choose-a-model).

## Start building

Enter your request in the prompt. Include the file name and the check to run.

![Entering a goal in the localcode prompt and pressing Enter](/localcode/demo/step-3-ask.gif?v=31fe8f7e)

```text
> Implement the retry decorator in retry.py so test_retry.py passes.
  Then run: python3 -m pytest -q
```

## Watch it verify

The model reads the stub and test. It writes the code, runs `python3 -m pytest -q`, and reports what it checked. Depending on your permissions settings, the first file edit and shell command may ask for approval. See [Permissions](/localcode/start-here/permissions).

![localcode reading files, editing them, and then showing 1 passed in pytest](/localcode/demo/step-4-verify.gif?v=f2261661)

<small>These clips show the current interface replaying a scripted turn, so they
stay short. With a real model the steps are the same; how long they take depends
on the model and your Mac. The scratch project's test fails before the turn and
passes after it.</small>

## Keep working toward a goal

Try `/goal Fix the failing tests and rerun the suite`. After each turn, the
local model reviews the evidence and can continue working. Your usual permissions
still apply. Keep LocalCode open while it works.

Use `/goal` to check progress, `/goal edit` to revise the objective, or
`/goal pause` and `/goal resume` to control it. Pausing prevents another round.
Press Esc to interrupt the current turn. Use `/goal clear` to remove the goal.

## Key commands

| Command | What it does |
| --- | --- |
| `/models` | Opens the model picker to download or switch models |
| `/server` | Shows the model server's status, speed and local API address, and lets you stop or start it |
| `/thinking` | How long the model thinks before answering |
| `/settings` | Settings, including Permissions (auto-approve) and Project context |
| `/new` | Starts a new chat |
| `/resume` | Switches to an earlier chat |
| `/bench` | Measures the loaded model's speed on your Mac |
| `/exit` | Quits |

`ctrl+x` then `u` undoes the last message. Type `/` to open the command menu. Start a line with `!` to run a shell command yourself. See the full list: [Slash Commands](/localcode/reference/slash-commands).

## Next

- [Models](/localcode/start-here/choose-a-model) - find the best model that fits on your Mac.
- [Network Boundary](/localcode/concepts/network-boundary) - learn what leaves your machine and when.
