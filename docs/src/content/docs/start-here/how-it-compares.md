---
title: How LocalCode compares
description: LocalCode next to opencode or pi with your own model server, and next to cloud agents like Claude Code and Codex, with when each one is the better choice.
---

LocalCode is a coding agent and a model server in one install. It is built on
[opencode](https://github.com/anomalyco/opencode) and [llama.cpp](https://github.com/ggml-org/llama.cpp),
runs open models on Apple Silicon Macs, and is open source (Apache 2.0).

## At a glance

| | LocalCode | An agent plus your own model server | A cloud coding agent |
| --- | --- | --- | --- |
| Where the model runs | Your Mac | Your machine | The provider's servers |
| Account or API key | None | None for a local server | Usually needed |
| Setup | One install | Agent, server and model set up separately | One install |
| Choosing a model | `/models` shows what fits your Mac | You work out what fits | The provider's models |
| Works offline | Yes, once a model is downloaded | Yes, if every part does | No |
| Computers | Apple Silicon Macs | Most | Most |
| Hardest tasks | Limited by the model your Mac can run | The same limit | Usually stronger |

## Why not opencode or pi with llama.cpp, Ollama or oMLX?

That is a good setup, and if yours is already tuned you may gain little. LocalCode does the tuning for you:

- It works out which models and sizes fit your Mac's memory, and shows the download size first.
- It starts, stops and sizes the model server, including how much context fits.
- It sets each supported model up with its own settings, and with the model maker's drafter where there is one.
- It keeps the prompt stable between turns, so the model reads only what is new.
- Every supported model is loaded and tested before a release.

Choose the separate tools if you want to swap parts freely, run on Linux or Windows, or share one server
between many tools. LocalCode's model is also available to other apps through a
[local OpenAI-compatible API](/localcode/guides/local-api).

## Is it as good as Claude Code or Codex?

Not on the hardest work. The leading cloud models are ahead of anything that fits on a laptop. Local models
suit everyday edits, tests, fixes, explanations and small apps, and any code that should not leave your Mac.
You can also use both: LocalCode is an [MCP server](/localcode/guides/localcode-mcp), so Claude Code and Codex
can hand it work.

## Does my code leave my Mac?

Inference is local, with no analytics and no account. The network is used for model downloads, web search and
page reading, and MCP servers or commands that go online. Every path is listed in
[Network Boundary](/localcode/concepts/network-boundary), and web search can be turned off.

## What does it cost?

LocalCode and the models it lists are free to download. You pay for the electricity.

## Which Macs work?

Apple Silicon with macOS 13 or newer and at least 16 GB of memory. See
[Best local coding models by Mac memory](/localcode/guides/models-by-memory).

## Is it sandboxed?

Yes. Shell commands and file edits run inside Seatbelt, the sandbox built into macOS, and anything outside
your project asks first. See [Permissions](/localcode/start-here/permissions).
