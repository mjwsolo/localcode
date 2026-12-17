---
title: Network Boundary
description: The network paths localcode can use, what triggers them, and what stays on your Mac.
---

**Inference runs on your Mac. It needs no API key, model provider, or account.**
The table below includes automatic downloads for installed models.

## What stays on your Mac

- **Inference.** The interface sends chat completions to `http://127.0.0.1:PORT/v1`,
  a `llama-server` process started by localcode from the binary included in
  the wheel. The provider is fixed to that server; there is no setting that
  points inference elsewhere.
- **Your files, prompts and edits.** The agent reads and writes your working
  tree directly.
- **Sessions and logs.** Sessions live in one SQLite file,
  `~/.local/share/localcode-agent/opencode.db`. Server and supervisor logs
  live in the run directory beside it. Nothing is uploaded. See
  [where state lives](/localcode/reference/configuration#where-state-lives).

There is no analytics endpoint, usage reporting, update check, or account.
Every localcode process binds to `127.0.0.1`.
Loopback alone is not a boundary, since a web page can send requests to a local port. So each session also has two random secrets: the model service refuses any request without the session token, and the model server refuses any request without the session key. Both are generated at launch and kept owner-only on disk.

## Where localcode uses the network

| # | What | Where it goes | When |
| --- | --- | --- | --- |
| 1 | **Model download** | `huggingface.co` | Only when you press Enter on a `Download` row in the picker. The size is shown first |
| 1a | **Draft model** | Hugging Face | With a supported model download. When a previously verified model loads without a drafter, LocalCode can fetch a missing one in the background if memory and storage allow. Hugging Face sees the requested file and your IP address. Set `HF_HUB_OFFLINE=1` to skip this background check. |
| 2 | **Quant listing** | Hugging Face repo API | When you open a model in the picker, to list the quants its repo ships |
| 3 | **Image projector** | `huggingface.co` | With a vision model's download, included in the size you agree to, or when you paste an image into a model downloaded without it and confirm the size |
| 4 | **Voice** | The recorder runtime (about 60 MB) and speech model (about 514 MB) | The first time you use voice input, after a consent screen that lists both |
| 5 | **`websearch` tool** | DuckDuckGo, with no account or key | Whenever the model calls it |
| 6 | **`webfetch` tool** | The URL named in the call | Whenever the model calls it. Page text is capped at 20,000 characters |
| 7 | **MCP servers** | Wherever you pointed them | Whenever the model calls one of their tools |
| 8 | **Shell commands** | Wherever the command goes | Whenever a `bash` call runs; commands inside the project do not prompt |

Web search works out of the box with a keyless DuckDuckGo backend.

The web tools, MCP tools and shell commands all run without a permission prompt;
see [Permissions](/localcode/start-here/permissions).
