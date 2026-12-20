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
Every localcode process binds to `127.0.0.1`, with one exception: `/remote` and `localcode serve` also listen on your Tailscale address while they are on, so your own paired devices can reach this Mac. See [Control it from your iPhone](/localcode/guides/iphone) and [Serve a Mac](/localcode/guides/serve).
Loopback alone is not a boundary, since a web page can send requests to a local port. So each session also has two random secrets: the model service refuses any request without the session token, and the model server refuses any request without the session key. Both are generated at launch and kept owner-only on disk.

## Where localcode uses the network

| # | What | Where it goes | When |
| --- | --- | --- | --- |
| 1 | **Model download** | `huggingface.co` | Only when you press Enter on a row under Available to download in `/models`. The size is shown first |
| 1a | **Drafter** | Hugging Face | With a model that has one. The size shown before you download includes it. Nothing is fetched later unless you agree |
| 2 | **Version listing** | Hugging Face repo API | When you open a model in `/models`, to list the versions its repo ships |
| 3 | **Image projector** | `huggingface.co` | With a vision model's download, included in the size you agree to, or when you paste an image into a model downloaded without it and confirm the size |
| 4 | **Voice** | The recorder runtime (about 60 MB) and speech model (about 514 MB) | The first time you use voice input, after a consent screen that lists both |
| 5 | **`websearch` tool** | The service you chose at the first search: Exa, then Parallel, then DuckDuckGo (recommended), or DuckDuckGo only. No account or key | Whenever the model calls it. Only the search words are sent |
| 6 | **`webfetch` tool** | The URL named in the call | Whenever the model calls it. Page text is capped at 20,000 characters |
| 7 | **MCP servers** | Wherever you pointed them | Whenever the model calls one of their tools |
| 8 | **Shell commands** | Wherever the command goes | Whenever a `bash` call runs; commands inside the project do not prompt |

LocalCode asks how to search the web the first time the model wants to, and sends nothing before you answer:

- **Recommended**: searches go to Exa, a search company. It returns the parts of each page that matter, so a
  question usually takes one search. When Exa's free daily allowance is used up, searches go to Parallel, and then
  to DuckDuckGo.
- **DuckDuckGo only**: short results, so the model opens more pages itself. DuckDuckGo stops answering a connection
  that searches a lot; LocalCode then says so instead of reporting no results.
- **No web search**.

Change it any time with **Web search** in `/settings`. The model writes the search words, so they can contain
something from your chat or files. `localcode run`, and any chat where nobody answers the question within a minute,
search with DuckDuckGo only.

The web tools, MCP tools and shell commands all run without a permission prompt;
see [Permissions](/localcode/start-here/permissions).
