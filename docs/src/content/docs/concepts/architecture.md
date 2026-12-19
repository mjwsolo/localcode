---
title: Architecture
description: The pieces localcode is made of, from the launcher down to the inference server.
---

## The stack

`localcode` is a small Python launcher. It starts three things, all on `127.0.0.1`:

<div style="display:flex;flex-direction:column;align-items:center;gap:0.55rem;margin:1.75rem 0;font-family:var(--lc-font-code, ui-monospace, monospace);font-size:0.82rem;line-height:1.35;">
  <div style="display:flex;flex-wrap:wrap;justify-content:center;align-items:center;gap:0.5rem;">
    <span style="border:1px solid var(--lc-accent);border-radius:var(--lc-radius,4px);padding:0.5rem 0.85rem;background:color-mix(in srgb, var(--lc-accent) 9%, transparent);white-space:nowrap;">Launcher</span>
    <span style="color:var(--lc-accent);font-weight:700;">&rarr;</span>
    <span style="border:1px solid var(--lc-accent);border-radius:var(--lc-radius,4px);padding:0.5rem 0.85rem;background:color-mix(in srgb, var(--lc-accent) 9%, transparent);white-space:nowrap;">Supervisor + llama-server</span>
    <span style="color:var(--lc-accent);font-weight:700;">&rarr;</span>
    <span style="border:1px solid var(--lc-accent);border-radius:var(--lc-radius,4px);padding:0.5rem 0.85rem;background:color-mix(in srgb, var(--lc-accent) 9%, transparent);">Runtime + plugin</span>
  </div>
  <span style="color:var(--lc-accent);font-size:1.25rem;line-height:1;">&darr;</span>
  <div style="border:1px solid var(--lc-accent);border-radius:var(--lc-radius,4px);padding:0.5rem 0.9rem;text-align:center;background:color-mix(in srgb, var(--lc-accent) 9%, transparent);">Tools (read / edit / bash / grep / websearch / MCP)</div>
  <span style="color:var(--lc-accent);font-size:1.25rem;line-height:1;">&darr;</span>
  <div style="border:1px solid var(--lc-accent);border-radius:var(--lc-radius,4px);padding:0.5rem 0.9rem;text-align:center;background:color-mix(in srgb, var(--lc-accent) 9%, transparent);"><code style="background:none;padding:0;">http://127.0.0.1:PORT/v1</code><br /><span style="opacity:0.72;font-size:0.85em;">llama-server, llama.cpp fork + TurboQuant KV compression</span></div>
  <span style="color:var(--lc-accent);font-size:1.25rem;line-height:1;">&darr;</span>
  <div style="border:1px solid var(--lc-accent);border-radius:var(--lc-radius,4px);padding:0.5rem 0.9rem;text-align:center;background:color-mix(in srgb, var(--lc-accent) 9%, transparent);">GGUF weights on disk</div>
</div>

1. **Launcher** - `localcode` picks free ports, starts the supervisor, writes a per-session config in the run directory, and runs the interface binary in your project. It writes nothing into the project. See [Configuration](/localcode/reference/configuration).
2. **Supervisor** - a Python process that owns `llama-server`. The model server listens on `127.0.0.1:8123` or the next free port. The supervisor serves the model picker and status API on a control port from `8323`. It downloads a version when you pick one, reloads the server on the same port when you switch models, and shuts the server down when you exit.
3. **Runtime + plugin** - the interface, `localcode-ui`, is a fork of opencode branded localcode. Every cloud feature is removed. It talks only to `http://127.0.0.1:PORT/v1`. The config loads localcode's discipline plugin from the package.
4. **Tools** - file reading and editing, glob and grep, shell commands, todo list, web search and fetch, and any MCP servers you configure.

One model server runs per user. Opening `localcode` in another terminal starts a separate interface session attached to that server. Close either window without ending the other session; use `/models` to switch the shared model.

## The discipline plugin

Small local models finish a task when the loop makes them. The plugin adds localcode's completion discipline to the runtime:

- **Orient from a snapshot** - the first message of a session carries a snapshot of the project's layout, and later messages report files that changed outside the session, so the model does not spend steps listing directories.
- **Plan first** - for work of three or more steps the model lays out the steps in the todo list before editing, and marks each one done as its last edit lands.
- **Keep going** - a turn does not end while todo items are still open.
- **Prove it** - after edits, the plugin runs the project's own typecheck and tests and feeds failures back to the model.
- **Audit stubs** - placeholder code and `TODO` bodies are flagged before the task counts as done.
- **No foreground servers** - a command that would block the session, such as a dev server, is refused with a hint to run it in the background.
- **Stop cleanly** - when the model only repeats itself across rounds, the plugin asks it to wrap up; if that does not help it refuses further tool calls with the reason, so the model reports what it has and the turn ends. A task that keeps covering new ground is never stopped.

## Built specifically for small models

localcode is designed to enable agentic coding with local models on consumer hardware. The prompts, the loop, and the model server are tuned for small quantised models rather than a frontier model:

- **RAM-aware context** - the launcher budgets the selected weights and KV caches against the machine’s RAM. Optional TurboQuant cache formats reduce storage; context still depends on the model and version. See [Unified Memory](/localcode/concepts/unified-memory).
- **Fast multi-turn** - the server keeps the prompt prefix between turns, so the next turn does not re-read it.
- **Speculative drafters and precompiled kernels** - vendor drafters speed up decoding, and the server's Metal kernels ship precompiled so it starts quickly. See [Models](/localcode/start-here/choose-a-model).
- **Compact tool definitions** - the runtime shortens built-in tool descriptions and large MCP schemas before sending them to the model. This leaves more room for the task and project context, especially on a 16 GB Mac.
- **Thinking is off by default** - small models finish faster and follow tool calls better without it. Models that always think use their low level.
- **Tolerant edits** - an edit still applies when the model writes a different number of blank lines between lines than the file has, as long as the match is unique.
- **Vision with the model** - the image projector for a vision-capable model downloads with it, and the size you agree to includes it. Nothing is fetched until you ask.

## Everything is loopback

The launcher, supervisor, model server, and interface all bind to `127.0.0.1`. The one exception is `/remote` and `localcode serve`, which also listen on your Tailscale address while they are on (see [Serve a Mac](/localcode/guides/serve)). There is no telemetry, no update check, and no account. The network is used only for downloads you request in the picker or for voice, and for the web tools and MCP servers when the model calls them. See [Network Boundary](/localcode/concepts/network-boundary).
