---
title: LocalCode as an MCP server
description: Let Claude Code, Codex and other MCP apps run tasks on your local model and control LocalCode.
---

Other apps can use LocalCode through its own MCP server. Nothing listens on the network: the app starts
`localcode mcp serve` as a child process on your Mac.

## Install

Install LocalCode first ([Install](/localcode/start-here/first-change)), then add it to your app:

```bash
claude mcp add localcode -- localcode mcp serve   # Claude Code
codex mcp add localcode -- localcode mcp serve    # Codex
```

Other MCP clients take the same command in their config:

```json
{ "mcpServers": { "localcode": { "command": "localcode", "args": ["mcp", "serve"] } } }
```

In LocalCode, `/connect` copies any of these.

## Tools

| Tool | What it does |
| --- | --- |
| `localcode_task` | Runs a coding task in a folder with the LocalCode agent and your local model |
| `ask_local_model` | Asks the loaded model a question. Needs LocalCode open |
| `localcode_control` | Changes LocalCode itself |

The app you connect stays in charge. LocalCode tells it what it is, what it can do and which model is
loaded, and the app's own model decides what to hand over. You can also say "use localcode for this".
Tasks run one at a time.

A task's result has the answer, the model that gave it, and what the work did: files changed, commands run,
pages opened and steps that failed. If a task fails or is stopped, what it wrote until then comes back too.
Each result also has a task id. The app can send it back to go on in the same chat, which remembers the
earlier work. Apps that show progress see the current step, whether LocalCode waits for your approval, and
how much of the context is used.

Notes that every task in a project should follow, such as build commands, go in a `LOCALCODE.md` in its folder.

Ask for the status to see how much memory each downloaded model takes on your Mac, and the measured speed
of the loaded one.

## What it can control

Ask in plain words, for example "use localcode to turn off my Outlook MCP", "switch localcode to Qwen" or
"download AtomicChat's Qwen 4 at IQ2_XXS and run it". The same requests work in LocalCode's own chat.

| | LocalCode open | LocalCode closed |
| --- | --- | --- |
| MCP servers: on, off, add, remove | Yes | Yes |
| Skills: on, off | Yes | Yes |
| Thinking level | Now, and saved | Saved for next time |
| Permissions: ask or auto | Yes | Yes |
| Model: load a downloaded one | Loads when the current reply ends | Opens LocalCode with it |
| Models: search the catalog and Hugging Face, list sizes with what fits this Mac | Yes | No |
| Models: download a size and load it, stop a download | Yes, after you agree to the size | No |
| Models: delete a downloaded one (not the loaded one) | Yes, after you agree to the space it frees | No |
| Image support for the loaded model | Yes, after you agree to the size | No |
| Experimental features: on, off | Yes | Yes |
| Diagnose: the support report's text (doctor, settings, log tail, personal details removed) | Yes | No |
| Update LocalCode | Yes, after you agree; restart to use it | No |
| Open a menu | Yes | No |

Nothing downloads or is deleted until you agree to the size it shows. Starting a new chat, undo, exit and restart stay
yours to type; everything else in the menus can be opened for you to choose.

## You stay in control

A task sent while LocalCode is open runs as a chat in its window: you see it work, answer its permission
questions there, and can stop it with Esc. If a reply is already running, it starts in a new chat that you open with `/resume`. With no
window open, the task runs by itself, and steps that need a permission are refused.

Adding, removing, downloading, updating or turning something on, and auto-accepting permissions, asks you first, in the app you
are using: Claude Code and Codex show the question with Accept and Decline. For an app that cannot show
it, LocalCode asks in its open window, or in a macOS dialog while it is closed. Adding a server shows its full command. The
shell sandbox cannot be changed this way, only in its menu.
