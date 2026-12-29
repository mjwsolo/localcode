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

Ask for the status to see how much memory each downloaded model takes on your Mac, and how the loaded one
does: its measured writing and reading speed in tokens a second, how many replies that is based on, the last
reply's speed, and how many tokens the chat on screen uses of its limit. In LocalCode's own chat, just ask
"what's your tok/s?". Until the model has finished a reply long enough to time, it says that nothing is measured yet.

## What it can control

Ask in plain words, for example "use localcode to turn off my Outlook MCP" or "switch localcode to Qwen".
The same requests work in LocalCode's own chat.

| | LocalCode open | LocalCode closed |
| --- | --- | --- |
| MCP servers: on, off, add, remove | Yes | Yes |
| Skills: on, off | Yes | Yes |
| Thinking level | Now, and saved | Saved for next time |
| Permissions: ask or auto | Yes | Yes |
| Model | Loads when the current reply ends | Opens LocalCode with it |
| Open a menu | Yes | No |

It switches between downloaded models only and never starts a download.

## You stay in control

A task sent while LocalCode is open runs as a chat in its window: you see it work, answer its permission
questions there, and can stop it with Esc. If a reply is already running, it starts in a new chat that you open with `/resume`. With no
window open, the task runs by itself, and steps that need a permission are refused.

Adding, removing or turning something on, and auto-accepting permissions, asks you first, in the app you
are using: Claude Code and Codex show the question with Accept and Decline. For an app that cannot show
it, LocalCode asks in its open window, or in a macOS dialog while it is closed. Adding a server shows its full command. The
shell sandbox cannot be changed this way, only in its menu.
