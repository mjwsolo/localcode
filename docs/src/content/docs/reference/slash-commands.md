---
title: Slash Commands
description: Commands and keys available inside the localcode interface.
---

Type `/` in the prompt to open the command palette. Text that starts with `/` is only a command if the first word is a known command. A path like `/opt/project` is sent to the model as a normal message.

| Command | What it does |
| --- | --- |
| `/bench` | Measure the loaded model's speed, and see past results |
| `/cd` | Move this chat to another folder |
| `/connect` | How other apps can use LocalCode: the model's local address and LocalCode as a command or MCP server, each with a copy action |
| `/compact` | Summarise the chat so far to free context |
| `/exit` | Quit LocalCode |
| `/export` | Export the chat as Markdown or JSON |
| `/mcps` | MCP servers: switch them on or off, import from Claude Code, Codex or Cursor |
| `/models` | Switch or download a model |
| `/new` | Start a new chat |
| `/permissions` | Ask or Auto accept |
| `/plugins` | Optional features you install, such as computer use |
| `/rename` | Rename the chat (`/rename My title`, or empty to name it from the chat) |
| `/resume` | Switch to another chat |
| `/server` | The model server: status, speed, start or stop, API address and port |
| `/settings` | Settings, including the shell sandbox, Project context (LOCALCODE.md), a support report and Experimental features |
| `/skills` | Skills: switch them on or off, import from other agents. Use one by typing `@` and its name |
| `/thinking` | How long the model thinks before answering: a slider from off to its highest level |
| `/remote` | Control LocalCode from your iPhone. [Experimental](/localcode/reference/experimental/): shown once Experimental features is on in `/settings`. See [Control it from your iPhone](/localcode/guides/iphone/) |

## Shell commands

Start a line with `!` to run a shell command yourself, for example `!git status`. The output appears in the session and the model is not involved.

## Keys

The leader key is `ctrl+x`. Press it, then a second key. For example `ctrl+x` then `v` starts voice input, `ctrl+x` then `u` undoes the last message, and `ctrl+x` then `b` shows or hides the sidebar.

Hold **Space** to dictate. The words appear in the prompt as you say them, after whatever was already there, and the last few can change as more is heard. Release to finish. The first use asks for consent and lists what it needs to download: a recorder runtime of about 60 MB and a speech model of about 514 MB. It uses the Mac's default microphone.

Dictation runs on this Mac and shares the GPU with the coding model, so it gives way to it: while the model is reading or writing an answer nothing is transcribed, and the text arrives when the model finishes or when you release. Otherwise it re-transcribes only the phrase you are still speaking, about once a second.

## Notes

- Image support downloads with a vision model. For a model you downloaded without it, pasting or attaching an image offers to add it, with its size, before anything downloads.
- `/thinking` offers the loaded model's own levels. Left and right move the slider, Enter saves the level for every chat. A model that only turns thinking on or off shows those two. A model that always thinks has no off and uses its low level when you turn thinking off. Every other model starts with thinking off.
- `/models` opens the list described in [Models](/localcode/start-here/choose-a-model).
