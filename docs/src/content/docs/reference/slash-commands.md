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
| `/compact` | Summarise the chat so far to free context, or choose when that happens by itself: `/compact off`, `/compact auto`, `/compact 120k` or `/compact status` |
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

## When chats are summarised

A long chat is summarised by itself so the model does not run out of context. `/compact` with an argument chooses when:

| Command | What it does |
| --- | --- |
| `/compact auto` | LocalCode chooses: when the context is nearly full. This is the default |
| `/compact 120k` | At that many tokens. From 40,000 up to the room the loaded model has |
| `/compact off` | Never by itself. A chat that fills the context stops with a message; `/compact` still summarises it |
| `/compact status` | Say what is set and how long this chat is |

The choice is for every chat. It applies within a few seconds, without loading the model again, and stays after a restart. A model with less room than the size you chose summarises when its own context is nearly full. The size only decides when: the summary itself still reads as much of the chat as the model has room for.

You can also make the choice on the home screen or in an empty chat, on the Mac and on the phone.

With `/compact off`, nobody else summarises for you either:

- `/goal` pauses when the chat is too long for its review. Run `/compact`, then `/goal resume`.
- A task from `localcode run` or another app that fills the context fails and says so. Give it a smaller task, or turn summaries on again with `/compact auto` in LocalCode.

## Keys

The leader key is `ctrl+x`. Press it, then a second key. For example `ctrl+x` then `v` starts voice input, `ctrl+x` then `u` undoes the last message, and `ctrl+x` then `b` shows or hides the sidebar.

Hold **Space** to dictate. The words appear in the prompt as you say them, after whatever was already there, and the last few can change as more is heard. Release to finish. The first use asks for consent and lists what it needs to download: a recorder runtime of about 60 MB and a speech model of about 514 MB. It uses the Mac's default microphone.

Dictation runs on this Mac and shares the GPU with the coding model, so it gives way to it: while the model is reading or writing an answer nothing is transcribed, and the text arrives when the model finishes or when you release. Otherwise it re-transcribes only the phrase you are still speaking, about once a second.

## Notes

- Image support downloads with a vision model. For a model you downloaded without it, pasting or attaching an image offers to add it, with its size, before anything downloads.
- `/thinking` offers the loaded model's own levels. Left and right move the slider, Enter saves the level for every chat. A model that only turns thinking on or off shows those two. A model that always thinks has no off and uses its low level when you turn thinking off. Every other model starts with thinking off.
- `/models` opens the list described in [Models](/localcode/start-here/choose-a-model).
