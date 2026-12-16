---
title: CLI
description: Every flag localcode accepts.
---

```text
localcode [DIR] [--model TAG] [--resume SESSION_ID]
localcode --version
localcode api [--json] [--show-key] [--port PORT|auto]
localcode doctor
localcode mcp add|list|auth|debug|import|remove
```

Run `localcode` by itself to open the interface. Setup, the model picker, and sessions all live inside it. There is no `localcode setup` subcommand.

## Options

| Flag | Description |
| --- | --- |
| `DIR` | Project directory. The default is the current directory |
| `--model TAG` | Start with an already-downloaded model alias, or a full path to a `.gguf` file, instead of the picker |
| `--trust-project` | Enable reviewed project configuration, plugins and MCP startup commands for this launch |
| `--resume SESSION_ID` | Resume that session. If no directory is given, LocalCode opens the project saved with the session. Use `--resume last` for the latest session in the current project |
| `--context minimal\|full` | Minimal context is the default. `full` also sends project instructions, skills and complete tool history |
| `--version` | Print the version and exit |

A second `localcode` opens another interface session attached to the running model server. The windows share that model; closing the second window leaves the first session running. Use `/models` to switch the shared model.

`localcode api` reports the running model's loopback endpoint. The API key is only printed with `--show-key`; see [Local API](/localcode/guides/local-api).

`localcode doctor` diagnoses the installation: the selected context mode, detected model files, model processes and the running service state, without printing API keys or prompts.

`localcode mcp add|list|auth|debug` manages MCP servers; see [MCP](/localcode/guides/mcp).


## Support report

`localcode doctor --report` (or Settings, Create a support report) saves a plain-text file to your Desktop for the LocalCode team: the `localcode doctor` report, LocalCode's settings switches, MCP servers and skills by name, and the most recent model server and LocalCode logs. It has no chats, prompts, files or code; keys and tokens, your home folder, your Mac's name, IP addresses and email addresses are removed. Nothing is sent: read it, then attach it to an issue or send it yourself.

## Watch a log after quitting LocalCode

```sh
localcode monitor start build.log --until "Build complete" --timeout 7200
localcode monitor list
localcode monitor stop <id>
```

The monitor watches new text appended to the open file and requests a macOS notification on a match. It keeps running after the terminal closes. It does not run a model, follow replacement files or survive logout or restart. The default timeout is one hour.
