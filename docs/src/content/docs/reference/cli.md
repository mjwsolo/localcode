---
title: CLI
description: Every flag localcode accepts.
---

```text
localcode [DIR] [--model TAG] [--resume SESSION_ID]
localcode --version
localcode api [--json] [--show-key] [--port PORT|auto]
localcode run TASK [--dir FOLDER] [--model TAG] [--json] [--trust-project]
localcode bench [--models NAMES] [--all-downloaded] [--compare] [--runs N] [--json [PATH]] [--history] [--yes]
localcode serve [--dir FOLDER] [--install | --uninstall | --status]
localcode remote pair | devices | signout
localcode doctor [--report]
localcode monitor start | list | stop
localcode mcp add | remove | list | auth | debug | logout | import | serve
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

`localcode mcp add|remove|list|auth|debug|logout|import` manages MCP servers; see [MCP](/localcode/guides/mcp).

## Run one task

```sh
localcode run "add a test for parse_date" --dir ~/work/some-project
```

Runs one task with the full agent, without the interface, and prints its answer. `-` as the task reads it from standard input. It uses the model an open LocalCode has loaded, or loads one for the task (`--model` picks it). Steps that would ask for permission are refused. `--json` prints the agent's events as JSON lines.

## Measure speed

`localcode bench` measures load time, time to first token, prompt speed, generation speed and memory. By default it tests the model LocalCode would pick. `--models` takes names as shown in `/models`, `--all-downloaded` tests every downloaded model, `--compare` adds columns relative to the first, and `--history` shows saved results. It asks before it starts; `--yes` skips the question. Inside LocalCode, `/bench` does the same for the loaded model.

## Use it from your phone

`localcode serve` and `localcode remote` serve this Mac to your phone or another computer over Tailscale. See [Serve a Mac](/localcode/guides/serve) and [Control it from your iPhone](/localcode/guides/iphone).

## Let other apps call LocalCode

`localcode mcp serve` runs LocalCode as an MCP server for Claude Code, Codex and other apps. See [LocalCode as an MCP server](/localcode/guides/localcode-mcp).


## Support report

`localcode doctor --report` (or `/settings`, Create a support report) saves a plain-text file to your Desktop for the LocalCode team: the `localcode doctor` report, your LocalCode settings, MCP servers and skills by name, and the most recent model server and LocalCode logs. It has no chats, prompts, files or code; keys and tokens, your home folder, your Mac's name, IP addresses and email addresses are removed. Nothing is sent: read it, then attach it to an issue or send it yourself.

## Watch a log after quitting LocalCode

```sh
localcode monitor start build.log --until "Build complete" --timeout 7200
localcode monitor list
localcode monitor stop <id>
```

The monitor watches new text appended to the open file and requests a macOS notification on a match. It keeps running after the terminal closes. It does not run a model, follow replacement files or survive logout or restart. The default timeout is one hour.
