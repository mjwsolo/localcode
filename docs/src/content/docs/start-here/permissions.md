---
title: Permissions
description: What the agent does on its own, what it asks about, and where the boundary is.
---

## Project startup code

LocalCode ignores repository configuration by default. This includes discovered
plugins and project MCP startup commands, which can execute code before tool
permissions apply. User-global configuration and LocalCode's packaged plugins
still load.

For a project whose configuration you have reviewed, explicitly enable it:

```bash
localcode --trust-project
```

Trust applies to that launch, including a second window attached to an existing
model server. Repository settings can also change tool permissions. Review them
before enabling trust; ordinary code files remain available for the agent to read
and edit without this flag.

Inside the project you opened, the agent works on its own. It reads files, edits files and runs shell commands without asking first. That is the default, and it is what lets a task run to the end unattended.

A few actions stop and ask. The prompt shows what the agent is about to do and offers three answers:

- **Allow once** - run this one action.
- **Always allow** - allow this kind of action for the rest of this session without asking.
- **Reject** - refuse it. The agent gets the refusal as a tool result and plans around it.

Some prompts, such as one for a path outside the project, offer only **Allow once** and **Reject**.

## What asks

| Action | Why |
| --- | --- |
| Reading or writing outside the project directory | The project is the boundary |
| Reading a `.env` file | It usually holds secrets |
| Writing files that run code or hold settings (`.git`, `.mcp.json`, `localcode.json`, shell startup files and similar) | A change there can run code later, outside LocalCode |
| Installing packages | An install runs code from the internet |
| Repeating the same tool call over and over | It is probably stuck |

`/settings` has three rows for this:

- **Permissions** (`prompt` by default). Set to `auto accept`, it answers "allow once" to the prompts above for you. It never answers requests to leave the sandbox, touch files outside the project, or write files that run code or hold settings, and package installs always ask.
- **Sandbox shell commands** (on by default). See [The shell sandbox](#the-shell-sandbox).
- **Allow network in sandbox** (on by default). Turn it off to limit sandboxed commands to this machine.

## The shell sandbox

On macOS, every shell command the agent runs goes through the operating system's sandbox (`sandbox-exec`, the same seatbelt mechanism other coding agents use). The operating system enforces it, so it holds for scripts, `python -c "..."` and `cd` inside a command, not only for the paths written in the command line.

Inside the sandbox a command can:

- read and write the project directory, temporary directories and tool caches and registries (npm, uv, Cargo, Go, Bun and others), so builds and installs into the project work;
- read the rest of the disk, except credentials and personal data: system files, installed tools, your git configuration and your shell startup files;
- use the network (unless you turn that switch off, which still permits loopback connections and Unix sockets).

It cannot write anywhere else in your home directory. It cannot read or write `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `~/.docker`, the GitHub CLI login or the keychain folders, and it cannot read other tools' credential files: Codex, Claude, PyPI, Hugging Face, Cargo, gem, Vault, pgpass, hub, 1Password, Copilot and Terraform. It cannot connect to your SSH agent.

A command can stop processes that LocalCode's own earlier commands started in the same session, such as a dev server: the sandbox lets a command signal only its own processes, so LocalCode delivers that signal for it. Other processes on your Mac stay out of reach.

`open` works for http(s) links and for web pages, images, PDFs and text documents inside the project: LocalCode opens them for the command. It does not launch apps or scripts for a sandboxed command, because those would run outside the sandbox. With network off, only links to this machine open.

Programs it could plant for you to run later are off limits too: the bin folders and toolchains inside the tool caches (Cargo bin, rustup toolchains, Go bin, Bun bin, uv tools and Pythons, pnpm globals) are read-only, so installing a tool asks to run outside the sandbox.

Inside the project it still cannot change `.git/hooks` or the hook folders of submodules and worktrees (a hook would later run outside the sandbox), LocalCode's own project settings (`.localcode-agent/`, `localcode.json`, `.mcp.json`), your LocalCode settings in `~/.config/localcode-agent`, or your shell startup files (`~/.zshrc`, `~/.bashrc`, `~/.profile` and the like). `.git/config` stays writable, because `git init`, `git remote add` and branch tracking need it. After each sandboxed command, LocalCode removes any Git setting the command added or changed that would make Git run a program (such as `core.hooksPath`, `core.fsmonitor`, `core.sshCommand`, `!` aliases and filter drivers). Everything else the command wrote stays, and the command's output tells the model what was removed.

LocalCode filters the environment of sandboxed commands by variable name. It removes secret-looking names whatever their prefix (names ending in `_TOKEN`, `_SECRET`, `_KEY` or `_PASSWORD`, for example), anything starting with `AWS_`, `GITHUB_TOKEN`, `GH_TOKEN`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `HF_TOKEN` and `SSH_AUTH_SOCK` (case does not matter). LocalCode's own control token, model server key and server password are removed as well. Other variables can also contain credentials. A command you allow to run outside the sandbox, or any command with the sandbox switched off, gets your full environment.

When the sandbox blocks a command, LocalCode says it was its sandbox, lists what was blocked and asks whether to run that command outside the sandbox, even if the command exited without an error. A command running in the background cannot ask when it ends, so the agent is told how to ask you, and you see the same prompt. Auto-approve never answers this prompt, so leaving the sandbox always takes a deliberate yes from you. Turning **Sandbox shell commands** off in `/settings` removes the boundary for every command. That is a separate, deliberate switch.

Limits to know about:

- macOS only. On Linux and Windows commands are not sandboxed.
- A blocked command is detected from its failure and the system log. A program that hides its error, or a denial the log does not report, can look like an ordinary failure.
- The sandbox covers shell commands. File tools, web tools and MCP servers keep their own prompts and rules, and MCP servers run outside it.
- Reading files outside the project with a command is limited to the locations above, but anything you allow outside the sandbox runs with your full account.
- `~/.npmrc` stays readable, because npm reads it on every install.
- Caches that hold code which runs later (npx's cache, pre-commit environments, the Go build cache) stay writable.
- A risky Git setting added by a command running in the background is removed when that command ends, so a commit you make while it still runs could see it.

## What does not ask

- **Edits and shell commands inside the project.** They run when the model calls them. Shell commands run in the sandbox above.
- **Network tools.** `websearch`, `webfetch` and MCP tools run when the model calls them. See [Network Boundary](/localcode/concepts/network-boundary).

So open a project you are willing to let the agent change, and keep it under version control. Undo is `git`.

## Tightening it

A project `localcode.json` can make edits or commands ask, or deny a command outright:

```json
{
  "permission": {
    "bash": "ask",
    "edit": "ask"
  }
}
```

It can also allow or deny by pattern, for example allowing `pytest` while asking for everything else. See [Configuration](/localcode/reference/configuration).

## What this is not

The file and path prompts guard against mistakes. The shell sandbox is a real boundary for shell commands on macOS, but it is not a promise that untrusted code is safe: it does not cover MCP servers, project startup code (see above), or anything you allow outside it, and it shares your network when network is on. Do not open a repository you do not trust.
