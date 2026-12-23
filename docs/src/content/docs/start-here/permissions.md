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

Open `/permissions` and choose **Ask** (default) or **Auto accept**. The choice persists across sessions.
Auto accept never stops to ask. It accepts every request in the tables on this page: package installs,
files outside the project, protected and `.env` files, MCP actions, Computer Use, and commands the sandbox blocked.
Commands still start in the sandbox. When it blocks one, LocalCode runs that command again outside it, with your full
user access. Use it for projects and prompts you trust, and choose **Ask** when you want to review these.

### What Seatbelt covers on a local Mac

| Action | Protection |
|---|---|
| Shell commands and scripts | Seatbelt by default. With Auto accept, a command it blocks runs again outside it. |
| Local MCP servers started over stdio | Seatbelt, even if you turn off the shell sandbox. Restart the server after changing network access. |
| Computer Use | The local MCP helper runs under Seatbelt. Apps it controls keep their own permissions. Screen reads can run automatically. Actions such as clicks and typing require approval, unless Auto accept is on. |
| Local file edits | A Seatbelt worker writes only the approved target paths. Auto accept approves external and protected paths too. |
| Web requests and remote MCP services | Separate tool permissions apply. The local shell sandbox does not confine a remote service. |

### Browsing with Computer Use

LocalCode prefers text and controls from a specific Chrome, Edge or Brave tab when Cua can identify it exactly. For public pages it can open a separate signed-out browser. It never enables remote debugging on your personal profile. If a tab is unavailable, it can use the usual desktop controls. Browser actions follow your Computer Use permissions. A page can contain private information even without screenshots.

The five Computer Use tools group related operations. `computer_inspect` and `computer_get_browser_state` only read. `computer_act` handles desktop input, `computer_browser` handles browser actions, and `computer_launch_app` opens an app. Check the operation and target in an approval request. A saved permission for a group can cover more than one operation.

### Restrict Computer Use to specific apps

Create `~/.config/localcode-agent/computer-apps.json` (or use the same directory as `cli.json` if you changed your config location).

```json
{
  "allow": ["com.apple.Safari", "com.google.Chrome"],
  "deny": ["com.apple.Terminal"]
}
```

Use macOS bundle IDs. The allow list limits access to the apps you name. Omit it to block only the deny list. Deny wins. Remove the file to restore ordinary tool permissions. Changes apply on the next call.

With restrictions enabled, ask LocalCode to launch an app by bundle ID. Global app and window listings are disabled. Screen reads require a verified app and window. Clicks and typing still require approval. An allowed app can open another app or send data on your behalf.

Skills provide instructions. Their actions follow the permissions of the tool they use.
Turning a skill off in `/skills` prevents new invocations. Earlier instructions can remain in the conversation.
Start a new session if you want to leave that context behind.

Two more controls live in `/settings`.

- **Sandbox shell commands** (on by default). See [The shell sandbox](#the-shell-sandbox).
- **Allow network in sandbox** (on by default). Turn it off to limit sandboxed commands to this machine.

## The shell sandbox

By default, shell commands in a local macOS workspace go through the operating system's sandbox (`sandbox-exec`, the same seatbelt mechanism other coding agents use). The operating system enforces it, so it holds for scripts, `python -c "..."` and `cd` inside a command, not only for the paths written in the command line.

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

When the sandbox blocks a command, LocalCode says it was its sandbox, lists what was blocked and asks whether to run that command outside the sandbox, even if the command exited without an error. A command running in the background cannot ask when it ends, so the agent is told how to ask you, and you see the same prompt. With Auto accept on, LocalCode says yes for you. Turning **Sandbox shell commands** off in `/settings` removes the boundary for every command. That is a separate, deliberate switch.

Limits to know about:

- macOS only. On Linux and Windows commands are not sandboxed.
- A blocked command is detected from its failure and the system log. A program that hides its error, or a denial the log does not report, can look like an ordinary failure.
- The shell network switch also applies to newly launched local stdio MCP servers. It does not control network access in Chrome or other apps you automate.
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

File and path prompts help prevent mistakes. Seatbelt still permits reads of many ordinary files outside the workspace and allows network access by default. It cannot contain actions performed by a separate app, a remote service, project startup code or a command you approve outside the sandbox. Only open repositories and enable tools you trust.
