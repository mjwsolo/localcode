import * as vscode from "vscode"
import { execFile } from "node:child_process"
import { existsSync } from "node:fs"
import { homedir } from "node:os"
import { join } from "node:path"
import { fileReference, paste, waitForInterface } from "./bridge"

const TERMINAL_NAME = "LocalCode"
const COMMAND = "localcode"
const INSTALL_COMMAND = "uv tool install localcode"
// How long to wait for shell integration to report `localcode` starting.
const NO_INTEGRATION_MS = 8000

// starting: launched, interface not up yet; ready: interface up;
// unknown: no shell integration, so we cannot tell; exited: LocalCode quit, the shell remains.
type State = "starting" | "ready" | "unknown" | "exited"

type Tracked = {
  state: State
  queue: string[]
}

export function activate(context: vscode.ExtensionContext) {
  const sessions = new Map<vscode.Terminal, Tracked>()

  context.subscriptions.push(
    vscode.commands.registerCommand("localcode.open", async () => {
      const terminal = latest()
      if (!terminal) return open(activeReference())
      terminal.show()
      if (sessions.get(terminal)?.state === "exited") launch(terminal)
    }),
    vscode.commands.registerCommand("localcode.openNew", () => open(activeReference())),
    vscode.commands.registerCommand("localcode.addReference", async () => {
      const reference = activeReference()
      if (!reference) {
        vscode.window.showInformationMessage("LocalCode: open a file from this workspace first.")
        return
      }
      const terminal = latest()
      if (!terminal) return open(reference)
      terminal.show()
      const tracked = sessions.get(terminal)
      if (tracked?.state === "exited") {
        tracked.queue.push(reference)
        launch(terminal)
        return
      }
      send(terminal, reference)
    }),
    vscode.window.onDidCloseTerminal((terminal) => sessions.delete(terminal)),
  )

  /** The LocalCode terminal in front, else the most recently opened one. */
  function latest(): vscode.Terminal | undefined {
    const active = vscode.window.activeTerminal
    if (active && sessions.has(active)) return active
    return [...sessions.keys()].pop()
  }

  async function open(initialReference: string | undefined) {
    if (!(await localcodeInstalled())) {
      const choice = await vscode.window.showErrorMessage(
        `LocalCode is not installed (no \`localcode\` command found). Install it with: ${INSTALL_COMMAND}`,
        "Copy Install Command",
        "Open Anyway",
      )
      if (choice === "Copy Install Command") await vscode.env.clipboard.writeText(INSTALL_COMMAND)
      if (choice !== "Open Anyway") return
    }
    const terminal = vscode.window.createTerminal({
      name: TERMINAL_NAME,
      cwd: workspaceFolder()?.uri,
      iconPath: {
        light: vscode.Uri.file(context.asAbsolutePath("images/button-light.svg")),
        dark: vscode.Uri.file(context.asAbsolutePath("images/button-dark.svg")),
      },
      location: { viewColumn: vscode.ViewColumn.Beside, preserveFocus: false },
    })
    sessions.set(terminal, { state: "starting", queue: initialReference ? [`In ${initialReference}`] : [] })
    terminal.show()
    launch(terminal)
  }

  /** Run `localcode` in the terminal and follow it until its interface is up and after it exits. */
  async function launch(terminal: vscode.Terminal) {
    const tracked = sessions.get(terminal)
    if (!tracked) return
    tracked.state = "starting"
    // Typed, not run through shellIntegration.executeCommand: that waits for
    // the shell to report idle and added about 5 s before LocalCode started.
    // The shell takes the line as soon as it reads input; shell integration
    // then reports the command starting, and its output is read from there.
    const execution = await new Promise<vscode.TerminalShellExecution | undefined>((resolve) => {
      const timer = setTimeout(() => {
        listener.dispose()
        resolve(undefined)
      }, NO_INTEGRATION_MS)
      const listener = vscode.window.onDidStartTerminalShellExecution((event) => {
        if (event.terminal !== terminal || !event.execution.commandLine.value.trim().startsWith(COMMAND)) return
        clearTimeout(timer)
        listener.dispose()
        resolve(event.execution)
      })
      terminal.sendText(COMMAND)
    })
    if (!execution) {
      // Without shell integration we cannot see when LocalCode is ready, so a
      // queued reference would land in the shell. Drop it; Ctrl+Cmd+K still works.
      if (sessions.get(terminal) === tracked) {
        tracked.state = "unknown"
        tracked.queue = []
      }
      return
    }
    const output = execution.read()
    const ended = new Promise<void>((resolve) => {
      const listener = vscode.window.onDidEndTerminalShellExecution((event) => {
        if (event.execution !== execution) return
        listener.dispose()
        resolve()
      })
      context.subscriptions.push(listener)
    })
    const up = await waitForInterface(output)
    if (up && sessions.get(terminal) === tracked) {
      tracked.state = "ready"
      for (const reference of tracked.queue.splice(0)) terminal.sendText(paste(reference), false)
    }
    await ended
    if (sessions.get(terminal) === tracked) {
      tracked.state = "exited"
      if (!up && tracked.queue.length) {
        vscode.window.showWarningMessage("LocalCode stopped before it started. See its terminal for the reason.")
      }
      tracked.queue = []
    }
  }

  function send(terminal: vscode.Terminal, reference: string) {
    const tracked = sessions.get(terminal)
    if (!tracked) return
    if (tracked.state === "starting") {
      tracked.queue.push(reference)
      vscode.window.setStatusBarMessage("LocalCode is starting; the reference will be added when it is ready.", 4000)
      return
    }
    terminal.sendText(paste(reference), false)
  }

  function workspaceFolder(): vscode.WorkspaceFolder | undefined {
    const document = vscode.window.activeTextEditor?.document
    return (document && vscode.workspace.getWorkspaceFolder(document.uri)) || vscode.workspace.workspaceFolders?.[0]
  }

  function activeReference(): string | undefined {
    const editor = vscode.window.activeTextEditor
    if (!editor) return
    const document = editor.document
    if (!vscode.workspace.getWorkspaceFolder(document.uri)) return
    const relativePath = vscode.workspace.asRelativePath(document.uri, false)
    const selection = editor.selection
    if (selection.isEmpty) return fileReference(relativePath)
    // A whole-line drag ends at column 0 of the next line, which is not selected.
    const end =
      selection.end.character === 0 && selection.end.line > selection.start.line
        ? selection.end.line - 1
        : selection.end.line
    return fileReference(relativePath, { start: selection.start.line, end })
  }
}

export function deactivate() {}

/** Is `localcode` on the PATH the user's login shell sets up, or where uv/pipx put it? */
async function localcodeInstalled(): Promise<boolean> {
  const usual = [join(homedir(), ".local", "bin", COMMAND), `/opt/homebrew/bin/${COMMAND}`, `/usr/local/bin/${COMMAND}`]
  if (usual.some((path) => existsSync(path))) return true
  const shell = process.env.SHELL || "/bin/zsh"
  return new Promise((resolve) => {
    execFile(shell, ["-lc", `command -v ${COMMAND}`], { timeout: 5000 }, (error, stdout) => {
      resolve(!error && stdout.trim().length > 0)
    })
  })
}
