const vscode = require("vscode")
const fs = require("node:fs")
const path = require("node:path")

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

async function screen() {
  await vscode.commands.executeCommand("workbench.action.terminal.focus")
  await vscode.commands.executeCommand("workbench.action.terminal.selectAll")
  await vscode.commands.executeCommand("workbench.action.terminal.copySelection")
  await vscode.commands.executeCommand("workbench.action.terminal.clearSelection")
  return vscode.env.clipboard.readText()
}

async function waitFor(predicate, ms) {
  const deadline = Date.now() + ms
  while (Date.now() < deadline) {
    const text = await screen()
    if (predicate(text)) return text
    await sleep(1000)
  }
  return screen()
}

exports.run = async function () {
  const report = { steps: [] }
  try {
    const root = vscode.workspace.workspaceFolders[0].uri
    const doc = await vscode.workspace.openTextDocument(vscode.Uri.joinPath(root, "app.py"))
    const editor = await vscode.window.showTextDocument(doc)
    editor.selection = new vscode.Selection(1, 0, 2, 5) // lines 2-3

    // Cmd+Esc with a selection: LocalCode opens and the reference arrives once it is up.
    // Warm up: VS Code's first terminal in a new profile pays a one-off cost
    // (spawning the pty host, resolving the shell environment). Time it, then
    // time LocalCode in an already-running VS Code, as users run it.
    const warmStart = Date.now()
    const warm = vscode.window.createTerminal({ name: "warm-up" })
    await new Promise((resolve) => {
      const l = vscode.window.onDidEndTerminalShellExecution((e) => { if (e.terminal === warm) { l.dispose(); resolve() } })
      warm.sendText("true")
    })
    report.firstTerminalColdMs = Date.now() - warmStart
    warm.dispose()
    const started = Date.now()
    vscode.window.onDidChangeTerminalShellIntegration(() => (report.shellIntegrationMs ??= Date.now() - started))
    const drawn = new Promise((resolve) => {
      vscode.window.onDidStartTerminalShellExecution(async (event) => {
        if (event.terminal.name !== "LocalCode") return
        report.commandStartedMs ??= Date.now() - started
        for await (const chunk of event.execution.read()) {
          if (chunk.includes("\x1b[?1049h")) {
            report.interfaceMs ??= Date.now() - started
            resolve()
          }
        }
      })
    })
    await vscode.commands.executeCommand("localcode.open")
    // Read the screen only once LocalCode is up: reading it focuses the terminal
    // and selects its text, which a user does not do while it starts.
    await Promise.race([drawn, sleep(120000)])
    let text = await waitFor((t) => t.includes("In @app.py#L2-3"), 120000)
    report.referenceShownMs = Date.now() - started
    report.steps.push({ step: "open queues the selection", ok: text.includes("In @app.py#L2-3"), prompt: text.split("\n").filter((l) => l.includes("@app.py")).map((l) => l.trim()) })
    report.terminals = vscode.window.terminals.map((t) => t.name)

    // Cmd+Alt+K on a whole-line drag: ends at column 0 of the next line, which is not included.
    await vscode.window.showTextDocument(doc)
    editor.selection = new vscode.Selection(0, 0, 1, 0) // line 1 only
    await vscode.commands.executeCommand("localcode.addReference")
    text = await waitFor((t) => t.includes("@app.py#L1 "), 15000)
    report.steps.push({ step: "add reference pastes into the prompt", ok: /In @app\.py#L2-3\s+@app\.py#L1/.test(text), prompt: text.split("\n").filter((l) => l.includes("@app.py")).map((l) => l.trim()) })

    // Cmd+Esc again focuses the same terminal instead of opening another.
    await vscode.window.showTextDocument(doc)
    await vscode.commands.executeCommand("localcode.open")
    await sleep(1000)
    report.steps.push({ step: "open again reuses the terminal", ok: vscode.window.terminals.filter((t) => t.name === "LocalCode").length === 1 })
  } catch (error) {
    report.error = String(error && error.stack || error)
  }
  report.ok = !report.error && report.steps.length === 3 && report.steps.every((s) => s.ok)
  for (const t of vscode.window.terminals) t.dispose()
  await sleep(3000) // let LocalCode shut its model service down
  fs.writeFileSync(process.env.LOCALCODE_E2E_RESULT, JSON.stringify(report))
}
