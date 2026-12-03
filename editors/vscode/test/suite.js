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
    await vscode.commands.executeCommand("localcode.open")
    let text = await waitFor((t) => t.includes("In @app.py#L2-3"), 120000)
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
