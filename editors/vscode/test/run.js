// End-to-end check in a real VS Code: open LocalCode from an editor selection,
// add another reference, and read the LocalCode screen back.
// Usage: VSCODE_PATH=<VS Code executable> bun run test:e2e   (builds first; node test/run.js tests the last build)
// Uses a throwaway VS Code profile, and a throwaway HOME for LocalCode, so it never
// touches your own settings or sessions.
const { runTests } = require("@vscode/test-electron")
const fs = require("node:fs")
const os = require("node:os")
const path = require("node:path")

async function main() {
  const scratch = fs.mkdtempSync(path.join(os.tmpdir(), "localcode-vscode-e2e-"))
  const workspace = path.join(scratch, "project")
  fs.mkdirSync(workspace)
  fs.writeFileSync(path.join(workspace, "app.py"), 'print("one")\nprint("two")\nprint("three")\n')
  fs.mkdirSync(path.join(scratch, "home"))
  const result = path.join(scratch, "result.json")
  // Only the terminal LocalCode runs in gets the throwaway HOME. VS Code itself
  // keeps the real one: with a fake HOME macOS cannot find the login keychain
  // and asks to reset it.
  const settings = path.join(scratch, "user", "User")
  fs.mkdirSync(settings, { recursive: true })
  fs.writeFileSync(
    path.join(settings, "settings.json"),
    JSON.stringify({ "terminal.integrated.env.osx": { HOME: path.join(scratch, "home") } }),
  )
  await runTests({
    vscodeExecutablePath: process.env.VSCODE_PATH,
    extensionDevelopmentPath: path.resolve(__dirname, ".."),
    extensionTestsPath: path.resolve(__dirname, "suite.js"),
    launchArgs: [workspace, "--user-data-dir", path.join(scratch, "user"), "--extensions-dir", path.join(scratch, "ext"), "--disable-workspace-trust"],
    extensionTestsEnv: { LOCALCODE_E2E_RESULT: result },
  })
  const report = JSON.parse(fs.readFileSync(result, "utf8"))
  console.log(JSON.stringify(report, null, 2))
  process.exit(report.ok ? 0 : 1)
}

main().catch((error) => {
  console.error(error)
  process.exit(1)
})
