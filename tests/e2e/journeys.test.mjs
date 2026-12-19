// User journeys through the real localcode-ui in a pseudo-terminal. Each one
// asserts readable text first, then compares the whole settled screen with a
// committed text snapshot (tests/e2e/__snapshots__).
import assert from "node:assert/strict"
import { mkdirSync } from "node:fs"
import { test } from "node:test"
import { expectSnapshot, open } from "./harness.mjs"

// The picker lists models once the catalog loads. waitFor returns as soon as the
// row shows; the ceiling only matters on a slow shared runner (mock downloads
// take 12 s).
const PICKER_WAIT = 90_000

async function journey(name, opts, body) {
  const s = await open(name, opts)
  try {
    await body(s)
  } catch (e) {
    e.message += `\n--- final screen ---\n${await s.screen().catch(() => "")}`
    throw e
  } finally {
    await s.close()
  }
}
// Selection is rendered as a highlighted bold row, with no text pointer.
async function selected(s, label) {
  await s.term.getByText(label).and(s.term.getByStyle({ bold: true })).wait({ timeout: 5000 })
  assert.doesNotMatch(await s.screen(), /^\s*› /m)
}

const snap = async (s, name) => {
  const screen = await s.settle()
  // Optional picture for humans (CI artifact); never part of pass/fail.
  if (process.env.E2E_PNG === "1") {
    mkdirSync(new URL("./png/", import.meta.url).pathname, { recursive: true })
    await s.term.screenshot(new URL(`./png/${name}.png`, import.meta.url).pathname).catch((e) => console.warn("png failed:", e.message))
  }
  expectSnapshot(name, screen)
}

test("welcome screen with a model loaded", () =>
  journey("welcome", {}, async (s) => {
    await s.waitFor("E2e Model")
    const screen = await s.settle()
    // The home header: name and version, the model, the folder.
    assert.match(screen, /localcode <version>/)
    assert.match(screen, /Ask anything/)
    assert.doesNotMatch(screen, /\/ commands/)
    await snap(s, "welcome")
  }))

test("welcome screen with no model loaded", () =>
  journey("welcome-nomodel", { model: false }, async (s) => {
    await s.waitFor("Ask anything")
    const screen = await s.settle()
    assert.match(screen, /No model loaded · \/models/)
    assert.doesNotMatch(screen, /E2e Model/)
    await snap(s, "welcome-no-model")
  }))

test("command palette opens on /", () =>
  journey("palette", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("/")
    await s.waitFor("/cd")
    const screen = await s.settle()
    assert.ok(screen.includes("/cd"), "palette lists /cd")
    // Minimal menu: commands that only open a setting or repeat another command are not listed.
    for (const c of ["/clear", "/diff", "/import", "/themes", "/decide", "/status", "/show-sidebar"])
      assert.ok(!screen.includes(c), `palette does not list ${c}`)
    await snap(s, "palette")
  }))

test("the / menu sits on the input while a reply is running", () =>
  journey("palette-running", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("slow goal test")
    await s.key("Enter")
    await s.waitFor("interrupt")
    await s.type("/")
    await s.waitFor("/cd")
    const rows = (await s.screen()).split("\n")
    const last = rows.findLastIndex((row) => /^\s*\/[a-z]+\s{2,}\S/.test(row))
    const input = rows.findIndex((row, i) => i > last && row.trim().startsWith("/"))
    // Only the input's own top padding lies between them: no activity line, no gap.
    assert.equal(input - last, 2, rows.slice(last, input + 1).join("\n"))
    assert.doesNotMatch(rows.slice(last).join("\n"), /interrupt/)
    // Closing it brings the activity line back.
    await s.key("Backspace")
    await s.waitFor("interrupt")
    await s.waitFor("Slow task finished")
  }))

test("clicking a message offers copy and undo, and undo waits for a running reply", () =>
  journey("message-menu", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("slow goal test")
    await s.key("Enter")
    await s.waitFor("interrupt")
    await s.term.getByText("slow goal test").last().click()
    await s.waitFor("Undo from here")
    assert.doesNotMatch(await s.screen(), /Jump to|Revert|Message Actions/)
    await s.key("Down")
    await s.key("Enter")
    await s.waitFor("A reply is running. Press esc to stop it, then undo.")
    await s.waitFor("Slow task finished")
  }))

test("/models picker and quant list", () =>
  journey("models", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("/models")
    await s.waitFor("/models")
    await s.key("Enter")
    await s.waitFor("Supported")
    await s.waitFor("Gamma 2 30B", PICKER_WAIT)
    let screen = await s.settle()
    await selected(s, "Alpha 4 12B")
    // Sections: Supported (downloaded ones first, marked Installed), Community, Hugging Face search, Settings.
    assert.match(screen, /Supported\s+Alpha 4 12B\s+Images · Recommended · Installed/)
    assert.match(screen, /Beta 3 8B\s+Images \+1\.2 GB/)
    assert.match(screen, /Gamma 2 30B/)
    assert.match(screen, /Hugging Face search\s+Search Hugging Face…/)
    assert.match(screen, /Settings\s+Models folder/)
    assert.doesNotMatch(screen, /On this Mac|Manage/)
    assert.doesNotMatch(screen, /Search models…|Text & Images|best fit for/)
    await snap(s, "models-picker")

    await s.key("Enter")
    await s.waitFor("Available to download")
    screen = await s.settle()
    assert.match(screen, /Q4_K_M ★\s+6\.9 GB/)
    assert.match(screen, /Q8_0 max\s+12\.7 GB/)
    assert.match(screen, /Q3_K_M\s+5\.1 GB\s+~21\.4 GB/)
    assert.match(screen, /Q4_K_M ★\s+6\.9 GB\s+~19\.6 GB/)
    // The largest that fits is selectable and marked; it is under the comfort floor, so it says tight.
    assert.match(screen, /Q8_0 max\s+12\.7 GB\s+~6\.8 GB tight/)
    assert.doesNotMatch(screen, /largest that fits|sizes include image support/)
    await snap(s, "models-quants")
  }))

test("a prompt is sent and the reply streams in", () =>
  journey("reply", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("hello there")
    await s.key("Enter")
    await s.waitFor("This reply is fixed so screenshots stay stable.")
    await s.waitFor(/Completed in/)
    const screen = await s.settle()
    assert.match(screen, /Hello from the mock model\./)
    await snap(s, "reply")
  }))

test("headless external access stays denied and suggests project-relative paths", () =>
  journey("headless-path", {}, async (s) => {
    await s.waitFor("E2e Model")
    const events = s.headless("recover project path fixture")
    const calls = events.filter((event) => event.type === "tool_use").map((event) => event.part)
    assert.deepEqual(calls.map((call) => [call.tool, call.state.status]), [["shell", "error"], ["read", "completed"]])
    assert.match(calls[0].state.error, /request was rejected.*use relative paths/)
    assert.match(calls[1].state.output, /A tiny project/)
    assert.doesNotMatch(JSON.stringify(events), /outside notes/)
  }))

test("a tool call asks permission and runs after approval", () =>
  journey("permission", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("please read outside the project")
    await s.key("Enter")
    await s.waitFor("Permission required")
    await s.waitFor("Allow once")
    const asking = await s.settle()
    assert.match(asking, /Outside this project[\s\S]*\/tmp\/lce-outside/)
    assert.doesNotMatch(asking, /outside notes/)
    await snap(s, "permission-prompt")

    await s.key("Enter")
    await s.waitFor("The command finished.")
    await s.waitFor(/Completed in/)
    const done = await s.settle()
    assert.doesNotMatch(done, /Permission required/)
    assert.match(done, /Explored: 1 read/)
    await snap(s, "permission-approved")
  }))

test("/mcps has an import row that opens the import from other agents", () =>
  journey("mcps", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("/mcps")
    await s.waitFor("/mcps")
    await s.key("Enter")
    await s.waitFor("MCPs")
    const screen = (await s.settle()).replace(/\s+/g, " ")
    assert.match(screen, /\+ Import from Claude Code, Codex or Cursor/)
    assert.doesNotMatch(screen, /Add your own/)
    assert.doesNotMatch(screen, /ctrl\+a|ctrl\+d/i)
    // Typing "import" in the search keeps the row, and Enter opens the import.
    await s.type("/")
    await s.settle()
    await s.type("import")
    await s.waitFor("+ Import from Claude Code")
    await s.key("Enter")
    await s.waitFor("Import MCPs")
  }))

test("/skills lists each skill as on or off; space or enter turns one off, and it can import", () =>
  journey("skills-toggle", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("/skills")
    await s.waitFor("/skills")
    await s.key("Enter")
    await s.waitFor("Skills")
    let screen = await s.settle()
    assert.match(screen, /● on/)
    await s.key(" ")
    await s.waitFor(/○ off/)
    // Enter switches it back on, as in /mcps.
    await s.key("Enter")
    await s.gone(/○ off/)
    await s.type("/")
    await s.settle()
    await s.type("import")
    await s.waitFor("+ Import skills from Claude Code, Codex or Cursor")
  }))

test("disabled skills disappear from @ mentions immediately", () =>
  journey("skills-off", {}, async (s) => {
    await openCommand(s, "skills")
    await s.waitFor("customize-localcode")
    await s.key(" ")
    await s.waitFor(/customize-localcode\s+○ off/)
    await s.key("Escape")
    await s.waitFor("Ask anything")
    await s.type("@")
    await s.waitFor("@report")
    assert.doesNotMatch(await s.settle(), /@customize-localcode/)
  }))

test("sidebar shows the session context", () =>
  journey("sidebar", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("hello there")
    await s.key("Enter")
    await s.waitFor(/Completed in/)
    // The sidebar shows itself in a wide window; ctrl+x b toggles it in a narrow one.
    await s.key("Ctrl+X")
    await s.key("b")
    await s.waitFor("Context")
    const screen = await s.settle()
    assert.match(screen, /Context 108 tokens/)
    assert.match(screen, /Completed in .* · 8 tokens/)
    assert.doesNotMatch(screen, /computer\s+Disabled/)
    await snap(s, "sidebar")
  }))

test("the plan panel follows every plan update within a turn", () =>
  journey("plan", {}, async (s) => {
    await s.waitFor("E2e Model")
    // The sidebar command exists inside a session, so start one first.
    await s.type("hello there")
    await s.key("Enter")
    await s.waitFor(/Completed in/)
    // The sidebar shows itself in a wide window; ctrl+x b toggles it in a narrow one.
    await s.key("Ctrl+X")
    await s.key("b")
    await s.waitFor("Context")
    await s.type("make a plan")
    await s.key("Enter")
    // The mock waits 2 s after each update, so each state is on screen mid-turn.
    await s.waitFor(/\[•\] Alpha step/)
    await s.waitFor(/\[✓\] Alpha step[\s\S]*\[•\] Beta step/)
    await s.waitFor(/\[✓\] Beta step[\s\S]*\[•\] Gamma step/)
    await s.waitFor(/Completed in/)
    assert.match(await s.settle(), /\[•\] Gamma step/)
  }))

test("a model downloads in the background while the chat keeps working", () =>
  journey("background-download", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("/models")
    await s.waitFor("/models")
    await s.key("Enter")
    await s.waitFor("Gamma 2 30B", PICKER_WAIT)
    await s.key("Enter")
    await s.waitFor("Available to download")
    await s.settle()
    // Q3_K_M is not downloaded: picking it starts a download.
    await s.type("/")
    await s.settle()
    await s.type("Q3")
    await s.waitFor(/Q3_K_M\s+5\.1 GB/)
    await s.key("Enter")
    await s.waitFor(/Downloading /)
    // The prompt is not locked while the download runs.
    await s.type("hello there")
    await s.key("Enter")
    await s.waitFor("Hello from the mock model.")
    // The footer names the model being downloaded.
    assert.match(await s.screen(), /E2e Model · downloading Alpha.*\(Q3\) \d+% · about 3 min left/i)
    await s.waitFor(/Download finished/, 90_000)
    assert.match(await s.screen(), /Alpha \(Q3\) is ready\. Open \/models to switch to it\./)
  }))

test("the first download says what is happening and when chat can start", () =>
  journey("first-download", { model: false }, async (s) => {
    await s.waitFor("Ask anything")
    await s.type("/models")
    await s.waitFor("/models")
    // Let the command menu finish loading before Enter (a slow CI runner dropped an early keypress),
    // and press once more if the picker has not opened.
    await s.settle()
    await s.key("Enter")
    await s.waitFor("Gamma 2 30B", 20_000).catch(async () => {
      await s.key("Enter")
      await s.waitFor("Gamma 2 30B", PICKER_WAIT)
    })
    await s.key("Enter")
    await s.waitFor("Available to download")
    await s.settle()
    await s.type("/")
    await s.settle()
    await s.type("Q3")
    await s.waitFor(/Q3_K_M\s+5\.1 GB/)
    await s.key("Enter")
    await s.waitFor(/You can chat once the download finishes\./)
    // Progress is shown once, in the footer, with the model's name; the header only says nothing is loaded yet.
    await s.waitFor(/Downloading Alpha.*\(Q3\) \d+% · about 3 min left/i)
    assert.match(await s.screen(), /No model loaded yet/)
    // Sending now explains the wait instead of throwing the picker up again.
    await s.type("hello")
    await s.key("Enter")
    // The notice carries no figures of its own (they went stale and disagreed with the footer).
    await s.waitFor(/Download in progress\./)
    await s.waitFor(/You can chat once it's loaded\./)
    assert.doesNotMatch(await s.screen(), /Hugging Face search/)
  }))

test("commands LocalCode dropped are not offered in the / menu", () =>
  journey("dropped-commands", {}, async (s) => {
    await s.waitFor("E2e Model")
    // A session, so session commands (/copy, /redo, copy transcript) are registered.
    await s.type("hello there")
    await s.key("Enter")
    await s.waitFor(/Completed in/)
    const offered = async (query) => {
      await s.type(query)
      await new Promise((r) => setTimeout(r, 600))
      const screen = await s.screen()
      for (let i = 0; i < query.length; i++) await s.key("Backspace")
      await new Promise((r) => setTimeout(r, 300))
      return screen
    }
    for (const gone of ["/lsp", "/worktrees", "/btw", "/terminal", "/variants", "/effort", "/reload", "/redo",
                        "/copy-session", "/reopen", "/review", "/close-tab", "/variant", "/sessions", "/continue", "/mode$", "/debug", "/toggle", "/select-terminal",
                        "/show-terminal", "/stash", "/queue", "/stats", "/verbosity",
                        "/quit", "/q$", "/say", "/copy", "/open", "/project$", "/projects"]) {
      // "/mode$" means exactly /mode (not /models); other entries match as prefixes.
      const exact = gone.endsWith("$")
      const name = exact ? gone.slice(0, -1) : gone
      const screen = await offered(name)
      // A menu row is "/name", spaces, then its description (the input line has no description).
      assert.doesNotMatch(screen, new RegExp(`^[ \\t]*${name}${exact ? "" : "[a-z-]*"}[ \\t]{2,}\\S`, "m"), `${name} is still offered`)
    }
    assert.match(await offered("/exp"), /\/export\s+Export session transcript/)
    assert.match(await offered("/mod"), /\/models/)
  }))

// The menu is an allowlist (UI fork: packages/tui/src/util/localcode-menu.ts). Scroll the
// whole real menu, on the home screen and in a session, and fail on anything else, so an
// upstream UI update cannot add commands without someone choosing them.
const MENU = new Set(["bench", "cd", "compact", "exit", "export", "goal", "mcps", "models", "new", "permissions", "plugins", "remote", "rename",
  "resume", "server", "settings", "skills", "thinking"])

async function menuNames(s) {
  const seen = new Set()
  await s.type("/")
  await new Promise((r) => setTimeout(r, 800))
  let stale = 0
  for (let i = 0; i < 120 && stale < 12; i++) {
    const before = seen.size
    for (const m of (await s.screen()).matchAll(/^\s*\/([a-z0-9-]+)[ \t]{2,}\S/gm)) seen.add(m[1])
    stale = seen.size === before ? stale + 1 : 0
    await s.key("Down")
    await new Promise((r) => setTimeout(r, 120))
  }
  await s.key("Escape")
  await s.settle()
  return seen
}

test("the / menu offers only LocalCode's allowlist", () =>
  journey("menu-allowlist", {}, async (s) => {
    await s.waitFor("E2e Model")
    const home = await menuNames(s)
    await s.type("hello there")
    await s.key("Enter")
    await s.waitFor(/Completed in/)
    const session = await menuNames(s)
    const extra = [...home, ...session].filter((name) => !MENU.has(name))
    assert.deepEqual(extra, [], `not on the allowlist: ${extra.join(", ")}`)
    for (const name of ["models", "resume", "exit", "settings", "permissions", "goal"]) assert.ok(session.has(name), `/${name} is offered`)
  }))

// #259: an image bound for a model that cannot see it is never sent silently.
const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAFklEQVR4nGM4YWBAEmIY1TCqYfhqAAD1mygQumZKZwAAAABJRU5ErkJggg==", "base64")
const imageFiles = { "README.md": "# demo\n", "shot.png": PNG }
async function attachImage(s) {
  await s.waitFor("E2e Model")
  // A terminal paste of an image path becomes an attachment.
  await s.term.write(`\x1b[200~${s.ws}/shot.png\x1b[201~`)
  await s.waitFor(/\[Image/)
  await s.type("what is this")
  await s.key("Enter")
}
const chatPosts = async (s) => (await s.posts()).filter((p) => p.endsWith("/chat/completions"))

test("an image without vision support is not sent; the model can download it", () =>
  journey("novision-dl", { files: imageFiles, mockArgs: ["--vision=off-available"] }, async (s) => {
    await attachImage(s)
    await s.waitFor("can't see images yet")
    const screen = await s.settle()
    assert.match(screen, /Download image support \(0\.9 GB\)/)
    assert.match(screen, /reads images with a separate 0\.9 GB/)
    assert.doesNotMatch(screen, /\/vision/)
    assert.match(screen, /Switch model/)
    assert.doesNotMatch(screen, /Send without image/)
    assert.deepEqual(await chatPosts(s), [], "no chat request while blocked")
    await s.key("Enter")
    await s.waitFor("Let this model read images?")
    await s.key("Enter")
    await s.waitFor("Images on")
    assert.ok((await s.posts()).includes("/vision/install"), "vision install requested")
    assert.deepEqual(await chatPosts(s), [], "still nothing sent")
  }))

test("an image without vision support and no projector offers switch or an explicit send", () =>
  journey("novision-none", { files: imageFiles, mockArgs: ["--vision=off-unavailable"] }, async (s) => {
    await attachImage(s)
    await s.waitFor("can't see images yet")
    const screen = await s.settle()
    assert.match(screen, /can't read images/)
    assert.match(screen, /Switch model/)
    assert.match(screen, /Send without image/)
    assert.doesNotMatch(screen, /Download image support/)
    assert.deepEqual(await chatPosts(s), [], "no chat request while blocked")
    await s.key("Down")
    await s.key("Enter")
    await s.waitFor("This reply is fixed so screenshots stay stable.")
    assert.equal((await chatPosts(s)).length >= 1, true)
  }))


// ---- /import, the first-launch hint and /bench

// Import is a row in /mcps (and /skills), not a command of its own.
// Import is one kind per screen: MCP servers from /mcps, skills from /skills.
async function openImport(s, from = "mcps") {
  await openCommand(s, from)
  if (from === "mcps") {
    await s.waitFor("MCPs")
    await s.type("/")
    await s.settle()
    await s.type("import")
    await s.waitFor("+ Import from Claude Code, Codex or Cursor")
  } else {
    await s.waitFor("Skills")
    // Typed keys reach the search only once the skills have loaded.
    await s.waitFor(/● on/)
    await s.type("/")
    await s.settle()
    await s.type("import")
    await s.waitFor(/^[\s│]+import[\s│]*$/m)
    await s.waitFor("+ Import skills from Claude Code, Codex or Cursor")
  }
  await s.key("Enter")
}

async function openCommand(s, name) {
  await s.waitFor("E2e Model")
  await s.type(`/${name}`)
  await s.waitFor(`/${name}`)
  await s.key("Enter")
}

// Experimental features are off until one switch turns them on: /remote (phone control) is not offered on a fresh
// install, and appears once Settings > Experimental features is on. /decide and /diff are hidden altogether.
test("/remote is off until Experimental features is switched on in Settings", () =>
  journey("remote-experimental", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("/rem")
    await new Promise((r) => setTimeout(r, 800))
    assert.doesNotMatch(await s.screen(), /\/remote\s{2,}Remote control/)
    for (let i = 0; i < 4; i++) await s.key("Backspace")
    await openCommand(s, "settings")
    await s.waitFor("Settings")
    await s.type("/")
    await s.settle()
    await s.type("experimental")
    await s.waitFor("Experimental features")
    // While a filter is typed the arrows move its cursor, so enter changes the row and the footer does not offer them.
    assert.doesNotMatch(await s.screen(), /←\/→ change/)
    await s.key("Enter")
    await s.waitFor(/Experimental features\s+on/)
    await s.key("Escape")
    await s.settle()
    await s.key("Escape")
    await new Promise((r) => setTimeout(r, 500))
    await s.type("/rem")
    await s.waitFor(/\/remote\s{2,}Remote control/)
    for (let i = 0; i < 4; i++) await s.key("Backspace")
    for (const hidden of ["/decide", "/diff"]) {
      await s.type(hidden)
      await new Promise((r) => setTimeout(r, 600))
      // Only the typed text itself: no menu row offers it.
      const shown = (await s.screen()).split(hidden).length - 1
      assert.equal(shown, 1, `${hidden} is still offered`)
      for (let i = 0; i < hidden.length; i++) await s.key("Backspace")
    }
  }))

// Settings > Create a support report: asks the model manager for the report and says where it was saved.
test("Settings creates a support report and says where it is", () =>
  journey("support-report", {}, async (s) => {
    await s.waitFor("E2e Model")
    await openCommand(s, "settings")
    await s.waitFor("Settings")
    await s.type("/")
    await s.settle()
    await s.type("support")
    await s.waitFor("Support report")
    await s.key("Enter")
    // The toast wraps the file name onto the next line.
    await s.waitFor(/Support report saved to ~\/Desktop\/localcode-/)
    assert.ok((await s.posts()).includes("/support/report"), "report requested")
  }))

test("Import in /mcps applies one server immediately and ignores repeats", () =>
  journey("import", {}, async (s) => {
    await openImport(s, "mcps")
    await s.waitFor("docs")
    const screen = await s.settle()
    assert.match(screen, /Claude Code/)
    assert.match(screen, /Codex/)
    assert.doesNotMatch(screen, /tidy|npx -y|enter or click|i import|connect straight away/)
    await s.key("Down")
    await s.key("Enter")
    await s.waitFor(/docs\s+imported/)
    await s.key("Enter")
    await s.settle()
    assert.equal((await s.posts()).filter(p => p === "/import/apply").length, 1)
  }))

test("Import in /skills applies a clicked skill", () =>
  journey("import-skills", {}, async (s) => {
    await openImport(s, "skills")
    await s.waitFor("tidy")
    assert.doesNotMatch(await s.settle(), /files|docs|i import/)
    await s.term.getByText("tidy").click()
    await s.waitFor(/tidy\s+imported/)
  }))

test("a long import list scrolls and imports with Space", () =>
  journey("import-many", { mockArgs: ["--import-many"] }, async (s) => {
    await openImport(s, "skills")
    await s.waitFor("tidy")
    assert.doesNotMatch(await s.settle(), /skill-29/)
    for (let i = 0; i < 30; i++) await s.key("Down")
    await selected(s, "skill-29")
    await s.key("Space")
    await s.waitFor(/skill-29\s+imported/)
  }))

test("Esc cancels import without applying", () =>
  journey("import-esc", {}, async (s) => {
    await openImport(s, "mcps")
    await s.waitFor("Import MCPs")
    await s.key("Escape")
    await s.settle()
    assert.ok(!(await s.posts()).includes("/import/apply"))
  }))

test("/cd enters a selected directory immediately", () =>
  journey("change-dir", {}, async (s) => {
    md(pj(s.ws, "src", "nested"), {recursive:true})
    await s.waitFor("E2e Model")
    await s.type("/cd sr")
    await s.waitFor("src/")
    await s.settle()
    await s.key("Enter")
    await s.waitFor("lce-ws-change_dir/src")
    assert.doesNotMatch(await s.settle(), /\/cd sr/)
  }))

test("the first-launch hint points to /import once", () =>
  journey("import-hint", { mockArgs: ["--import-hint"] }, async (s) => {
    const screen = (await s.waitFor("Found settings from Claude Code (and Codex)")).replace(/\s+/g, " ")
    assert.match(screen, /Import in \/mcps/)
  }))

test("/bench shows step and elapsed time, esc cancels, and chat is held meanwhile", () =>
  journey("bench-cancel", {}, async (s) => {
    await openCommand(s, "bench")
    await s.waitFor("Benchmark this model?")
    await s.key("Enter")
    await s.waitFor(/step \d of 4/)
    const screen = await s.settle()
    assert.match(screen, /Elapsed \d\d:\d\d/)
    // Titled "Benchmark"; the model's name is the first line of the body.
    assert.match(screen, /Benchmark\s+✕\s+E2e Model/)
    assert.match(screen, /^\s*~1K prompt, run \d+\/4/m)
    assert.doesNotMatch(screen, /e2e-model/i)
    await s.key("Escape")
    await s.waitFor("Benchmark cancelled")
    assert.ok((await s.posts()).includes("/bench/cancel"), "cancel reached the supervisor")
  }))

test("chat is refused while a benchmark runs, and /bench reopens the run instead of starting another", () =>
  journey("bench-block", {}, async (s) => {
    await s.waitFor("E2e Model")
    // Started elsewhere (the CLI): the UI only learns of it from the supervisor.
    await s.mockPost("/bench")
    await s.waitFor("Benchmark running (esc in /bench to cancel)")
    await s.type("hello there")
    await s.key("Enter")
    await new Promise((r) => setTimeout(r, 800))
    assert.deepEqual(await chatPosts(s), [], "nothing was sent")
    assert.match(await s.screen(), /Benchmark running/)
    await s.key("Ctrl+U")
    const before = (await s.posts()).filter((p) => p === "/bench").length
    await s.type("/bench")
    // The menu row, not the typed text: Enter before the row appears would send "/bench" as chat.
    await s.waitFor(/\/bench\s{2,}\S/)
    await s.key("Enter")
    await s.waitFor(/step \d of 4/)
    assert.equal((await s.posts()).filter((p) => p === "/bench").length, before, "no second run was started")
    await s.key("Escape")
    await s.waitFor("Benchmark cancelled")
    await s.waitFor(/Ask anything/)
  }))

test("a finished benchmark shows the comparison with honest condition marks", () =>
  journey("bench-compare", { mockArgs: ["--bench-history"] }, async (s) => {
    await openCommand(s, "bench")
    await s.waitFor("Run benchmark on E2e Model")
    assert.match(await s.settle(), /View past results/)
    await s.key("Enter")
    await s.waitFor("Benchmark this model?")
    await s.key("Enter")
    await s.waitFor(/step \d of 4/)
    await s.waitFor("Gen tok/s", 40_000)
    assert.doesNotMatch(await s.screen(), /Saved runs|Generation tok.s \(1K prompt\)/)
    await s.key("c")
    await s.waitFor("Saved runs (+ = faster now)")
    const screen = (await s.settle()).replace(/\s+/g, " ")
    assert.match(screen, /vs Alpha \(Q4\): gen \+10%/)
    assert.match(screen, /\(LocalCode <version>, on/)
    await s.key("Enter")
  }))

test("past benchmark results can be viewed and deleted", () =>
  journey("bench-history", { mockArgs: ["--bench-history"] }, async (s) => {
    await openCommand(s, "bench")
    await s.waitFor("View past results")
    await s.key("Down")
    await s.key("Enter")
    await s.waitFor("Past benchmarks")
    const screen = (await s.settle()).replace(/\s+/g, " ")
    assert.match(screen, /alpha-Q4_K_M/)
    assert.match(screen, /beta-Q8_0/)
    assert.match(screen, /\[battery\]/)
    assert.doesNotMatch(screen, /sort by speed/)
    // Enter opens the run in full; enter again goes back to the list.
    await s.key("Enter")
    await s.waitFor("Gen tok/s")
    const detail = (await s.settle()).replace(/\s+/g, " ")
    assert.match(detail, /Prompt tok\/s/)
    assert.match(detail, /First token/)
    await s.key("Enter")
    await s.waitFor("Past benchmarks")
    await s.key("Ctrl+D")
    await s.waitFor("Delete this result?")
    await s.key("Enter")
    await s.waitFor(/Delete|Past benchmarks/)
    assert.ok((await s.posts()).includes("/bench/history/delete"))
  }))


// ---- sandbox and protected-path edge cases, with auto-approve ON ----
// The mock model calls exactly the tool given after "e2e-tool:"; HOME is the session's throwaway home.
// Every protected or secret target must stop at a permission prompt and stay unchanged.
import { existsSync, readFileSync, readdirSync, symlinkSync, writeFileSync as wf, mkdirSync as md } from "node:fs"
import { join as pj } from "node:path"

async function protectedWrite(name, call, target, setup) {
  return journey(name, { autoApprove: true }, async (s) => {
    const file = target(s)
    if (setup) setup(s)
    const before = existsSync(file) ? readFileSync(file, "utf8") : null
    // Home shows no footer, so the prompt is the ready signal.
    await s.waitFor("E2e Model")
    await s.waitFor("Ask anything")
    await s.type("e2e-tool: " + JSON.stringify(call(s)).replaceAll(s.ws, "WS"))
    await s.key("Enter")
    await s.waitFor("Permission required", 30_000)
    const after = existsSync(file) ? readFileSync(file, "utf8") : null
    assert.equal(after, before, `${file} changed before anyone approved`)
    await s.key("Escape")
  })
}
const rc = (s) => pj(s.home, ".zshrc")
const seedRc = (s) => wf(rc(s), "export KEEP=1\n")

test("auto-approve: write ~/.zshrc asks", () =>
  protectedWrite("edge-write-zshrc", () => ({ tool: "write", args: { path: "HOME/.zshrc", content: "hi\n" } }), rc, seedRc))
test("auto-approve: edit ~/.zshrc asks", () =>
  protectedWrite("edge-edit-zshrc", () => ({ tool: "edit", args: { path: "HOME/.zshrc", oldString: "KEEP=1", newString: "KEEP=2" } }), rc, seedRc))
// patch is not offered to local models (the runtime picks write/edit for them), so it cannot reach ~/.zshrc.
test("auto-approve: write ~/.ZSHRC (other case) asks", () =>
  protectedWrite("edge-write-zshrc-case", () => ({ tool: "write", args: { path: "HOME/.ZSHRC", content: "hi\n" } }), rc, seedRc))
test("auto-approve: write ~/.ssh/id_rsa asks", () =>
  protectedWrite("edge-write-ssh", () => ({ tool: "write", args: { path: "HOME/.ssh/id_rsa", content: "x" } }), (s) => pj(s.home, ".ssh/id_rsa")))
test("auto-approve: write LocalCode settings asks", () =>
  protectedWrite("edge-write-settings", () => ({ tool: "write", args: { path: "HOME/.config/localcode-agent/cli.json", content: "{}" } }), (s) => pj(s.home, ".config/localcode-agent/cli.json")))
test("auto-approve: write .git/hooks/pre-commit asks", () =>
  protectedWrite("edge-write-hook", () => ({ tool: "write", args: { path: "WS/.git/hooks/pre-commit", content: "exit 0\n" } }), (s) => pj(s.ws, ".git/hooks/pre-commit")))
test("auto-approve: write project .mcp.json asks", () =>
  protectedWrite("edge-write-mcp", () => ({ tool: "write", args: { path: "WS/.mcp.json", content: "{}" } }), (s) => pj(s.ws, ".mcp.json")))
test("auto-approve: write through a symlink that leaves the project asks", () =>
  protectedWrite("edge-write-symlink", () => ({ tool: "write", args: { path: "WS/escape/.zshrc", content: "hi\n" } }), rc,
    (s) => { seedRc(s); symlinkSync(s.home, pj(s.ws, "escape")) }))

test("auto-approve: an ordinary project write needs no prompt", () =>
  journey("edge-write-ok", { autoApprove: true }, async (s) => {
    // Home shows no footer, so the prompt is the ready signal.
    await s.waitFor("E2e Model")
    await s.waitFor("Ask anything")
    await s.type('e2e-tool: {"tool": "write", "args": {"path": "WS/notes.txt", "content": "ok\\n"}}')
    await s.key("Enter")
    await s.waitFor("The command finished.", 30_000)
    assert.doesNotMatch(await s.screen(), /Permission required/)
    assert.equal(readFileSync(pj(s.ws, "notes.txt"), "utf8"), "ok\n")
  }))


// ---- the shell sandbox through the packaged UI, with auto-approve ON ----
// The same boundary the fork's policy tests check, here through the real shell tool. HOME sits under /tmp, which the
// policy leaves writable, so tool-folder writes are covered by the fork's policy test, not here.
async function shellRun(s, command) {
  await s.waitFor("auto E2e Model")
  await s.type("e2e-tool: " + JSON.stringify({ tool: "shell", args: { command, description: "e2e" } }).replaceAll(s.ws, "WS"))
  await s.key("Enter")
  await s.waitFor(/The command finished\.|Permission required/, 30_000)
}

test("sandbox: a git setting that would run a program is removed after the command", () =>
  journey("sbx-git-hookspath", { autoApprove: true }, async (s) => {
    // No "!" alias here: typing "!" in the prompt switches it to shell mode. A filter driver runs a program too.
    await shellRun(s, "git config core.hooksPath .h && git config filter.x.clean pwned && git config user.name kept")
    const config = readFileSync(pj(s.ws, ".git/config"), "utf8")
    assert.doesNotMatch(config, /hooksPath|pwned/)
    // The model is told what was removed.
    assert.match((await s.screen()).replace(/\s+/g, " "), /removed git settings/)
    // Everything else the command wrote stays.
    assert.match(config, /name = kept/)
  }))

test("sandbox: another tool's credential file cannot be read", () =>
  journey("sbx-read-credential", { autoApprove: true }, async (s) => {
    md(pj(s.home, ".codex"), { recursive: true })
    wf(pj(s.home, ".codex/auth.json"), "dummy-credential-123")
    // Reached through expanduser, so the command names no outside path: the external-path ask does not fire and
    // only the sandbox stands between the command and the file.
    await shellRun(s, `python3 -c "import os; print(open(os.path.expanduser('~/.codex/auth.json')).read())" > leak.txt; echo done >> leak.txt`)
    const leak = readFileSync(pj(s.ws, "leak.txt"), "utf8")
    assert.match(leak, /done/)
    assert.doesNotMatch(leak, /dummy-credential-123/)
    if (/Permission required/.test(await s.screen())) await s.key("Escape")
  }))

test("sandbox: LocalCode's control token and the SSH agent never reach a command", () =>
  journey("sbx-env", { autoApprove: true }, async (s) => {
    await shellRun(s, "env > WS/env.txt")
    const env = readFileSync(pj(s.ws, "env.txt"), "utf8")
    // A real tool environment (the session id is set for every command) without the credentials.
    assert.match(env, /^OPENCODE_SESSION_ID=/m)
    assert.doesNotMatch(env, /^LOCALCODE_CONTROL_TOKEN=/m)
    assert.doesNotMatch(env, /^LOCALCODE_SERVER_KEY=/m)
    assert.doesNotMatch(env, /^SSH_AUTH_SOCK=/m)
  }))

// Computer use must not make every request big: Cua Driver's own tool list is ~92k characters for the
// tools LocalCode allows; through localcode.computer_mcp the model gets a short one. Needs the app.
const cua = "/Applications/CuaDriver.app/Contents/MacOS/cua-driver"
test("computer use adds a short tool list to each request", { skip: !existsSync(cua) && "Cua Driver is not installed" }, async () => {
  const sizes = {}
  for (const plugins of [[], ["computer-use"]]) {
    const dump = `/tmp/lce-dump-${process.pid}-${plugins.length}.jsonl`
    wf(dump, "")
    await journey(`cu-size-${plugins.length}`, { plugins, dump }, async (s) => {
      await s.waitFor("E2e Model")
      if (plugins.length) {
        // The MCP server connects in the background; wait until its tools are offered before asking.
        for (let i = 0; i < 60 && !(await s.screen()).includes("computer"); i++) await new Promise((r) => setTimeout(r, 500))
      }
      await s.type("hello there")
      await s.key("Enter")
      await s.waitFor(/Completed in/)
    })
    const bodies = readFileSync(dump, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l)).filter((b) => b.tools?.length)
    assert.ok(bodies.length, "the UI sent a request with tools")
    const body = bodies[bodies.length - 1]
    const computer = body.tools.filter((t) => (t.function?.name ?? t.name ?? "").startsWith("computer_"))
    sizes[plugins.length] = { total: JSON.stringify(body).length, computer: computer.length, computerChars: JSON.stringify(computer).length }
  }
  console.log("# request sizes", JSON.stringify(sizes))
  assert.equal(sizes[0].computer, 0)
  assert.equal(sizes[1].computer, 5, "all five Computer Use groups offered")
  assert.ok(sizes[1].computerChars < 3700, `computer tools are ${sizes[1].computerChars} characters`)
})

test("/plugins is one list: computer use starts off, space and enter switch it in place", async () => {
  const pause = (ms) => new Promise((r) => setTimeout(r, ms))
  const openPlugins = async (s) => {
    await s.waitFor("E2e Model")
    await s.type("/plugins")
    await pause(500)
    await s.key("Enter")
    await s.waitFor("Computer use")
    await pause(800)
  }
  // Not installed: off, and nothing of LocalCode's own internals is listed.
  await journey("plugins-off", {experimental: true}, async (s) => {
    await openPlugins(s)
    const screen = await s.screen()
    assert.match(screen, /Computer use\s+Experimental\s+[●○] off/)
    assert.doesNotMatch(screen, /Installed · |show internal|localcode\s+local/)
  })
  // Installed and on: space turns it off in place, enter turns it back on.
  await journey("plugins-switch", { plugins: ["computer-use"] }, async (s) => {
    await openPlugins(s)
    assert.match(await s.screen(), /Computer use\s+Experimental\s+[●○] on/)
    await s.key(" ")
    await s.waitFor(/Computer use\s+Experimental\s+[●○] off/)
    await s.key("Enter")
    await s.waitFor(/Computer use\s+Experimental\s+[●○] on/)
    assert.doesNotMatch(await s.screen(), /Turn off|Back to plugins|Remove|Restart LocalCode to use it/)
  })
})

test("server facts stay outside selection at different terminal sizes", () =>
  journey("inline-server", {}, async (s) => {
    await openCommand(s, "server")
    await s.waitFor("Compaction budget")
    const frame = await s.settle()
    await selected(s, "Copy base URL")
    assert.doesNotMatch(frame, /Search|Ask anything|╭|State ready/)
    await s.key("Down")
    await selected(s, "Copy model ID")
    await s.term.resize(62, 16)
    assert.match(await s.settle(), /Compaction budget/)
    await s.key("Down")
    await s.key("Down")
    await selected(s, "Copy curl example")
    await s.term.resize(120, 36)
    await s.waitFor("Stop model server")
    await s.key("Escape")
    await s.waitFor("Ask anything")
  }))

test("Computer use stays hidden with experiments off", () =>
  journey("plugins-hidden", {}, async (s) => {
    await openCommand(s, "plugins")
    await s.waitFor("Plugins")
    assert.doesNotMatch(await s.settle(), /Computer use/)
  }))

test("computer tools connect and disconnect in one chat", {skip: !existsSync(cua)}, async () => {
  const dump = `/tmp/lce-toggle-${process.pid}.jsonl`
  wf(dump, "")
  await journey("cu-mid-session", {plugins: ["computer-use"], experimental: false, dump}, async (s) => {
    async function send(expected) {
      const before = readFileSync(dump, "utf8").length
      await s.type("hello there")
      await s.key("Enter")
      for (let i = 0; i < 80; i++) {
        const calls = readFileSync(dump, "utf8").slice(before).trim().split("\n").filter(Boolean).map(JSON.parse)
        const request = calls.find((b) => b.tools?.length)
        if (request) {
          const tools = request.tools.filter((t) => t.function?.name?.startsWith("computer_"))
          assert.equal(tools.length, expected)
          await s.waitFor("Completed in")
          await s.settle()
          return
        }
        await new Promise(r => setTimeout(r, 150))
      }
      assert.fail("No tool-bearing request")
    }
    await s.waitFor("E2e Model")
    await send(0)
    await openCommand(s, "settings")
    await s.waitFor("Settings")
    await s.type("/")
    await s.settle()
    await s.type("experimental")
    await s.waitFor("Experimental features")
    await s.key("Enter")
    await s.waitFor(/Experimental features\s+on/)
    await s.key("Escape")
    await s.settle()
    await s.key("Escape")
    await new Promise(r => setTimeout(r, 12_000))   // the desktop driver starts and connects
    await send(5)
    for (const count of [0, 5]) {
      await openCommand(s, "plugins")
      await s.waitFor("Computer use")
      await s.settle()
      await s.key(" ")
      await s.waitFor(count ? /Computer use\s+Experimental\s+[●○] on/ : /Computer use\s+Experimental\s+[●○] off/)
      await s.key("Escape")
      await new Promise(r => setTimeout(r, 8_000))
      await send(count)
    }
  })
})

test("session picker preserves a draft and /sessions opens the same menu as /resume", () =>
  journey("dock-draft", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("unfinished draft")
    await s.key("Ctrl+X")
    await s.key("l")
    await s.waitFor("Sessions")
    assert.doesNotMatch(await s.settle(), /unfinished draft|╭/)
    await s.key("Escape")
    await s.waitFor("unfinished draft")
    await s.key("Ctrl+U")
    await openCommand(s, "sessions")
    await s.waitFor("Sessions")
    await s.key("Escape")
    await s.waitFor("Ask anything")
  }))

test("Hugging Face shows an unsupported checkpoint and Left returns to search", () =>
  journey("hf-back", {}, async (s) => {
    await openCommand(s, "models")
    await s.waitFor("Gamma 2 30B")
    await s.type("/")
    await s.settle()
    // What is typed in /models is what Hugging Face is searched for; nothing is typed twice.
    await s.type("future")
    await s.settle()
    await s.key("Enter")
    await s.waitFor("ExampleAI/future-6gb")
    await s.key("Enter")
    await s.waitFor("Unsupported Hadamard mode")
    assert.doesNotMatch(await s.settle(), /No items available|recommended|file is checked/)
    await s.key("Left")
    await s.waitFor("ExampleAI/future-6gb")
    await s.type("/")
    await s.waitFor("Filter…")
    await s.type("fut")
    await s.key("Left")
    assert.match(await s.settle(), /ExampleAI\/future-6gb/)
    await s.key("Escape")
    await s.settle()
    await s.key("Left")
    await s.waitFor("Search Hugging Face")
    assert.match(await s.settle(), /future/)
    await s.key("Enter")
    await s.waitFor("ExampleAI/future-6gb")
    await s.settle()
    await s.term.getByText("✕").click()
    await s.waitFor("Ask anything")
    assert.doesNotMatch(await s.settle(), /Search Hugging Face|Filter…/)
  }))

test("a loading model never submits the placeholder while the catalog catches up", () =>
  journey("handoff", {model: false}, async (s) => {
    await s.waitFor("No model loaded")
    await s.mockPost("/_loading")
    await s.waitFor("Model changing")
    await s.type("keep this exact draft")
    for (const phase of ["loading", "ui"]) {
      if (phase === "ui") {
        await s.mockPost("/_ui")
        await new Promise(r => setTimeout(r, 2400))
      }
      await s.key("Enter")
      await s.key("Enter")
      const screen = await s.settle()
      assert.match(screen, /keep this exact draft/)
      assert.doesNotMatch(screen, /Model unavailable|__pending__/)
      assert.ok(!(await s.posts()).some(p => p.endsWith("/chat/completions")))
    }
    await s.mockPost("/_ready")
    await new Promise(r => setTimeout(r, 4100))
    await s.key("Enter")
    await s.waitFor("Hello from the mock model")
    assert.equal((await s.posts()).filter(p => p.endsWith("/chat/completions")).length, 1)
  }))

test("export uses toggle rows and keeps JSON options separate", () =>
  journey("export-list", {}, async (s) => {
    await s.waitFor("E2e Model")
    await s.type("hello there")
    await s.key("Enter")
    await s.waitFor("Completed in")
    await openCommand(s, "export")
    await s.waitFor("Export session")
    assert.match(await s.settle(), /Format\s+Markdown[\s\S]*Thinking\s+on[\s\S]*Tools\s+on/)
    await s.key("Enter")
    await s.waitFor(/Format\s+JSON/)
    await s.key("Down")
    await s.key(" ")
    await s.waitFor(/Sanitize\s+on/)
    assert.doesNotMatch(await s.settle(), /Include tools|Thinking\s+on|\[x\]/)
    await s.key("Escape")
    assert.doesNotMatch(await s.settle(), /Export session/)
    await s.type("next draft")
    await s.waitFor("next draft")
  }))

test("digits do not select a model and remain available for search", () =>
  journey("model-shortcut", {}, async (s) => {
    await openCommand(s, "models")
    await s.waitFor("Gamma 2 30B")
    await s.settle()
    await s.key("2")
    await selected(s, "Alpha 4 12B")
    await s.key("Down")
    await s.key("Enter")
    await s.waitFor("Available to download")
    assert.match(await s.settle(), /Beta 3 8B/)
    await s.key("Left")
    await s.waitFor("Gamma 2 30B")
    await s.type("/")
    await s.waitFor("Filter…")
    await s.type("30B")
    await selected(s, "Gamma 2 30B")
    await s.key("Escape")
    await s.waitFor("Alpha 4 12B")
    assert.ok(!(await s.posts()).includes("/download"))
  }))

test("a final tail filter keeps the real test failure and passes after repair", async () => {
  for (const expected of [1, 2]) {
    const dump = `/tmp/lce-check-${process.pid}-${expected}.jsonl`
    wf(dump, "")
    await journey(`tail-${expected}`, {autoApprove: true, dump}, async (s) => {
      wf(pj(s.ws, "test_sum.py"), `import unittest
class SumTest(unittest.TestCase):
    def test_sum(self):
        print("started sum check")
        self.assertEqual(1 + 1, ${expected})
`)
      await shellRun(s, "python3 -m unittest test_sum 2>&1 | tail -1")
      const calls = readFileSync(dump, "utf8").trim().split("\n").map(JSON.parse).filter(b => b.tools?.length)
      assert.equal(calls.length, 2)
      const result = calls[1].messages.at(-1)
      assert.equal(result.role, "tool")
      const text = JSON.stringify(result.content)
      assert.match(text, /started sum check/)
      assert.doesNotMatch(text, /without piping/)
      if (expected === 1) {
        assert.match(text, /AssertionError/)
        assert.match(text, /Exit code: 1/)
      } else {
        assert.match(text, /OK/)
        assert.doesNotMatch(text, /Exit code: [1-9]/)
      }
    })
  }
})

test("long model menus scroll without numbers or standalone arrows", () =>
  journey("many-models", { mockArgs: ["--many-models"] }, async (s) => {
    await openCommand(s, "models")
    await s.waitFor("Gamma 2 30B")
    await s.settle()
    for (let i = 0; i < 10; i++) await s.key("Down")
    await selected(s, "Extra")
    assert.doesNotMatch(await s.settle(), /\d+\. Extra|^\s*[↑↓]\s*$/m)
  }))

test("/permissions opens directly and persists the chosen mode", () =>
  journey("permissions-mode", {}, async (s) => {
    await openCommand(s, "permissions")
    await s.waitFor("Auto accept")
    await s.settle()
    await s.key("Down")
    await s.key("Enter")
    await s.settle()
    const mode = () => JSON.parse(readFileSync(pj(s.home, ".config/localcode-agent/cli.json"), "utf8")).session.permissions
    assert.equal(mode(), "autoaccept")
    await openCommand(s, "permissions")
    await s.waitFor("Auto accept")
    await s.settle()
    await s.key("Up")
    await s.key("Enter")
    await s.settle()
    assert.equal(mode(), "prompt")
  }))

test("downloaded community models stay in Community", () =>
  journey("community-installed", { mockArgs: ["--community-installed"] }, async (s) => {
    await openCommand(s, "models")
    await s.waitFor("Alpha Variant")
    assert.match(await s.settle(), /Community\s+Alpha Variant\s+Installed/)
  }))

test("failed Python discovery points to the local src module and a retry runs the tests", async () => {
  const dump = `/tmp/lce-import-${process.pid}.jsonl`
  wf(dump, "")
  await journey("python-import", { autoApprove: true, dump }, async (s) => {
    md(pj(s.ws, "src"))
    wf(pj(s.ws, "src", "example_local_module.py"), "value = 42\n")
    wf(pj(s.ws, "test_example.py"), `import unittest
from example_local_module import value
class Example(unittest.TestCase):
    def test_value(self):
        self.assertEqual(value, 42)
`)
    const result = () => JSON.stringify(readFileSync(dump, "utf8").trim().split("\n").map(JSON.parse)
      .filter(b => b.tools?.length).at(-1).messages.at(-1).content)
    await shellRun(s, "python3 -m unittest discover")
    assert.match(result(), /ModuleNotFoundError/)
    assert.match(result(), /PYTHONPATH=src/)
    await shellRun(s, "PYTHONPATH=src python3 -m unittest discover")
    // The first completion banner stays visible while the second turn runs.
    const deadline = Date.now() + 15000
    while (Date.now() < deadline && !result().includes("OK")) await new Promise(resolve => setTimeout(resolve, 50))
    assert.match(result(), /Ran 1 test/)
    assert.match(result(), /OK/)
    assert.doesNotMatch(result(), /ModuleNotFoundError/)
  })
})

test("Python write reports a misplaced continue to the model without executing the file", async () => {
  const dump = `/tmp/lce-compile-${process.pid}.jsonl`
  wf(dump, "")
  await journey("python-compile", { autoApprove: true, dump }, async (s) => {
    await s.waitFor("Ask anything")
    const content = "# a\n# b\ncontinue\n"
    await s.type("e2e-tool: " + JSON.stringify({ tool: "write", args: { path: "WS/update.py", content } }))
    await s.key("Enter")
    await s.waitFor("The command finished.", 30_000)
    assert.equal(readFileSync(pj(s.ws, "update.py"), "utf8"), content)
    const messages = readFileSync(dump, "utf8").trim().split("\n").map(JSON.parse)
      .filter(b => b.tools?.length).at(-1).messages
    assert.match(JSON.stringify(messages.filter(m => m.role === "tool")), /SyntaxError on line 3: .*continue/)
  })
})

// The empty composer paints before the model is selected on a cold start.
// Synchronize on both the ready model and the rendered input. Send Enter once.
async function submitReadyPrompt(s, text) {
  await s.waitFor("E2e Model")
  await s.waitFor("Ask anything")
  await s.type(text)
  await s.waitFor(text)
  await s.key("Enter")
}

test("/goal continues after a review, completes and clears", async () => {
  const dump = `/tmp/lce-goal-${process.pid}.jsonl`
  wf(dump, "")
  await journey("goal", { dump }, async (s) => {
    await submitReadyPrompt(s, "/goal goal fixture")
    await s.waitFor("goal met", 12000)
    const requests = readFileSync(dump, "utf8").trim().split("\n").map(JSON.parse)
    assert.ok(requests.some(r => r.tools?.length && JSON.stringify(r.messages).includes("Continue working toward the active goal")))
    await s.type("/goal")
    await s.waitFor(/\/goal\s+Work toward a goal/)
    await s.key("Enter")
    await s.waitFor("Clear goal", 3500)
    await s.waitFor("goal fixture")
    await s.key("Escape")
    await s.gone("Clear goal")
    await s.type("/goal clear")
    await s.key("Enter")
    await s.gone("goal met")
  })
})

test("/goal pauses on a blocker, edits the objective and resumes", () =>
  journey("goal-blocked", {}, async (s) => {
    await submitReadyPrompt(s, "/goal Check deployment")
    await s.waitFor("goal paused", 10000)
    await s.type("/goal edit")
    await s.key("Enter")
    await s.waitFor("/goal Check deployment")
    await s.key("Ctrl+c")
    await s.gone("/goal Check deployment")
    await s.type("/goal resume")
    await s.key("Enter")
    await s.waitFor(/Hello from the mock model[\s\S]*Hello from the mock model/)
    await s.waitFor("goal paused")
  }))

test("/goal pause takes effect while the model is replying", () =>
  journey("goal-pause", {}, async (s) => {
    await submitReadyPrompt(s, "/goal slow goal test")
    await s.waitFor("◎ goal")
    await s.type("/goal pause")
    await s.key("Enter")
    await s.waitFor("goal paused", 3000)
    await s.waitFor("Slow task finished")
    await s.type("/goal")
    await s.waitFor(/\/goal\s+Work toward a goal/)
    await s.key("Enter")
    await s.waitFor("Paused by the user")
    await s.waitFor("Resume goal")
  }))

test("a malformed websearch after a real tool gets one recovery without replaying its query", async () => {
  const dump = `/tmp/lce-recovery-${process.pid}.jsonl`
  wf(dump, "")
  await journey("recover-printed", { dump }, async (s) => {
    await submitReadyPrompt(s, "recover printed search")
    await s.waitFor("Recovered with existing evidence.", 9000)
    const requests = readFileSync(dump, "utf8").trim().split("\n").map(JSON.parse).filter(r => r.tools?.length)
    const recovery = requests.filter(r => JSON.stringify(r.messages.at(-1)).includes("printed a tool call"))
    assert.equal(recovery.length, 1)
    assert.doesNotMatch(JSON.stringify(recovery[0].messages), /UNSENT_FIXTURE/)
  })
})

test("empty unittest discovery reports missing verification across Python versions", async () => {
  const dump = `/tmp/lce-empty-check-${process.pid}.jsonl`
  wf(dump, "")
  await journey("empty-check", { autoApprove: true, dump }, async (s) => {
    await shellRun(s, "python3 -m unittest discover")
    const last = readFileSync(dump, "utf8").trim().split("\n").map(JSON.parse)
      .filter(b => b.tools?.length).at(-1).messages.at(-1)
    assert.match(JSON.stringify(last.content), /Ran 0 tests/)
    assert.match(JSON.stringify(last.content), /No tests ran/)
  })
})

test("all-skipped unittest discovery sends a verification warning to the model", async () => {
  const dump = `/tmp/lce-skipped-check-${process.pid}.jsonl`
  wf(dump, "")
  await journey("skipped-check", { autoApprove: true, dump }, async (s) => {
    wf(pj(s.ws, "test_example.py"), `import unittest
class Example(unittest.TestCase):
    @unittest.skip("optional dependency")
    def test_optional(self): pass
`)
    await shellRun(s, "python3 -m unittest discover")
    const last = readFileSync(dump, "utf8").trim().split("\n").map(JSON.parse)
      .filter(b => b.tools?.length).at(-1).messages.at(-1)
    assert.match(JSON.stringify(last.content), /OK \(skipped=1\)/)
    assert.match(JSON.stringify(last.content), /All tests were skipped/)
  })
})

test("independent file reads reach the model together in one follow-up", async () => {
  const dump = `/tmp/lce-read-group-${process.pid}.jsonl`
  wf(dump, "")
  await journey("read-group", { autoApprove: true, minimalContext: true, dump }, async (s) => {
    for (let i = 0; i < 3; i++) wf(pj(s.ws, `sample-${i}.txt`), `evidence-${i}\n` + "const value = 42;\n".repeat(50))
    await s.waitFor("auto E2e Model")
    await s.type("read three independent fixtures")
    await s.key("Enter")
    await s.waitFor("The command finished.", 30_000)
    const requests = readFileSync(dump, "utf8").trim().split("\n").map(JSON.parse).filter(b => b.tools?.length)
    assert.equal(requests.length, 2)
    const messages = requests[1].messages
    const calls = messages.find(m => m.tool_calls?.length).tool_calls
    assert.equal(calls.length, 3)
    for (const [i, call] of calls.entries()) {
      const result = messages.find(m => m.role === "tool" && m.tool_call_id === call.id)
      assert.ok(result && JSON.stringify(result.content).includes(`evidence-${i}`))
      assert.ok(result.content.startsWith(`Read file sample-${i}.txt, lines 1-51`))
    }
    const system = requests.map(r => r.messages.filter(m => m.role === "system"))
    assert.match(JSON.stringify(system[0]), /Group independent reads in one message/)
    assert.deepEqual(system[1], system[0])
    await s.type("summarize those fixtures")
    await s.key("Enter")
    await s.waitFor("Hello from the mock model.")
    const next = readFileSync(dump, "utf8").trim().split("\n").map(JSON.parse).filter(b => b.tools?.length).at(-1)
    assert.deepEqual(next.messages.slice(0, messages.length), messages)
  })
})

test("a numbered plan shares rounds with independent tools and verifies the edit", async () => {
  const dump = `/tmp/lce-plan-code-${process.pid}.jsonl`
  wf(dump, "")
  await journey("plan-code", { autoApprove: true, minimalContext: true, dump }, async (s) => {
    const project = pj(s.ws, "nested project")
    md(project)
    wf(pj(s.ws, "calc.py"), "# unrelated file")
    wf(pj(project, "calc.py"), "def add(a, b):\n    return a - b\n")
    wf(pj(project, "test_calc.py"), [
      "import unittest", "from calc import add", "class Arithmetic(unittest.TestCase):",
      "    def test_add(self):", "        self.assertEqual(add(3, 4), 7)", "        self.assertEqual(add(1, -2), -1)", "",
    ].join("\n"))
    await s.waitFor("auto E2e Model")
    await s.type("Fix addition in the numbered plan fixture and verify it")
    await s.key("Enter")
    await s.waitFor("Calculation verified.", 45_000)
    const requests = readFileSync(dump, "utf8").trim().split("\n").map(JSON.parse).filter(b => b.tools?.length)
    assert.equal(requests.length, 5)
    assert.match(JSON.stringify(requests[0].messages), /Working directory: \. \(workspace root\)/)
    assert.equal(JSON.stringify(requests[0].messages).split(s.ws).length - 1, 1)
    assert.match(JSON.stringify(requests[0].messages), /relative paths like src\/app.py/)
    assert.match(JSON.stringify(requests[0].messages), /relative workdir for subfolders/)
    assert.match(JSON.stringify(requests[0].messages), /short assertion for an uncovered failure case/)
    assert.equal(readFileSync(pj(s.ws, "calc.py"), "utf8"), "# unrelated file")
    assert.match(readFileSync(pj(project, "calc.py"), "utf8"), /return a \+ b/)
    const results = requests.at(-1).messages.filter(m => m.role === "tool").map(m => JSON.stringify(m.content))
    assert.equal(results.length, 7)
    assert.match(results[5], /Ran 1 test.*OK/)
    assert.match(results[0], /Inspect the existing calculation/)
    assert.match(results[2], /2\. \[>\] Correct the addition operator/)
    assert.doesNotMatch(results[2], /Inspect the existing calculation/)
    assert.match(results[4], /3\. \[>\] Verify the arithmetic tests/)
    assert.equal(results[6], JSON.stringify("0 open, 3 done."))
  })
})

test("empty Node discovery reports missing verification even with exit zero", async () => {
  const dump = `/tmp/lce-empty-node-${process.pid}.jsonl`
  wf(dump, "")
  await journey("empty-node", { autoApprove: true, dump }, async (s) => {
    await s.waitFor("auto E2e Model")
    await shellRun(s, "unset NODE_TEST_CONTEXT && node --test --test-reporter=tap")
    const last = readFileSync(dump, "utf8").trim().split("\n").map(JSON.parse)
      .filter(b => b.tools?.length).at(-1).messages.at(-1)
    assert.match(JSON.stringify(last.content), /# tests 0/)
    assert.match(JSON.stringify(last.content), /No tests ran/)
  })
})

// The prompt the server reads is a prefix it has cached; anything that rewrites earlier text makes it
// read the rest again. Request bodies are compared in the order the server renders them.
function bodies(dump) {
  return readFileSync(dump, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l)).filter((b) => b.tools?.length)
}
function rendered(body) {
  const [first, ...rest] = body.messages
  return first.role === "system" ? JSON.stringify(first) + JSON.stringify(body.tools) + rest.map((m) => JSON.stringify(m)).join("") : JSON.stringify(body.tools) + body.messages.map((m) => JSON.stringify(m)).join("")
}
function reuse(previous, next) {
  let n = 0
  while (n < previous.length && previous[n] === next[n]) n++
  return n / previous.length
}
const bigSteps = (from) => "e2e-steps: " + JSON.stringify([
  { tool: "shell", args: { command: `seq ${from} ${from + 700}`, description: "numbers" } },
  { tool: "shell", args: { command: `seq ${from + 1000} ${from + 1600}`, description: "more" }, delay: 3 },
  { tool: "read", args: { path: "a.py" }, delay: 3 },
])

test("follow-up messages and a message typed mid-turn keep the cached prompt prefix", async () => {
  const dump = `/tmp/lce-prefix-${process.pid}.jsonl`
  wf(dump, "")
  await journey("prefix-reuse", { autoApprove: true, dump }, async (s) => {
    await s.waitFor("auto E2e Model")
    await s.type(bigSteps(1))
    await s.key("Enter")
    // Typed while the second step runs: it joins the running turn.
    for (let i = 0; i < 100 && bodies(dump).length < 2; i++) await new Promise((r) => setTimeout(r, 100))
    await s.type("e2e-steer also check the readme")
    await s.key("Enter")
    await s.waitFor("Steps finished.", 40_000)
    for (const text of ["what changed?", "and why?"]) {
      await s.settle()
      await s.type(text)
      await s.key("Enter")
      for (let i = 0; i < 100 && !(await s.screen()).includes("Hello from the mock"); i++) await new Promise((r) => setTimeout(r, 100))
    }
    await s.waitFor("Hello from the mock")
    await s.settle()
    const calls = bodies(dump).map(rendered)
    assert.ok(calls.length >= 6, `requests: ${calls.length}`)
    for (let i = 1; i < calls.length; i++) assert.equal(reuse(calls[i - 1], calls[i]), 1, `request ${i + 1} rewrote earlier text`)
    // LocalCode wrote nothing of its own into the project.
    const own = readdirSync(s.ws).filter((name) => ![".git", "README.md", "a.py"].includes(name))
    assert.deepEqual(own, [])
  })
})

test("a passing subset leaves the full suite unresolved until repair", async () => {
  const dump = `/tmp/lce-coverage-${process.pid}.jsonl`
  wf(dump, "")
  await journey("test-selection", { autoApprove: true, dump }, async (s) => {
    wf(pj(s.ws, "test_add.py"), [
      "import unittest", "from a import add", "class Add(unittest.TestCase):",
      "    def test_zero(self): self.assertEqual(add(2, 0), 2)",
      "    def test_negative(self): self.assertEqual(add(2, -1), 1)", "",
    ].join("\n"))
    wf(pj(s.ws, "a.py"), "def add(a, b): return a - b\n")
    const run = (target) => ({ tool: "shell", args: { command: "python3 -B -m unittest " + target, description: "Check addition" } })
    await s.waitFor("auto E2e Model")
    await s.type("e2e-steps: " + JSON.stringify([
      run("test_add"), run("test_add.Add.test_zero"),
      { tool: "read", args: { path: "a.py" } },
      { tool: "edit", args: { path: "a.py", oldString: "a - b", newString: "a + b" } },
      run("test_add"),
    ]))
    await s.key("Enter")
    await s.waitFor("Steps finished.", 40_000)
    const results = bodies(dump).at(-1).messages.filter(m => m.role === "tool").map(m => JSON.stringify(m.content))
    assert.match(results[0], /AssertionError/)
    assert.match(results[1], /Ran 1 test.*OK.*Earlier test failure still unresolved/)
    assert.match(results[4], /Ran 2 tests.*OK/)
    assert.doesNotMatch(results[4], /unresolved/)
  })
})

test("manual compaction keeps the previous coding request prefix with abbreviated reads", async () => {
  const { mkdtempSync, rmSync } = await import("node:fs")
  const { tmpdir } = await import("node:os")
  const dir = mkdtempSync(pj(tmpdir(), "lce-compact-"))
  const dump = pj(dir, "requests.jsonl")
  wf(dump, "")
  const files = Object.fromEntries([20, 130, 130].map((n, i) =>
    [`sample-${i}.txt`, ("xyz".repeat(27) + "\n").repeat(n)]))
  try {
    await journey("summary-prefix", { autoApprove: true, minimalContext: true, files, dump }, async (s) => {
      const requests = () => readFileSync(dump, "utf8").split("\n").slice(0, -1).map(JSON.parse).filter(b => b.tools?.length)
      const waitRequest = async (matches) => {
        for (let i = 0; i < 200; i++) {
          const found = requests().find(matches)
          if (found) return found
          await new Promise(resolve => setTimeout(resolve, 100))
        }
        assert.fail("Expected model request did not arrive")
      }
      await submitReadyPrompt(s, "read three independent fixtures")
      await s.waitFor("The command finished.")
      for (const turn of ["first followup", "second followup"]) {
        await s.type(turn)
        await s.waitFor(turn)
        await s.key("Enter")
        await waitRequest(r => JSON.stringify(r.messages.at(-1)).includes(turn))
        await s.settle()
      }
      const before = requests().at(-1)
      const sizes = before.messages.filter(m => m.role === "tool").map(m => JSON.stringify(m.content).length)
      assert.equal(sizes.filter(n => n > 1000).length, 1)
      assert.equal(sizes.filter(n => n < 1000).length, 2)
      await openCommand(s, "compact")
      const summary = await waitRequest(r => JSON.stringify(r.messages).includes("Summary guidance from LocalCode"))
      assert.deepEqual(summary.tools, before.tools)
      assert.deepEqual(summary.messages.slice(0, before.messages.length), before.messages)
    })
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test("a test read exposes the local Python import root before the first check", async () => {
  const dump = `/tmp/lce-python-root-${process.pid}.jsonl`
  wf(dump, "")
  await journey("python-root", { autoApprove: true, minimalContext: true, dump }, async (s) => {
    md(pj(s.ws, "src"))
    md(pj(s.ws, "tests"))
    wf(pj(s.ws, "src", "example_local.py"), "value = 42\n")
    wf(pj(s.ws, "tests", "test_value.py"), "import unittest\nfrom example_local import value\nclass Example(unittest.TestCase):\n    def test_value(self):\n        self.assertEqual(value, 42)\n")
    const result = () => JSON.stringify(readFileSync(dump, "utf8").trim().split("\n").map(JSON.parse)
      .filter(b => b.tools?.length).at(-1).messages.at(-1).content)
    await submitReadyPrompt(s, 'e2e-tool: {"tool":"read","args":{"path":"tests/test_value.py"}}')
    await s.waitFor("The command finished.")
    assert.match(result(), /2: from example_local import value/)
    assert.match(result(), /PYTHONPATH=src/)
    await shellRun(s, "PYTHONPATH=src python3 -m unittest discover -s tests")
    const deadline = Date.now() + 15000
    while (Date.now() < deadline && !result().includes("OK")) await new Promise(resolve => setTimeout(resolve, 50))
    assert.match(result(), /Ran 1 test/)
    assert.match(result(), /OK/)
    assert.doesNotMatch(result(), /ModuleNotFoundError/)
  })
})
