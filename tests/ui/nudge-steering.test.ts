import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import LocalcodePluginDefault, { missingCitations } from "../../src/localcode/ui/plugin/localcode";
import { toolErrorText } from "../../src/localcode/ui/plugin/context";

const Plugin = LocalcodePluginDefault as any;
const { PLATEAU_NUDGE_AFTER, isShallowCheck, isBrowserDeliverable, unfilteredCommand, shellTimeoutMs } = Plugin;
type ToolEvent = { tool: string; args: any; output?: string; metadata?: any };

const dirs: string[] = [];
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });
const tempDir = (prefix: string) => { const d = mkdtempSync(join(tmpdir(), prefix)); dirs.push(d); return d; };

async function boot() {
  const prompts: string[] = [];
  const client: any = { session: { prompt: async (o: any) => { prompts.push(o.body.parts[0].text); return {}; }, abort: async () => ({}) } };
  delete process.env.LOCALCODE_AUTO_CHECK;
  const dir = tempDir("steering-");
  const hooks: any = await Plugin({ client, directory: dir });
  const sid = "ses_1";
  let n = 0;
  const toolRound = async (ev: ToolEvent) => {
    await hooks["tool.execute.after"]({ tool: ev.tool, sessionID: sid, args: ev.args }, { output: ev.output ?? "", metadata: ev.metadata ?? {} });
    await hooks.event({ event: { type: "message.part.updated", properties: { part: { id: `p${++n}`, type: "step-finish", sessionID: sid } } } });
  };
  const userMessage = (text: string) => hooks["chat.message"]({ sessionID: sid }, { parts: [{ type: "text", text }] });
  const idle = () => hooks.event({ event: { type: "session.idle", properties: { sessionID: sid } } });
  const setTodos = (todos: any[]) => hooks.event({ event: { type: "todo.updated", properties: { todos } } });
  const before = async (tool: string, args: any) => { const output = { args }; await hooks["tool.execute.before"]({ tool, sessionID: sid }, output); return output.args; };
  const event = (e: any) => hooks.event({ event: e });
  return { dir, prompts, toolRound, userMessage, idle, setTodos, before, event };
}
const tick = () => new Promise((r) => setTimeout(r, 0));
const edit = (filePath: string): ToolEvent => ({ tool: "edit", args: { filePath, oldString: "a", newString: "b" } });
const bash = (command: string, exit = 0): ToolEvent => ({ tool: "bash", args: { command }, output: "", metadata: { exit } });

test("after the plateau breaker says finish, no todo or verification nudge contradicts it", async () => {
  const h = await boot();
  await h.userMessage("make a browser game in index.html");
  const page = join(h.dir, "index.html");
  writeFileSync(page, "<html><script>let x = 1</script></html>\n");
  await h.setTodos([{ content: "Write the game", status: "completed" }, { content: "Test and verify", status: "pending" }]);
  await h.toolRound(edit(page));
  for (let i = 0; i < PLATEAU_NUDGE_AFTER; i++) await h.toolRound(edit(page));
  await tick();
  expect(h.prompts).toHaveLength(1);
  expect(h.prompts[0]).toContain("No new progress");
  await h.idle();
  await h.idle();
  expect(h.prompts).toHaveLength(1);
  expect(h.prompts.join("\n")).not.toContain("continue now with");
  expect(h.prompts.join("\n")).not.toContain("smallest relevant existing check");
});

test("a page 'verified' with only a syntax check or grep is sent back once for a real run", async () => {
  const h = await boot();
  await h.userMessage("make a browser game");
  const page = join(h.dir, "index.html");
  writeFileSync(page, "<html><script src=game.js></script></html>\n");
  await h.toolRound({ tool: "write", args: { filePath: page, content: "<html></html>" } });
  await h.idle();
  expect(h.prompts).toHaveLength(1);
  expect(h.prompts[0]).toContain("smallest relevant existing check");
  expect(h.prompts[0]).toContain("syntax check, grep or file read is not verification");
  await h.toolRound(bash("node --check game.js"));
  await h.toolRound({ tool: "grep", args: { pattern: "canvas" }, output: "index.html:1" });
  await h.idle();
  expect(h.prompts).toHaveLength(2);
  expect(h.prompts[1]).toContain("does not verify a page");
  expect(h.prompts[1]).toContain("do not call it verified");
  await h.idle();
  expect(h.prompts).toHaveLength(2);
});

test("a page that was actually served and fetched is not sent back; non-browser work keeps the plain nudge", async () => {
  const h = await boot();
  await h.userMessage("make a page");
  const page = join(h.dir, "index.html");
  writeFileSync(page, "<html></html>\n");
  await h.toolRound({ tool: "write", args: { filePath: page, content: "<html></html>" } });
  await h.idle();
  await h.toolRound(bash("node --check game.js"));
  await h.toolRound(bash("python3 -m http.server 8000 > /dev/null 2>&1 & sleep 1 && curl -s localhost:8000/index.html"));
  await h.idle();
  expect(h.prompts).toHaveLength(1);

  const g = await boot();
  await g.userMessage("fix the function");
  const file = join(g.dir, "calc.py");
  writeFileSync(file, "def add(a, b):\n    return a + b\n");
  await g.toolRound({ tool: "write", args: { filePath: file, content: "x" } });
  await g.idle();
  expect(g.prompts[0]).not.toContain("browser");
  await g.toolRound(bash("python3 -m py_compile calc.py"));
  await g.idle();
  expect(g.prompts).toHaveLength(1);
});

test("shallow checks and browser deliverables are recognised", () => {
  for (const c of ["node --check game.js", "node -c a.js && grep -n canvas index.html", "cat index.html | head -20", "ls -la", "python3 -m py_compile x.py"]) expect(isShallowCheck(c)).toBe(true);
  for (const c of ["npm test", "node game.test.js", "curl -s localhost:8000", "npx playwright test", "python3 -m pytest", "node --check a.js && node a.js"]) expect(isShallowCheck(c)).toBe(false);
  const d = tempDir("browser-");
  writeFileSync(join(d, "index.html"), "<html></html>");
  writeFileSync(join(d, "game.js"), "");
  const lib = tempDir("lib-");
  writeFileSync(join(lib, "util.js"), "");
  expect(isBrowserDeliverable([join(d, "index.html")])).toBe(true);
  expect(isBrowserDeliverable([join(d, "game.js")])).toBe(true);
  expect(isBrowserDeliverable([join(lib, "util.js")])).toBe(false);
  expect(isBrowserDeliverable(["/p/app.py"])).toBe(false);
});

test("the citation nudge says it is an automatic check the user never saw", async () => {
  const directory = tempDir("cites-");
  const prompts: any[] = [];
  const hooks = await Plugin({ directory, client: { session: { prompt: async (p: any) => { prompts.push(p); } }, tui: { showToast: async () => {} } } });
  await hooks["chat.message"]({ sessionID: "s", agent: "build" }, { parts: [{ type: "text", text: "Where is the port set?" }] });
  await hooks.event({ event: { type: "message.part.updated", properties: { part: { sessionID: "s", type: "text", text: "src/nope.py:12" } } } });
  await hooks.event({ event: { type: "session.idle", properties: { sessionID: "s" } } });
  expect(prompts).toHaveLength(1);
  const text = prompts[0].body.parts[0].text;
  expect(text).toContain("automatic check by LocalCode, not from the user");
  expect(text).toContain("Do not reply to it");
  // The answer is on screen already: only the correction is asked for, never the whole answer again.
  expect(text).toContain("do not write it again");
});

test("output paths outside the project and files still to be made are not called made-up citations", async () => {
  const dir = tempDir("cites-out-");
  const home = tempDir("home-");
  expect(await missingCitations(dir, "I can save the capture to ~/Desktop/screenshot.png for you.", home)).toEqual([]);
  expect(await missingCitations(dir, "Output goes to /var/tmp/nowhere-xyz/report.pdf", home)).toEqual([]);
  expect(await missingCitations(dir, "I will create src/brand_new.py with the parser.", home)).toEqual([]);
  expect(await missingCitations(dir, "It would write the results in out/data.json", home)).toEqual([]);
  // Still caught: a made-up project file, and an outside location cited with a line number.
  expect(await missingCitations(dir, "The parser lives in src/parser.py", home)).toEqual(["src/parser.py"]);
  expect(await missingCitations(dir, "/proc/pid/status:176-190", home)).toEqual(["/proc/pid/status"]);
});

test("a shell timeout under 1000 is read as seconds", async () => {
  expect(shellTimeoutMs(120)).toBe(120_000);
  expect(shellTimeoutMs("30")).toBe(30_000);
  expect(shellTimeoutMs(0.5)).toBe(500);
  expect(shellTimeoutMs(120_000)).toBeUndefined();
  expect(shellTimeoutMs(undefined)).toBeUndefined();
  const h = await boot();
  await h.userMessage("build it");
  expect((await h.before("bash", { command: "make", timeout: 120 })).timeout).toBe(120_000);
  expect((await h.before("bash", { command: "make", timeout: 300_000 })).timeout).toBe(300_000);
  expect((await h.before("bash", { command: "make" })).timeout).toBeUndefined();
});

test("a refused piped check names the exact unpiped command to run", async () => {
  expect(unfilteredCommand("npm run build 2>&1 | tail -40")).toBe("npm run build 2>&1");
  expect(unfilteredCommand("cd app && npm test 2>&1 | head -50 && echo done")).toBe("cd app && npm test 2>&1 && echo done");
  expect(unfilteredCommand("pytest -q | grep -v PASS | tail -5")).toBe("pytest -q");
  const h = await boot();
  await h.userMessage("check it");
  let message = "";
  // A plain `| tail -40` is run with pipefail instead (checkPipeline); a form too complex to rewrite is refused.
  try { await h.before("bash", { command: "npm run build 2>&1 | tail -f" }); } catch (e: any) { message = e.message; }
  expect(message).toContain("Run exactly this instead, without piping: npm run build 2>&1\n");
  const text = toolErrorText("shell", { type: "unknown", message }, { command: "npm run build 2>&1 | tail -f" });
  expect(text).toStartWith("The shell call was refused: this runs the project check through head, tail or another output filter");
  expect(text).toContain("npm run build 2>&1");
  expect(text).not.toContain("—");
  expect(toolErrorText("shell", { type: "unknown", message: `Error: ${message}` })).toStartWith("The shell call was refused:");
});

test("a server started with background: true is let through; a foreground one is steered to background: true", async () => {
  const h = await boot();
  await h.userMessage("run the app");
  const args = await h.before("bash", { command: "cd /p/frontend && npm run dev", background: true });
  expect(args.background).toBe(true);
  let message = "";
  try { await h.before("bash", { command: "cd /p/frontend && npm run dev" }); } catch (e: any) { message = e.message; }
  expect(message).toContain("starts a server that never exits");
  expect(message).toContain('"background":true');
  expect(message).toContain('{"command":"cd /p/frontend && npm run dev","background":true}');
  expect(message).not.toContain("nohup cd");
});

test("ticking off the last todo with unchecked changes asks for the check before the final answer, once", async () => {
  const h = await boot();
  await h.userMessage("build a snake game");
  const file = join(h.dir, "game.py");
  writeFileSync(file, "print('snake')\n");
  await h.toolRound(edit(file));
  await h.toolRound({ tool: "todowrite", args: { todos: [{ content: "Write game", status: "in_progress" }, { content: "Test", status: "pending" }] } });
  await tick();
  expect(h.prompts).toHaveLength(0);
  await h.toolRound({ tool: "todowrite", args: { todos: [{ content: "Write game", status: "completed" }, { content: "Test", status: "completed" }] } });
  await tick();
  expect(h.prompts).toHaveLength(1);
  expect(h.prompts[0]).toContain("Before you write your final answer");
  expect(h.prompts[0]).toContain("smallest relevant existing check");
  // The model checks and answers: the idle path does not ask again.
  await h.toolRound(bash("python3 game.py"));
  await h.idle();
  expect(h.prompts).toHaveLength(1);
});

test("a plan ticked off after a passing check, or after looking at the page, is not sent back", async () => {
  const h = await boot();
  await h.userMessage("fix it");
  const file = join(h.dir, "calc.py");
  writeFileSync(file, "x = 1\n");
  await h.toolRound(edit(file));
  await h.toolRound(bash("python3 -m pytest -q"));
  await h.toolRound({ tool: "todowrite", args: { todos: [{ content: "Fix", status: "completed" }] } });
  await h.idle();
  expect(h.prompts).toHaveLength(0);

  const g = await boot();
  await g.userMessage("make a page");
  const page = join(g.dir, "index.html");
  writeFileSync(page, "<html></html>\n");
  await g.toolRound({ tool: "write", args: { filePath: page, content: "<html></html>" } });
  await g.toolRound(bash("chrome-headless-shell --no-sandbox --user-data-dir=.hp --screenshot=page.png http://localhost:5173"));
  await g.toolRound({ tool: "todowrite", args: { todos: [{ content: "Page", status: "completed" }] } });
  await g.idle();
  expect(g.prompts).toHaveLength(0);
  // A window screenshot counts too, but only until the next change.
  const k = await boot();
  await k.userMessage("make a page");
  const kpage = join(k.dir, "index.html");
  writeFileSync(kpage, "<html></html>\n");
  await k.toolRound({ tool: "write", args: { filePath: kpage, content: "<html></html>" } });
  await k.toolRound({ tool: "computer_get_window_state", args: { pid: 1, window_id: 2 }, output: "image" });
  await k.toolRound({ tool: "write", args: { filePath: kpage, content: "<html><body></body></html>" } });
  await k.toolRound({ tool: "todowrite", args: { todos: [{ content: "Page", status: "completed" }] } });
  await tick();
  expect(k.prompts).toHaveLength(1);
  expect(k.prompts[0]).toContain("open the page with `open <url>` and take a screenshot");
});

test("a check asked for after the answer is shown says to start by saying it is checking, not a second summary", async () => {
  const h = await boot();
  await h.userMessage("build a snake game");
  const file = join(h.dir, "game.py");
  writeFileSync(file, "print('snake')\n");
  await h.toolRound(edit(file));
  await h.event({ type: "message.part.updated", properties: { part: { type: "text", sessionID: "ses_1", text: "Your Snake game is ready!" } } });
  await h.idle();
  expect(h.prompts).toHaveLength(1);
  expect(h.prompts[0]).toContain("Your answer is already shown to the user");
  expect(h.prompts[0]).toContain("Begin your reply with one short line saying you are checking the work");
  expect(h.prompts[0]).toContain("Do not repeat your summary");
});

test("a follow-up sent after the answer asks for what is new, not for the answer again", async () => {
  const h = await boot();
  await h.userMessage("add an export button to the page");
  writeFileSync(join(h.dir, "notes.md"), "x\n");
  await h.setTodos([{ content: "Add the button", status: "in_progress" }]);
  await h.toolRound(bash("ls"));
  await h.event({ type: "message.part.updated", properties: { part: { sessionID: "ses_1", type: "text", text: "The export button is in place and downloads a CSV." } } });
  await h.idle();
  expect(h.prompts).toHaveLength(1);
  expect(h.prompts[0]).toContain("unfinished todo");
  expect(h.prompts[0]).toContain("already shown to the user: do not write it again");
});
