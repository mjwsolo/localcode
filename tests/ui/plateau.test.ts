import { describe, expect, test } from "bun:test";
import LocalcodePluginDefault, { emptySuiteHint } from "../../src/localcode/ui/plugin/localcode";
type ToolEvent = { tool: string; args: any; output?: string; metadata?: any };
const { PLATEAU_MIN_ROUND, PLATEAU_NUDGE_AFTER, PLATEAU_STOP_AFTER, PLATEAU_PASS_GRACE, PLATEAU_STOP_DENIALS, PLATEAU_VERIFY_ROUNDS, verifiesWork, PlateauTracker, checkPassed, editedPaths, failureSignatures, isCheckCommand, isTempPath, newProgressMemory, plateauNudgeText, progressOf } = LocalcodePluginDefault as any;

const edit = (filePath: string): ToolEvent => ({ tool: "edit", args: { filePath, oldString: "a", newString: "b" } });
const write = (filePath: string): ToolEvent => ({ tool: "write", args: { filePath, content: "x" } });
const read = (filePath: string): ToolEvent => ({ tool: "read", args: { filePath } });
const grep = (): ToolEvent => ({ tool: "grep", args: { pattern: "x" } });
const check = (output: string, exit: number, command = "npm test"): ToolEvent => ({ tool: "bash", args: { command }, output, metadata: { exit } });
const todo = (done: number, open = 1): ToolEvent => ({
  tool: "todowrite",
  args: { todos: [...Array(done).fill({ content: "d", status: "completed" }), ...Array(open).fill({ content: "o", status: "pending" })] },
});

const FAIL_A = "\x1b[31m✕ adds numbers\x1b[0m\n  ● Calculator › adds numbers\n    AssertionError: expected 3 to equal 4\n      at Object.<anonymous> (/home/u/proj/src/calc.test.ts:12:5)";
const FAIL_B = "✕ divides\n  ● Calculator › divides\n    Error: division by zero\n";

describe("isCheckCommand", () => {
  test("recognises the project's own checks in program position", () => {
    for (const c of ["npm test", "npm run build", "pnpm typecheck", "yarn lint", "bun test", "npx tsc --noEmit", "tsc -p .", "vitest run",
      "jest src", "pytest -q", "python3 -m pytest tests", "pyright", "mypy .", "cargo test", "cargo check", "go test ./...", "cd app && npm run build"]) {
      expect(isCheckCommand(c)).toBe(true);
    }
  });
  test("ignores reads, installs and mentions", () => {
    for (const c of ["cat package.json", "npm install jest", "grep -r tsc src", "echo pytest", "ls tests", "git status", "npm run dev"]) {
      expect(isCheckCommand(c)).toBe(false);
    }
  });
});

describe("isTempPath / editedPaths", () => {
  test("a project under tmp still has real deliverables", () => {
    expect(isTempPath("/private/tmp/project/app.py", "/private/tmp/project")).toBe(false);
    expect(isTempPath("app.py", "/private/tmp/project")).toBe(false);
    expect(isTempPath("/private/tmp/project/node_modules/a.js", "/private/tmp/project")).toBe(true);
    expect(isTempPath("/private/tmp/project-scratch/a.py", "/private/tmp/project")).toBe(true);
    expect(progressOf(write("/private/tmp/project/app.py"), newProgressMemory(), "/private/tmp/project")).toBeTruthy();
  });
  test("temp dirs are excluded", () => {
    expect(isTempPath("/tmp/scratch.ts")).toBe(true);
    expect(isTempPath("/private/tmp/x/y.ts")).toBe(true);
    expect(isTempPath("/var/folders/ab/T/z.py")).toBe(true);
    expect(isTempPath("/proj/node_modules/x/index.js")).toBe(true);
    expect(isTempPath("/proj/.localcode-agent/plugins/localcode.ts")).toBe(true);
    expect(isTempPath("/proj/src/tmpfile.ts")).toBe(false);
    expect(isTempPath("/proj/src/app.ts")).toBe(false);
  });
  test("edit/write/apply_patch paths are extracted; reads are not edits", () => {
    expect(editedPaths(edit("/p/a.ts"))).toEqual(["/p/a.ts"]);
    expect(editedPaths(write("/p/b.ts"))).toEqual(["/p/b.ts"]);
    expect(editedPaths({ tool: "apply_patch", args: {}, metadata: { files: [{ filePath: "/p/c.ts" }, { filePath: "/p/d.ts" }] } })).toEqual(["/p/c.ts", "/p/d.ts"]);
    expect(editedPaths(read("/p/a.ts"))).toEqual([]);
  });
});

describe("failureSignatures", () => {
  test("strips ANSI, directories, numbers and stack frames; is order independent", () => {
    const a = failureSignatures(FAIL_A);
    expect(a.length).toBeGreaterThan(0);
    for (const s of a) { expect(s).not.toMatch(/\x1b/); expect(s).not.toMatch(/\/home\//); expect(s).not.toMatch(/\d/); }
    expect(a.some((s) => s.includes("AssertionError: expected N to equal N"))).toBe(true);
    const shuffled = FAIL_A.split("\n").reverse().join("\n");
    expect(failureSignatures(shuffled)).toEqual(a);
  });
  test("different line numbers give the same signature", () => {
    expect(failureSignatures("FAILED tests/test_x.py::test_a - AssertionError: 1 != 2"))
      .toEqual(failureSignatures("FAILED tests/test_x.py::test_a - AssertionError: 7 != 9"));
  });
  test("clean output has no signatures", () => {
    expect(failureSignatures("✓ 12 tests passed\nDone in 1.2s")).toEqual([]);
  });
});

describe("checkPassed", () => {
  test("uses the exit code when present, output otherwise", () => {
    expect(checkPassed(check("ok", 0))).toBe(true);
    expect(checkPassed(check("✓ all good", 1))).toBe(false);
    expect(checkPassed({ tool: "bash", args: { command: "npm test" }, output: "✓ all good" })).toBe(true);
    expect(checkPassed({ tool: "bash", args: { command: "npm test" }, output: FAIL_A })).toBe(false);
  });
});

test("recognizes the release trial's prefixed unittest command and its actual outcome", () => {
  const mem = newProgressMemory();
  const command = "cd repo && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m unittest discover -s tests -v";
  progressOf(check("ModuleNotFoundError", 1, command), mem);
  expect(mem.lastCheckPassed).toBe(false);
  progressOf(check("Ran 2 tests. OK", 0, command), mem);
  expect(mem.lastCheckPassed).toBe(true);
  expect(checkPassed({ tool: "bash", args: { command }, output: "Permission denied", metadata: { error: true } })).toBe(false);
  expect(isCheckCommand("echo PYTHONPATH=src python -m unittest")).toBe(false);
});

test("inspection and masked exits cannot discharge a pending verification", () => {
  for (const command of [
    "pytest --collect-only -q", "pytest --collectonly", "pytest --co", "pytest -h",
    "cd repo && uv run pytest --version", "npx tsc --showConfig",
    "npm test -- --listTests", "cargo test --help", "make test --dry-run",
    "pytest || true", "npm test || :", "python3 -m unittest -v || true",
    "pytest || echo failed", "true || pytest", "npm test; echo done",
    "npm test && npm run build; git status", "pytest\necho done",
    "pytest & wait", "pytest | sort", "pytest | python3 summarize.py",
    "pytest; npm test", "echo 'ok; pytest'",
  ]) {
    const ev = check("1 test collected", 0, command);
    const mem = newProgressMemory();
    expect(checkPassed(ev)).toBe(false);
    expect(progressOf(ev, mem)).toBeNull();
    expect(mem.lastCheckPassed).toBeNull();
    progressOf(check("FAILED", 1, "pytest"), mem);
    progressOf(ev, mem);
    expect(mem.lastCheckPassed).toBe(false);
  }
  for (const command of [
    "pytest --version && pytest -q", "python3.13 -B -m unittest discover",
    "uv run python -I -B -m pytest", "npx tsc --noEmit", "go test ./...",
    "pytest tests/test_version.py", "pytest -q && echo done",
    "cd repo; pytest -q 2>&1", "pytest -k 'x;y' && echo 'a || b'",
    `npm test -- --testNamePattern="one|two"`, "pytest; ", "pytest &&\n npm test",
  ]) {
    expect(checkPassed(check("ok", 0, command))).toBe(true);
  }
});

describe("progressOf", () => {
  test("new edit revisions are progress, repeated revisions and temp paths are not", () => {
    const mem = newProgressMemory();
    expect(progressOf(edit("/p/a.ts"), mem)).toBeTruthy();
    expect(progressOf(edit("/p/a.ts"), mem)).toBeNull();
    expect(progressOf(write("/p/a.ts"), mem)).toBeTruthy();
    expect(progressOf(write("/p/b.ts"), mem)).toBeTruthy();
    expect(progressOf(write("/tmp/x.ts"), mem)).toBeNull();
  });
  test("reads and greps are never progress", () => {
    const mem = newProgressMemory();
    expect(progressOf(read("/p/a.ts"), mem)).toBeNull();
    expect(progressOf(grep(), mem)).toBeNull();
    expect(progressOf({ tool: "bash", args: { command: "ls -la" }, output: "x", metadata: { exit: 0 } }, mem)).toBeNull();
  });
  test("checks: first pass, pass-after-fail, shrinking or new failures are progress; identical failures and repeat passes are not", () => {
    const mem = newProgressMemory();
    expect(progressOf(check(FAIL_A, 1), mem)).toBeTruthy();          // never-seen failure
    expect(progressOf(check(FAIL_A, 1), mem)).toBeNull();            // identical failure
    expect(progressOf(check(FAIL_A + "\n" + FAIL_B, 1), mem)).toBeTruthy(); // new signature (grew, but new)
    expect(progressOf(check(FAIL_B, 1), mem)).toBeTruthy();          // failure set shrank
    expect(progressOf(check(FAIL_B, 1), mem)).toBeNull();
    expect(progressOf(check("all passed", 0), mem)).toBeTruthy();    // pass after failing
    expect(progressOf(check("all passed", 0), mem)).toBeNull();      // passing again
    expect(progressOf(check(FAIL_A, 1), mem)).toBeNull();            // old failure again after a pass: seen before, not smaller than 0? count rose, sig known
    expect(progressOf(check("ok", 0), mem)).toBeTruthy();            // pass after failing again
  });
  test("first-ever passing check is progress", () => {
    const mem = newProgressMemory();
    expect(progressOf(check("ok", 0), mem)).toBeTruthy();
    expect(progressOf(check("ok", 0), mem)).toBeNull();
  });
  test("todowrite is progress only when the completed count rises", () => {
    const mem = newProgressMemory();
    expect(progressOf(todo(0, 3), mem)).toBeNull();
    expect(progressOf(todo(1, 2), mem)).toBeTruthy();
    expect(progressOf(todo(1, 2), mem)).toBeNull();
    expect(progressOf(todo(1, 5), mem)).toBeNull();
    expect(progressOf(todo(2, 4), mem)).toBeTruthy();
  });
});

/** Run `n` no-progress tool rounds (reads, or re-edits of a known path), returning decisions. */
/** A tracker that has already seen the calls these tests repeat (grep, read, the check): the one novel round is spent. */
function primed(path = "/p/a.ts") {
  const t = new PlateauTracker();
  t.observe(grep()); t.observe(read(path)); t.observe(check("ok", 0)); t.endRound();
  return t;
}
function stall(t: PlateauTracker, n: number, path = "/p/a.ts") {
  const out: string[] = [];
  for (let i = 0; i < n; i++) {
    t.observe(i % 2 ? read(path) : t.mem.changedPaths.has(path) ? edit(path) : grep());
    out.push(t.endRound());
  }
  return out;
}

describe("PlateauTracker thresholds", () => {
  test("steps without tools are not rounds", () => {
    const t = new PlateauTracker();
    expect(t.endRound()).toBe("none");
    expect(t.round).toBe(0);
  });
  test("progress rounds reset the counter", () => {
    const t = new PlateauTracker();
    t.observe(edit("/p/a.ts"));
    expect(t.endRound()).toBe("none");
    stall(t, 5);
    t.observe(write("/p/new.ts")); expect(t.endRound()).toBe("none");
    expect(t.noProgress).toBe(0);
    expect(stall(t, PLATEAU_NUDGE_AFTER - 1).every((d) => d === "none")).toBe(true);
  });
  test("never acts before round 4; nudges once at 6 consecutive no-progress rounds", () => {
    const t = new PlateauTracker();
    stall(t, 2); // the calls it will repeat
    t.observe(edit("/p/a.ts")); t.endRound(); // progress
    const d = stall(t, PLATEAU_NUDGE_AFTER);
    expect(d.slice(0, -1).every((x) => x === "none")).toBe(true);
    expect(d.at(-1)).toBe("nudge");
    expect(t.round).toBe(3 + PLATEAU_NUDGE_AFTER);
    expect(t.round).toBeGreaterThanOrEqual(PLATEAU_MIN_ROUND);
  });
  test("a tracker that only repeats itself still waits for the 6th no-progress round (>= round 4)", () => {
    const t = primed();
    const d = stall(t, PLATEAU_NUDGE_AFTER);
    expect(d.indexOf("nudge")).toBe(PLATEAU_NUDGE_AFTER - 1);
  });
  test("after the nudge, 8 further no-progress rounds stop; progress in between resets", () => {
    const t = primed();
    stall(t, PLATEAU_NUDGE_AFTER);
    expect(t.nudged).toBe(true);
    stall(t, 3);
    t.observe(write("/p/fresh.ts")); expect(t.endRound()).toBe("none");
    expect(stall(t, PLATEAU_NUDGE_AFTER).at(-1)).toBe("nudge");
    const d = stall(t, PLATEAU_STOP_AFTER);
    expect(d.slice(0, -1).every((x) => x === "none")).toBe(true);
    expect(d.at(-1)).toBe("stop");
    expect(t.stopped).toBe(true);
    // once stopped the tracker is inert
    t.observe(edit("/p/a.ts")); expect(t.endRound()).toBe("none");
  });
  test("no second nudge: after the first nudge the only outcome is stop", () => {
    const t = primed();
    stall(t, PLATEAU_NUDGE_AFTER);
    const d = stall(t, PLATEAU_STOP_AFTER);
    expect(d.filter((x) => x === "nudge")).toHaveLength(0);
    expect(d.at(-1)).toBe("stop");
  });
  test("a check that passed within the last 2 rounds converts the stop into a finish-now nudge and 3 more rounds", () => {
    const t = new PlateauTracker();
    t.observe(grep()); t.observe(read("/p/a.ts")); t.endRound();   // primed, but no check yet
    stall(t, PLATEAU_NUDGE_AFTER);
    stall(t, PLATEAU_STOP_AFTER - 2);
    // round with a passing check: first pass this session -> progress, resets the counter
    t.observe(check("ok", 0)); expect(t.endRound()).toBe("none");
    expect(t.noProgress).toBe(0);
    // now stall again: 8 rounds, but the pass is old by then -> stop
    const t2 = primed();
    stall(t2, PLATEAU_NUDGE_AFTER);
    stall(t2, PLATEAU_STOP_AFTER - 1);
    // a repeat pass (not progress) in the 8th round: passed within 2 rounds -> pass-nudge instead of stop
    t2.mem.lastCheckPassed = true; // simulate an earlier pass so this one is not "progress"
    t2.observe(check("ok", 0));
    expect(t2.endRound()).toBe("pass-nudge");
    expect(t2.stopped).toBe(false);
    const d = stall(t2, PLATEAU_PASS_GRACE);
    expect(d.slice(0, -1).every((x) => x === "none")).toBe(true);
    expect(d.at(-1)).toBe("stop");
  });
  test("a superseded pass grants repair time without claiming success", () => {
    for (const latest of [check("1 skipped in 0.02s", 0, "pytest"), check("check exited", 1)]) {
      const t = primed();
      t.observe(check("2 passed in 0.05s", 0, "pytest"));
      t.endRound();
      stall(t, PLATEAU_NUDGE_AFTER);
      stall(t, PLATEAU_STOP_AFTER - 2);
      t.observe(check("ok", 0));
      expect(t.endRound()).toBe("none");
      t.observe(latest);
      expect(t.endRound()).toBe("verification-nudge");
      expect(t.stopped).toBe(false);
      expect(stall(t, PLATEAU_PASS_GRACE).at(-1)).toBe("stop");
    }
  });

  test("the pass-nudge is granted only once", () => {
    const t = primed();
    stall(t, PLATEAU_NUDGE_AFTER);
    stall(t, PLATEAU_STOP_AFTER - 1);
    t.mem.lastCheckPassed = true;
    t.observe(check("ok", 0)); expect(t.endRound()).toBe("pass-nudge");
    stall(t, PLATEAU_PASS_GRACE - 1);
    t.observe(check("ok", 0)); expect(t.endRound()).toBe("stop");
  });
});

describe("nudge wording", () => {
  test("includes the open items and the SYSTEM prefix", () => {
    const text = plateauNudgeText([{ content: "Write README", status: "pending" }, { content: "Add tests", status: "in_progress" }]);
    expect(text.startsWith("SYSTEM:")).toBe(true);
    expect(text).toContain(`No new progress for ${PLATEAU_NUDGE_AFTER} steps`);
    expect(text).toContain("- Write README");
    expect(text).toContain("- Add tests");
    expect(text).toContain("run the project's own check ONCE");
  });
  test("omits the items block when there are none", () => {
    expect(plateauNudgeText([])).not.toContain("Open plan items");
  });
});

// ---------------------------------------------------------------------------
// Hook wiring: drive the plugin with a stub client and OpenCode-shaped events.
// ---------------------------------------------------------------------------
const LocalcodePlugin = LocalcodePluginDefault as any;
import { mkdtempSync, mkdirSync, writeFileSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, relative } from "node:path";

async function boot() {
  const prompts: string[] = [];
  const aborts: string[] = [];
  const client: any = {
    session: {
      prompt: async (o: any) => { prompts.push(o.body.parts[0].text); return {}; },
      abort: async (o: any) => { aborts.push(o.path.id); return {}; },
    },
  };
  const dir = mkdtempSync(join(tmpdir(), "plateau-"));
  const hooks: any = await LocalcodePlugin({ client, directory: dir } as any);
  const sid = "ses_1";
  let n = 0;
  const toolRound = async (ev: ToolEvent) => {
    await hooks["tool.execute.after"]({ tool: ev.tool, sessionID: sid, callID: `c${++n}`, args: ev.args }, { title: "", output: ev.output ?? "", metadata: ev.metadata ?? {} });
    await hooks.event({ event: { type: "message.part.updated", properties: { part: { id: `p${n}`, type: "step-finish", sessionID: sid, messageID: "m1", reason: "tool-calls" } } } });
  };
  const userMessage = async (text: string) => hooks["chat.message"]({ sessionID: sid }, { message: {}, parts: [{ type: "text", text }] });
  const idle = async () => hooks.event({ event: { type: "session.idle", properties: { sessionID: sid } } });
  const setTodos = async (todos: any[]) => hooks.event({ event: { type: "todo.updated", properties: { todos } } });
  const before = async (ev: ToolEvent) => hooks["tool.execute.before"]({ tool: ev.tool, sessionID: sid, callID: `b${++n}` }, { args: ev.args });
  return { dir, hooks, prompts, aborts, sid, toolRound, userMessage, idle, setTodos, before };
}
const tick = () => new Promise((r) => setTimeout(r, 0));

describe("plugin wiring", () => {
  test("a turn made only of web searches is stopped when it repeats one query", async () => {
    const { SAME_CALL_NUDGE_AFTER, SAME_CALL_STOP_AFTER } = LocalcodePluginDefault as any;
    const h = await boot();
    await h.userMessage("what is RKLB trading at");
    const search = { tool: "websearch", args: { query: "RKLB", numResults: 8 }, output: "No search results found. Please try a different query." } as ToolEvent;
    for (let i = 0; i < SAME_CALL_NUDGE_AFTER; i++) await h.toolRound(search);
    await tick();
    expect(h.prompts).toHaveLength(1);
    expect(h.prompts[0]).toContain("websearch was called");
    for (let i = SAME_CALL_NUDGE_AFTER; i < SAME_CALL_STOP_AFTER; i++) await h.toolRound(search);
    await expect(h.before(search)).rejects.toThrow("stopped");
    // a different search each time is research, not a loop
    const g = await boot();
    await g.userMessage("research the space sector");
    for (let i = 0; i < 12; i++) await g.toolRound({ tool: "websearch", args: { query: `space stocks ${i}` }, output: `results ${i}` } as ToolEvent);
    await expect(g.before(search)).resolves.toBeUndefined();
    expect(g.prompts).toHaveLength(0);
  });
  test("the user's latest message wins over an open todo: told to do step 2 only, the agent stops with step 3 pending", async () => {
    const h = await boot();
    await h.userMessage("Go ahead with step 2 only. Do not do step 3.");
    await h.setTodos([
      { content: "Docstring for add()", status: "completed" },
      { content: "Docstring for div()", status: "completed" },
      { content: "Docstring for money()", status: "pending" },
    ]);
    await h.toolRound(edit("/p/app/calc.py"));
    await h.idle();
    await tick();
    // No synthetic request should propose starting the deferred item.
    expect(h.prompts).toHaveLength(0);
    await h.idle();
    expect(h.prompts).toHaveLength(0);
    await h.userMessage("keep going");
    await h.toolRound(read("app/fmt.py"));
    await h.idle();
    expect(h.prompts[0]).toContain("continue now with: Docstring for money()");
  });
  test("a scoped step still needs verification without instructions to finish deferred steps", async () => {
    const h = await boot();
    await h.userMessage("Write a plan. Then complete only task #1 and wait.");
    await h.setTodos([{ content: "module", status: "completed" }, { content: "deferred", status: "pending" }]);
    writeFileSync(join(h.dir, "module.py"), "x = 1");
    await h.toolRound(edit(join(h.dir, "module.py")));
    await h.idle();
    expect(h.prompts).toHaveLength(1);
    expect(h.prompts[0]).toContain("smallest relevant existing check");
    expect(h.prompts[0]).not.toContain("deferred");
    await h.toolRound(check("passed", 0));
    await h.idle();
    expect(h.prompts).toHaveLength(1);
  });
  test("unfinished, ambiguous and superseded limits still get the ordinary scope review", async () => {
    for (const text of ["Do only step 2", "Complete only item 4", "Do step 1 only if necessary",
                        "Do only step 1. Then implement the rest.", "Do only step 1 and 2",
                        "Do only task 1. Don't stop until everything is done."]) {
      const h = await boot();
      await h.userMessage(text);
      await h.setTodos([{ content: "first", status: "completed" }, { content: "next", status: "pending" }]);
      await h.toolRound(read("README.md"));
      await h.idle();
      expect(h.prompts[0]).toContain("leave the remaining todos pending");
      expect(h.prompts[0]).toContain(text);
    }
  });
  test("ordinary unfinished work is still pushed on: after the check the agent keeps working, and is checked again", async () => {
    const h = await boot();
    await h.userMessage("build the whole app");
    await h.setTodos([{ content: "Write the API", status: "completed" }, { content: "Write the UI", status: "pending" }]);
    await h.toolRound(edit("/p/api.ts"));
    await h.idle();
    await tick();
    expect(h.prompts).toHaveLength(1);
    expect(h.prompts[0]).toContain("continue now with: Write the UI");
    await h.toolRound(edit("/p/ui.ts"));
    await h.idle();
    await tick();
    expect(h.prompts).toHaveLength(2);
    // A new user message starts fresh: the earlier stop does not carry over.
    await h.userMessage("keep going");
    await h.toolRound(edit("/p/ui.ts"));
    await h.idle();
    await tick();
    expect(h.prompts).toHaveLength(3);
  });
  test("a new session does not inherit pending todos or late events from the previous one", async () => {
    const h = await boot();
    await h.userMessage("old task");
    await h.setTodos([{ content: "Old unfinished item", status: "pending" }]);
    await h.hooks["chat.message"]({ sessionID: "ses_2" }, { parts: [{ type: "text", text: "new task" }] });
    await h.hooks.event({ event: { type: "todo.updated", properties: { sessionID: h.sid, todos: [{ content: "Late old item", status: "pending" }] } } });
    const output = { system: [] as string[] };
    await h.hooks["experimental.chat.system.transform"]({}, output);
    expect(output.system.join(" ")).not.toContain("Old unfinished item");
    expect(output.system.join(" ")).not.toContain("Late old item");
    await h.idle();
    expect(h.prompts).toHaveLength(0);
  });
  test("an interruption clears abandoned todos when a new user message arrives", async () => {
    const h = await boot();
    await h.userMessage("build the app");
    await h.setTodos([{ content: "Finish it", status: "pending" }]);
    await h.hooks.event({ event: { type: "session.error", properties: { sessionID: h.sid, error: { name: "MessageAbortedError", data: {} } } } });
    for (let i = 0; i < 8; i++) await h.toolRound(read("/p/app.ts"));
    await h.idle();
    await h.idle();
    expect(h.prompts).toHaveLength(0);
    await h.userMessage("SYSTEM: a late hidden nudge");
    await h.idle();
    expect(h.prompts).toHaveLength(0);
    await h.userMessage("yo");
    await h.idle();
    expect(h.prompts).toHaveLength(0);
    const output = { system: [] as string[] };
    await h.hooks["experimental.chat.system.transform"]({}, output);
    expect(output.system.join(" ")).not.toContain("Finish it");
    await h.userMessage("continue now");
    await h.setTodos([{ content: "Resumed task", status: "pending" }]);
    await h.toolRound(read("/p/app.ts"));
    await h.idle();
    expect(h.prompts).toHaveLength(1);
  });
  test("nudges once mid-loop after 6 stalled rounds, with open items; then stops after 8 more by refusing tools, and silences the todo gate", async () => {
    const h = await boot();
    await h.userMessage("build me a thing");
    await h.setTodos([{ content: "Ship README", status: "pending" }, { content: "Done part", status: "completed" }]);
    await h.toolRound(edit("/p/app.ts"));             // first edit is progress
    for (let i = 0; i < PLATEAU_NUDGE_AFTER; i++) await h.toolRound(edit("/p/app.ts"));
    await tick();
    expect(h.prompts).toHaveLength(1);
    expect(h.prompts[0]).toContain("No new progress for 6 steps");
    expect(h.prompts[0]).toContain("- Ship README");
    expect(h.prompts[0]).not.toContain("Done part");
    for (let i = 0; i < PLATEAU_STOP_AFTER - 1; i++) await h.toolRound(edit("/p/app.ts"));
    await expect(h.before(read("/p/app.ts"))).resolves.toBeUndefined();
    await h.toolRound(edit("/p/app.ts"));
    // Stopped: the session is NOT aborted (that killed running tools and showed a bare
    // "Interrupted"); the next tool calls are refused with the reason instead.
    expect(h.aborts).toHaveLength(0);
    // The next request carries the reason and tool_choice "none" (same tool list), so the model can only answer in text.
    expect(h.hooks["localcode.stopReason"](h.sid)).toContain("LocalCode stopped this task");
    expect(h.hooks["localcode.stopReason"]("another-session")).toBe("");
    for (let i = 0; i < PLATEAU_STOP_DENIALS; i++) await expect(h.before(read("/p/app.ts"))).rejects.toThrow("LocalCode stopped this task");
    expect(h.aborts).toHaveLength(0);
    await expect(h.before(read("/p/app.ts"))).rejects.toThrow("stopped");
    await tick();
    expect(h.aborts).toEqual([h.sid]);          // last resort after 3 ignored refusals
    // the todo gate would normally re-prompt here (one todo still open) - it must not
    await h.idle();
    await tick();
    expect(h.prompts).toHaveLength(1);
    // A new message alone must not restart the previous workspace task.
    await h.userMessage("thanks, now do X");
    expect(h.hooks["localcode.stopReason"](h.sid)).toBe("");
    await h.idle();
    await tick();
    expect(h.prompts).toHaveLength(1);
    await h.toolRound(read("/p/app.ts"));
    await h.idle();
    await tick();
    expect(h.prompts).toHaveLength(2); // workspace tools re-enable completion checks
    expect(h.prompts[1]).toContain("unfinished todo");
  });
  test("duplicate step-finish events for the same part are one round; the SYSTEM nudge does not reset the tracker", async () => {
    const h = await boot();
    await h.userMessage("go");
    await h.hooks["tool.execute.after"]({ tool: "read", sessionID: h.sid, callID: "c", args: { filePath: "/p/a" } }, { title: "", output: "", metadata: {} });
    const part = { id: "dup", type: "step-finish", sessionID: h.sid, messageID: "m", reason: "tool-calls" };
    await h.hooks.event({ event: { type: "message.part.updated", properties: { part } } });
    await h.hooks.event({ event: { type: "message.part.updated", properties: { part } } });
    await h.toolRound(read("/p/b"));                  // second novel read: still progress (nothing delivered)
    for (let i = 0; i < PLATEAU_NUDGE_AFTER - 1; i++) await h.toolRound(read("/p/a"));
    await tick();
    expect(h.prompts).toHaveLength(0);
    await h.userMessage("SYSTEM: some nudge");       // not a genuine user message
    await h.toolRound(read("/p/a"));
    await tick();
    expect(h.prompts).toHaveLength(1);
  });
  test("a recent passing check turns the stop into a finish-now nudge", async () => {
    const h = await boot();
    await h.userMessage("go");
    await h.toolRound(check("ok", 0));                 // first pass: progress
    await h.toolRound(read("/p/a"));                   // first sighting of the read: novel, progress
    for (let i = 0; i < PLATEAU_NUDGE_AFTER; i++) await h.toolRound(read("/p/a"));
    for (let i = 0; i < PLATEAU_STOP_AFTER - 1; i++) await h.toolRound(read("/p/a"));
    await h.toolRound(check("ok", 0));                 // repeat pass, no progress, 8th round
    await tick();
    expect(h.aborts).toHaveLength(0);
    expect(h.prompts).toHaveLength(2);
    expect(h.prompts[1]).toContain("Your check passed — finish now");
    for (let i = 0; i < PLATEAU_PASS_GRACE; i++) await h.toolRound(read("/p/a"));
    expect(h.aborts).toHaveLength(0);
    await expect(h.before(read("/p/a"))).rejects.toThrow("LocalCode stopped this task");
  });
  test("a new user message after a stop lifts the refusal", async () => {
    const h = await boot();
    await h.userMessage("go");
    await h.toolRound(edit("/p/a"));
    for (let i = 0; i < PLATEAU_NUDGE_AFTER + PLATEAU_STOP_AFTER; i++) await h.toolRound(edit("/p/a"));
    await expect(h.before(read("/p/a"))).rejects.toThrow("stopped");
    await h.userMessage("ok try again");
    await expect(h.before(read("/p/a"))).resolves.toBeUndefined();
    expect(h.aborts).toHaveLength(0);
  });
});

describe("exploration (nothing delivered yet)", () => {
  test("rounds that cover new ground are progress; repeating the same calls is not", () => {
    const t = new PlateauTracker();
    for (let i = 0; i < 30; i++) { t.observe(read(`/p/f${i}.ts`)); expect(t.endRound()).toBe("none"); }
    expect(t.noProgress).toBe(0);
    for (let i = 0; i < 30; i++) { t.observe({ tool: "bash", args: { command: `curl -s https://x.test/${i}` } }); expect(t.endRound()).toBe("none"); }
    expect(t.noProgress).toBe(0);
    const d: string[] = [];
    for (let i = 0; i < PLATEAU_NUDGE_AFTER; i++) { t.observe(read("/p/f0.ts")); d.push(t.endRound()); } // already seen
    expect(d.at(-1)).toBe("nudge");
  });
  test("whitespace-only differences in a command are the same call", () => {
    const t = new PlateauTracker();
    t.observe({ tool: "bash", args: { command: "cat  a.txt" } }); t.endRound();
    for (let i = 0; i < PLATEAU_NUDGE_AFTER; i++) { t.observe({ tool: "bash", args: { command: "cat a.txt " } }); t.endRound(); }
    expect(t.noProgress === 0 && t.nudged).toBe(true);
  });
  test("after a delivery new reads still count, within a bound that an edit or a completed todo resets", () => {
    const { PLATEAU_LOOK_ROUNDS } = LocalcodePluginDefault as any;
    for (const deliver of [(n: number) => edit(`/p/${n}.ts`), (n: number) => todo(n)]) {
      const t = new PlateauTracker();
      let n = 0;
      const reads = (count: number) => Array.from({ length: count }, () => { t.observe(read(`/p/new${++n}.ts`)); return t.endRound(); });
      t.observe(deliver(1)); t.endRound();
      expect(reads(PLATEAU_LOOK_ROUNDS).every((x) => x === "none")).toBe(true);
      t.observe(deliver(2)); t.endRound();
      expect(reads(PLATEAU_LOOK_ROUNDS).every((x) => x === "none")).toBe(true);
      // Endless reading is still asked to finish, then stopped.
      const d = reads(PLATEAU_NUDGE_AFTER + PLATEAU_STOP_AFTER);
      expect(d[PLATEAU_NUDGE_AFTER - 1]).toBe("nudge");
      expect(d.at(-1)).toBe("stop");
    }
  });
  test("after a delivery, reads already made and failed reads are not new ground", () => {
    const t = new PlateauTracker();
    t.observe(read("/p/a.ts")); t.endRound();
    t.observe(edit("/p/a.ts")); t.endRound();
    const d: string[] = [];
    for (let i = 0; i < PLATEAU_NUDGE_AFTER; i++) { t.observe(i % 2 ? read("/p/a.ts") : { ...read(`/p/guess${i}.ts`), metadata: { error: true } }); d.push(t.endRound()); }
    expect(d.at(-1)).toBe("nudge");
  });
  test("a research turn is never stopped while it keeps trying new things", async () => {
    const h = await boot();
    await h.userMessage("find what londoners earn from that article");
    for (let i = 0; i < 40; i++) await h.toolRound({ tool: "bash", args: { command: `curl -sL https://example.test/${i}` }, output: "..." });
    await tick();
    expect(h.prompts).toHaveLength(0);
    expect(h.aborts).toHaveLength(0);
    await expect(h.before(read("/p/a"))).resolves.toBeUndefined();
  });
});

test("repairs to existing files survive the former false-stop sequence", () => {
  const t = new PlateauTracker();
  t.observe(write("/project/app.ts")); t.endRound();
  for (let i = 0; i < 24; i++) {
    t.observe({tool: "edit", args: {filePath: "/project/app.ts", oldString: `old${i}`, newString: `fixed${i}`}});
    expect(t.endRound()).toBe("none");
  }
  expect(t.stopped).toBe(false);
  expect(t.mem.changedPaths.size).toBe(1);
});
test("an edit invalidates a previous passing check", () => {
  const mem = newProgressMemory();
  progressOf(check("ok", 0), mem);
  progressOf(edit("/project/app.ts"), mem);
  expect(mem.lastCheckPassed).toBeNull();
});

test("compiler failures override a misleading successful pipeline exit", () => {
  expect(checkPassed(check("src/app.ts(2): error TS2322: incompatible types", 0, "npx tsc -b 2>&1 | head -40"))).toBe(false);
  expect(checkPassed(check("x Build failed in 1.08s\nerror during build: ENOTDIR", 0, "npm run build 2>&1 | tail -40"))).toBe(false);
  expect(checkPassed(check("TSC OK", 0, "npx tsc -b | head -10 && echo TSC OK"))).toBe(false);
  expect(checkPassed(check("Found 0 errors", 0, "npx tsc --noEmit"))).toBe(true);
});
test("a filtered check keeps its filter and its own exit status (pipefail), without a refusal", async () => {
  const h = await boot();
  for (const [command, run] of [
    ["python3 -m pytest tests/ -v 2>&1 | tail -20", "set -o pipefail; python3 -m pytest tests/ -v 2>&1 | tail -n 30"],
    ["npm run build 2>&1 | tail -40", "set -o pipefail; npm run build 2>&1 | tail -40"],
    ["PYTHONPATH=src pytest -q|tail -n 6", "set -o pipefail; PYTHONPATH=src pytest -q|tail -n 30"],
    ["cargo test | tail", "set -o pipefail; cargo test | tail -n 30"],
    ["npm run build | head -20", "set -o pipefail; npm run build | sed -n '1,30p'"],
    ["pytest | grep FAILED", "set -o pipefail; pytest | { grep FAILED || true; }"],
    ["pytest -q 2>&1 | grep -E 'passed|failed' | tail -3", "set -o pipefail; pytest -q 2>&1 | { grep -E 'passed|failed' || true; } | tail -n 30"],
    ["cd app && npm test | tail -20", "set -o pipefail; cd app && npm test | tail -n 30"],
    ["pytest | tee log | tail", "set -o pipefail; pytest | tee log | tail -n 30"],
    ["pytest -k 'foo | tail -1'", "pytest -k 'foo | tail -1'"],
    ["git status | tail -5", "git status | tail -5"],
    ["set -o pipefail; pytest | tail -n 30", "set -o pipefail; pytest | tail -n 30"],
  ]) {
    const args = { command, workdir: ".", timeout: 9000 };
    await h.hooks["tool.execute.before"]({tool:"bash", sessionID:h.sid}, {args});
    expect(args).toEqual({command: run, workdir: ".", timeout: 9000});
    if (run.startsWith("set -o pipefail")) {
      expect(checkPassed(check("ok", 1, args.command))).toBe(false);
      expect(checkPassed(check("ok", 0, args.command))).toBe(true);
    }
  }
});
test("the rewritten pipeline reports the check's status, not the filter's", async () => {
  const { checkPipeline } = LocalcodePluginDefault as any;
  const { spawnSync } = await import("node:child_process");
  for (const shell of ["/bin/zsh", "/bin/bash", "/bin/sh"]) {
    for (const [cmd, status] of [["python3 -m pytest -x 2>&1 | tail -1", 3], ["npm test | grep FAILED", 0], ["npm test | head -1", 1]] as const) {
      // A stand-in check that prints a lot and exits with `status` (2 for the grep case is replaced by 0).
      const { command } = checkPipeline(cmd);
      const program = `pytest() { seq 1 5000; return ${status}; }; npm() { seq 1 5000; return ${status}; }; python3() { seq 1 5000; return ${status}; }; ${command}`;
      const r = spawnSync(shell, ["-c", program], { encoding: "utf8" });
      expect(r.status).toBe(status);
      expect(r.stdout.split("\n").filter(Boolean).length).toBeLessThanOrEqual(30);
    }
  }
});
test("check pipelines too complex to rewrite still ask for a plain retry", async () => {
  const h = await boot();
  for (const command of [
    "pytest | tail -f", "pytest | tail -2 results", "pytest $(echo path) | tail", "pytest\npytest | tail",
    "pytest | tail -2 & wait",
  ]) {
    await expect(h.hooks["tool.execute.before"]({ tool: "bash", sessionID: h.sid }, {args: {command}})).rejects.toThrow("output filter");
  }
  // A background run is left alone.
  const args = { command: "pytest | tail", background: true };
  await h.hooks["tool.execute.before"]({tool:"bash", sessionID:h.sid}, {args});
  expect(args.command).toBe("pytest | tail");
  await h.hooks["tool.execute.before"]({tool: "bash",sessionID:h.sid}, {args:{command:"npm run build"}});
});

test("the project's build is never run automatically unless the user opted in", async () => {
  // The build script is code from the opened repository; running it on idle
  // would execute it outside the runtime's permission system.
  const root = mkdtempSync(join(tmpdir(), "verify-off-"));
  mkdirSync(join(root, "src"));
  const marker = join(root, "ran.txt");
  writeFileSync(join(root, "package.json"), JSON.stringify({scripts: {build: "node check.cjs"}}));
  writeFileSync(join(root, "check.cjs"), `require("fs").writeFileSync(${JSON.stringify(marker)}, "x"); process.exit(1)`);
  const file = join(root, "src", "app.ts");
  writeFileSync(file, "export const answer = 42");
  delete process.env.LOCALCODE_AUTO_CHECK;
  const h = await boot();
  await h.userMessage("fix app");
  await h.toolRound(write(relative(h.dir, file)));
  await h.idle();
  expect(existsSync(marker)).toBe(false);
  expect(h.prompts.some((p: string) => p.includes("typecheck/build"))).toBe(false);
});

test("the legacy auto-check switch cannot launch a project build outside the tool permissions", async () => {
  const previous = process.env.LOCALCODE_AUTO_CHECK;
  process.env.LOCALCODE_AUTO_CHECK = "1";
  try {
    const h = await boot();
    const marker = join(h.dir, "ran.txt");
    writeFileSync(join(h.dir, "package.json"), JSON.stringify({scripts: {build: "touch ran.txt"}}));
    const file = join(h.dir, "app.ts");
    writeFileSync(file, "export const answer = 42");
    await h.userMessage("fix app");
    await h.toolRound(write(file));
    await h.idle();
    await h.idle();
    expect(existsSync(marker)).toBe(false);
    expect(h.prompts.filter((p: string) => p.includes("smallest relevant existing check"))).toHaveLength(1);
  } finally {
    if (previous === undefined) delete process.env.LOCALCODE_AUTO_CHECK;
    else process.env.LOCALCODE_AUTO_CHECK = previous;
  }
});

describe("repeated check failures", () => {
  const failure = (file = "Navbar.tsx") => check(`error during build:\nCould not resolve "./App" from "src/components/${file}"`, 1, "npm run build");
  test("distinct edits do not erase repeated failed-build evidence", () => {
    const tracker = new PlateauTracker("/project");
    const decisions = [];
    for (let i = 0; i < 8; i++) {
      tracker.observe({ tool: "write", args: { filePath: "/project/src/App.tsx", content: `revision ${i}` } });
      tracker.observe(failure());
      decisions.push(tracker.endRound());
    }
    expect(decisions[2]).toBe("repair-nudge");
    expect(decisions[7]).toBe("stop");
    expect(tracker.repeated.evidence).toContain('Could not resolve "./App"');
  });
  test("fixing one failing import and exposing another is repair progress", () => {
    const tracker = new PlateauTracker("/project");
    for (let i = 0; i < 6; i++) {
      tracker.observe(failure(`Component${String.fromCharCode(65 + i)}.tsx`));
      expect(tracker.endRound()).not.toBe("repair-nudge");
      expect(tracker.stopped).toBe(false);
    }
  });
  test("a passing typecheck does not reset a failed production build", () => {
    const tracker = new PlateauTracker("/project");
    for (let i = 0; i < 3; i++) {
      tracker.observe(failure());
      tracker.observe(check("", 0, "npx tsc --noEmit"));
      const decision = tracker.endRound();
      if (i === 2) expect(decision).toBe("repair-nudge");
    }
  });
  test("passing the same check resets the repeated-failure counter", () => {
    const tracker = new PlateauTracker("/project");
    for (let i = 0; i < 2; i++) { tracker.observe(failure()); tracker.endRound(); }
    tracker.observe(check("built successfully", 0, "npm run build"));
    tracker.endRound();
    for (let i = 0; i < 2; i++) { tracker.observe(failure()); expect(tracker.endRound()).toBe("none"); }
  });
  test("bundler wrapper changes do not disguise the same import error", () => {
    const tracker = new PlateauTracker("/project");
    for (const wrapper of ["Error: plugin failed", "error during build:", "Error: different bundler wrapper"]) {
      const event = failure();
      event.output = wrapper + "\n" + event.output;
      tracker.observe(event);
    }
    expect(tracker.endRound()).toBe("repair-nudge");
  });
  test("a repeated failure from a dependency or toolchain asks for a web lookup; a project bug does not", () => {
    const { dependencyFailure, repairNudgeText } = LocalcodePluginDefault as any;
    expect(dependencyFailure('File "/venv/lib/python3.12/site-packages/pydantic/main.py", line 3\nTypeError: bad')).toBe(true);
    expect(dependencyFailure("error[E0599]: no method named `send` found for struct `Client`")).toBe(true);
    expect(dependencyFailure("Error: Cannot find module 'vite-plugin-pwa'")).toBe(true);
    expect(dependencyFailure('Could not resolve "./App" from "src/components/Navbar.tsx"')).toBe(false);
    expect(dependencyFailure("AssertionError: expected 3 to equal 4")).toBe(false);
    const tracker = new PlateauTracker("/project");
    for (let i = 0; i < 3; i++) {
      tracker.observe({ tool: "write", args: { filePath: "/project/src/main.rs", content: `revision ${i}` } });
      tracker.observe(check("error[E0599]: no method named `send` found for struct `Client` in the current scope", 101, "cargo build"));
      tracker.endRound();
    }
    expect(tracker.repeated.dependency).toBe(true);
    expect(repairNudgeText(tracker.repeated.evidence, true)).toContain("websearch the exact error message");
    expect(repairNudgeText("x", false)).not.toContain("websearch");
  });
  test("recognizes direct Vite builds and their hidden output", () => {
    expect(isCheckCommand("npx vite build")).toBe(true);
    expect(checkPassed(check("", 0, "npx vite build | head -100"))).toBe(false);
  });
});


test("a gate's fresh instruction resets the no-progress budget instead of stopping seconds later", () => {
  const tracker = new PlateauTracker();
  // The result changes each round (a file that keeps changing under the same
  // search), so this exercises the no-progress budget, not the identical-call rule.
  let seq = 0;
  const noop = () => ({ tool: "grep", args: { pattern: "placeholder" }, output: `x${seq++}`, metadata: {} });
  const rounds = (n: number) => { const out: string[] = []; for (let k = 0; k < n; k++) { tracker.observe(noop()); out.push(tracker.endRound()); } return out; };
  const first = rounds(PLATEAU_MIN_ROUND + PLATEAU_NUDGE_AFTER + 2);
  expect(first).toContain("nudge");
  expect(first).not.toContain("stop");
  const nudgeAt = first.indexOf("nudge");
  const sinceNudge = first.length - nudgeAt - 1;
  // one round short of the stop, a gate sends the model back with new work
  rounds(PLATEAU_STOP_AFTER - 1 - sinceNudge);
  expect(tracker.stopped).toBe(false);
  tracker.freshInstruction();
  const after = rounds(PLATEAU_STOP_AFTER - 1);
  expect(after).not.toContain("stop");
  expect(tracker.stopped).toBe(false);
  // without the reset the same rounds would have stopped it
  const control = new PlateauTracker();
  const c = (n: number) => { const out: string[] = []; for (let k = 0; k < n; k++) { control.observe(noop()); out.push(control.endRound()); } return out; };
  expect(c(PLATEAU_MIN_ROUND + PLATEAU_NUDGE_AFTER + 2 + PLATEAU_STOP_AFTER + PLATEAU_STOP_AFTER)).toContain("stop");
});

describe("identical call, identical result", () => {
  const { SAME_CALL_NUDGE_AFTER, SAME_CALL_STOP_AFTER } = LocalcodePluginDefault as any;
  const same = (): ToolEvent => ({ tool: "bash", args: { command: "curl -s http://x/api" }, output: "null" });
  test("three in a row nudge once, five stop", () => {
    const t = new PlateauTracker();
    const out: string[] = [];
    for (let i = 0; i < SAME_CALL_STOP_AFTER; i++) { t.observe(same()); out.push(t.endRound()); }
    expect(out.slice(0, SAME_CALL_NUDGE_AFTER - 1).every((d) => d === "none")).toBe(true);
    expect(out[SAME_CALL_NUDGE_AFTER - 1]).toBe("same-call-nudge");
    expect(out[SAME_CALL_STOP_AFTER - 1]).toBe("stop");
    expect(t.sameCallEvidence).toContain("curl -s http://x/api");
  });
  test("a different result or a different call resets the count", () => {
    const t = new PlateauTracker();
    t.observe(same()); t.endRound();
    t.observe(same()); t.endRound();
    t.observe({ tool: "bash", args: { command: "curl -s http://x/api" }, output: "{\"ok\":true}" }); t.endRound();
    t.observe(same()); t.endRound();
    expect(t.observe(same()) ?? t.endRound()).not.toBe("same-call-nudge");
  });
  test("re-posting an unchanged todo list is not a loop", () => {
    const t = new PlateauTracker();
    const out: string[] = [];
    for (let i = 0; i < SAME_CALL_STOP_AFTER; i++) { t.observe(todo(0)); out.push(t.endRound()); }
    expect(out.includes("same-call-nudge")).toBe(false);
    expect(out.includes("stop")).toBe(false);
  });
});

test("targeted verification prompts once through tools and never executes a repository script", async () => {
  delete process.env.LOCALCODE_AUTO_CHECK;
  const h = await boot();
  await h.userMessage("fix the function");
  const file = join(h.dir, "app.ts");
  writeFileSync(file, "export const answer = 42");
  await h.toolRound(write(file));
  await h.idle();
  await h.idle();
  expect(h.prompts.filter((p: string) => p.includes("smallest relevant existing check"))).toHaveLength(1);
});

describe("verifying the delivered work", () => {
  test("new run/observe calls after delivering are progress, bounded", () => {
    // 2026-12-17: server start, curl, a websocket client, a browser launch, click and screenshot after
    // building a game drew "Stop experimenting" and a false done.
    const t = new PlateauTracker();
    t.observe(edit("/p/a.ts")); expect(t.endRound()).toBe("none");
    const calls = [
      { tool: "bash", args: { command: "cd app && PORT=8091 ./target/debug/server" } },
      { tool: "bash", args: { command: "curl -s http://127.0.0.1:8091/api/state" } },
      { tool: "bash", args: { command: "node -e \"const ws = new WebSocket('ws://127.0.0.1:8091/ws')\"" } },
      { tool: "computer_launch_app", args: { name: "Safari", urls: ["http://127.0.0.1:8091/"] } },
      { tool: "computer_get_window_state", args: { pid: 711, window_id: 131 } },
      { tool: "computer_click", args: { pid: 711, x: 10, y: 10 } },
      { tool: "computer_press_key", args: { key: "arrowup", pid: 711 } },
    ];
    for (const c of calls) { t.observe(c as ToolEvent); expect(t.endRound()).toBe("none"); }
    expect(t.noProgress).toBe(0);
    const d: string[] = [];
    for (let i = 0; i < 40 && !d.includes("nudge"); i++) { t.observe({ tool: "bash", args: { command: `curl -s http://127.0.0.1:8091/x${i}` } }); d.push(t.endRound()); }
    expect(d.at(-1)).toBe("nudge");
    expect(d.length).toBe(PLATEAU_VERIFY_ROUNDS - calls.length + PLATEAU_NUDGE_AFTER);
  });
  test("reading files and repeating the same check still do not count", () => {
    expect(verifiesWork({ tool: "read", args: { filePath: "/p/a.ts" } })).toBe(false);
    expect(verifiesWork({ tool: "bash", args: { command: "cat a.txt && grep -n x b.txt" } })).toBe(false);
    expect(verifiesWork({ tool: "bash", args: { command: "curl -s localhost:3000" } })).toBe(true);
    expect(verifiesWork({ tool: "computer_click", args: { x: 1 } })).toBe(true);
  });
});

describe("calls that did not happen are not progress", () => {
  test("a failed or refused edit changes nothing", () => {
    const mem = newProgressMemory();
    for (const n of [1, 2, 3]) {
      const failed: ToolEvent = { tool: "edit", args: { filePath: "app.py", oldString: `missing ${n}`, newString: "b" }, output: "oldString not found", metadata: { error: true } };
      expect(progressOf(failed, mem)).toBeNull();
    }
    expect(mem.changedPaths.size).toBe(0);
    expect(editedPaths({ tool: "write", args: { filePath: "a.py" }, metadata: { error: true } })).toEqual([]);
  });

  test("a check moved to the background or timed out is neither a pass nor a failure", () => {
    const backgrounded: ToolEvent = { tool: "bash", args: { command: "npm test" }, output: "The command did not finish within its timeout of 120 seconds and was moved to the background.\nYou will be notified automatically when the command finishes.", metadata: { status: "running" } };
    const timedOut: ToolEvent = { tool: "bash", args: { command: "pytest" }, output: "Command timed out after 120 seconds\nExit code: unknown" };
    for (const ev of [backgrounded, timedOut]) {
      const mem = newProgressMemory();
      expect(checkPassed(ev)).toBe(false);
      expect(progressOf(ev, mem)).toBeNull();
      expect(mem.lastCheckPassed).toBeNull();
    }
    // A finished check with an exit code still counts.
    expect(checkPassed(check("ok", 0))).toBe(true);
  });
});

describe("review fixes", () => {
  const { isCheckCommand } = LocalcodePluginDefault as any;
  test("a passing test named after an error is a pass", () => {
    const out = "PASS src/parse.test.ts\n  ✓ throws an Error on bad input (3 ms)\n  ✓ handles network error\nTests: 2 passed";
    expect(checkPassed(check(out, 0, "npx jest"))).toBe(true);
    expect(failureSignatures("FAILED tests/a.py::test_x - AssertionError")).toHaveLength(1);
  });
  test("runner and path prefixes are still checks", () => {
    for (const cmd of ["uv run pytest -q", ".venv/bin/pytest", "node_modules/.bin/tsc -b", "make test", "swift test", "npm --prefix web test", "yarn workspace web test"]) {
      expect(isCheckCommand(cmd)).toBe(true);
    }
    expect(isCheckCommand("cat README.md")).toBe(false);
  });
});

test("a compact todo update counts only the completed items confirmed by the tool", () => {
  const mem = newProgressMemory();
  const event = {tool: "todowrite", args: {done: 2}, metadata: {todos: [
    {content: "plan", status: "completed"}, {content: "build", status: "completed"},
  ]}};
  expect(progressOf({tool: "todowrite", args: {done: 1, todos: [{status: "completed"}]}, metadata: {error: true}}, mem)).toBeNull();
  expect(progressOf(event, mem)).toBe("todos completed: 2");
  expect(progressOf(event, mem)).toBeNull();
});

test("desktop actions count once across snapshots, without marking files or checks complete", () => {
  const mem = newProgressMemory();
  const action = (element_token: string, value = "abc"): ToolEvent => ({
    tool: "computer_set_value", args: { window_id: 1, element_token, value }, output: "Sent",
  });
  expect(progressOf({...action("s01:2"), metadata: {error: true}}, mem)).toBeNull();
  expect(progressOf(action("s02:2"), mem)).toBeTruthy();
  expect(progressOf(action("s03:2"), mem)).toBeNull();
  expect(progressOf(action("s04:3"), mem)).toBeTruthy();
  expect(progressOf(action("s05:3", "fixed"), mem)).toBeTruthy();
  expect(progressOf({...action("s06:4"), tool:"computer_get_window_state"}, mem)).toBeNull();
  expect(mem.changedPaths.size).toBe(0);
  expect(mem.lastCheckPassed).toBeNull();
});

test("progress through a long form survives a completed todo, looping on the same target still stops", () => {
  const tracker = new PlateauTracker();
  const step = (ev: ToolEvent) => { tracker.observe(ev); return tracker.endRound(); };
  step(todo(1));
  const click = (n: number, target: number) => ({
    tool: "computer_click", args: { element_token: "s" + n + ":" + target }, output: "Sent " + n,
  });
  for (let i=0; i<25; i++) {
    expect(step(click(i, i))).toBe("none");
    expect(step({tool: "computer_get_window_state", args: {}, output: String(i)})).toBe("none");
  }
  for (let i=25; i<50; i++) step(click(i, 24));
  expect(tracker.stopped).toBe(true);
});

describe("verification after unit tests", () => {
  const suite = check("Ran 2 tests in 0.003s\n\nOK\n", 0, "python3 -m unittest discover -s tests");
  test("writing handoff notes does not trigger another test run", async () => {
    const h = await boot();
    await h.userMessage("Fix the function, run the tests and record the result");
    const source = join(h.dir, "app.py");
    const notes = join(h.dir, "notes.md");
    writeFileSync(source, "x = 1");
    await h.toolRound(write(source));
    await h.toolRound(suite);
    writeFileSync(notes, "Two tests passed.");
    await h.toolRound(write(notes));
    await h.idle();
    expect(h.prompts).toEqual([]);
    await h.toolRound(edit(source));
    await h.idle();
    expect(h.prompts.filter(p => p.includes("smallest relevant existing check"))).toHaveLength(1);
  });

  test("a revert is not new progress but still invalidates a stale pass", () => {
    const mem = newProgressMemory();
    const original = write("/project/f.py");
    progressOf(original, mem);
    progressOf(edit("/project/f.py"), mem);
    progressOf(suite, mem);
    expect(progressOf(original, mem)).toBeNull();
    expect(mem.lastCheckPassed).toBeNull();
  });

  test("Markdown can affect builds and doctests, and edits to fixtures still invalidate tests", () => {
    for (const ev of [check("ok", 0, "npm run build"), check("2 passed in 0.12s", 0, "pytest --doctest-glob=*.md")]) {
      const mem = newProgressMemory();
      progressOf(ev, mem);
      progressOf(write("README.md"), mem);
      expect(mem.lastCheckPassed).toBeNull();
    }
    const mem = newProgressMemory();
    progressOf(check("=== 2 passed, 1 warning in 0.12s ===", 0, "pytest -q"), mem);
    progressOf(write("NOTES.md"), mem);
    expect(mem.lastCheckPassed).toBe(true);
    progressOf(write("data.json"), mem);
    expect(mem.lastCheckPassed).toBeNull();
  });

  test("all-skipped Python runs cannot verify a change or erase a failure", () => {
    for (const ev of [
      check("Ran 1 test in 0.000s\n\nOK (skipped=1)", 0, "python -m unittest"),
      check("Ran 0 tests in 0.000s\n\nOK (skipped=1)", 0, "python -m unittest"),
      check("1 skipped in 0.00s", 0, "pytest -q"),
      check("=== 2 skipped, 1 warning in 0.10s ===", 0, "pytest"),
    ]) {
      expect(checkPassed(ev)).toBe(false);
      expect(emptySuiteHint(ev)).toContain("All tests were skipped");
      const mem = newProgressMemory();
      progressOf(suite, mem);
      expect(progressOf(ev, mem)).toBeNull();
      expect(mem.lastCheckPassed).toBeNull();
      progressOf(check("FAILED", 1, "pytest"), mem);
      progressOf(ev, mem);
      expect(mem.lastCheckPassed).toBe(false);
    }
    for (const ev of [
      check("Ran 2 tests in 0.000s\n\nOK (skipped=1)", 0, "python -m unittest"),
      check("1 passed, 1 skipped in 0.10s", 0, "pytest"),
      check("1 skipped in 0.00s\n2 passed in 0.10s", 0, "pytest"),
    ]) {
      expect(checkPassed(ev)).toBe(true);
      expect(emptySuiteHint(ev)).toBeUndefined();
    }
  });

  test("empty test discovery is never a pass even with exit zero", () => {
    for (const empty of [check("Ran 0 tests in 0.00s\n\nOK", 0, "python -m unittest"), check("no tests ran in 0.14s", 5, "pytest")]) {
      const mem = newProgressMemory();
      expect(checkPassed(empty)).toBe(false);
      expect(progressOf(empty, mem)).toBeNull();
      expect(mem.lastCheckPassed).toBeNull();
    }
    expect(checkPassed({...suite, output: "Ran 0 tests in 0.00s\n\nOK\n" + suite.output})).toBe(true);
  });
});

describe("verification across checks", () => {
  test("a passing lint cannot finish a changed project with an unresolved build", async () => {
    const h = await boot();
    await h.userMessage("Fix the code and verify the build");
    const source = join(h.dir, "app.ts");
    writeFileSync(source, "export const value = 1");
    await h.toolRound(write(source));
    await h.toolRound(check("build failed", 1, "npm run build"));
    await h.toolRound(check("ok", 0, "npm run lint"));
    await h.idle();
    await h.idle();
    expect(h.prompts.filter(p => p.includes("unresolved build"))).toHaveLength(1);
  });

  test("only the same project can clear a failed check, without replaying raw commands", async () => {
    const h = await boot();
    await h.userMessage("Fix the code and verify both projects");
    const source = join(h.dir, "app.ts");
    writeFileSync(source, "export const value = 1");
    await h.toolRound(write(source));
    await h.toolRound(check("failed", 1, "cd frontend && npm run build"));
    await h.toolRound(check("ok", 0, "cd backend && npm run build"));
    await h.toolRound(check("ok", 0, "cd frontend && npm run build"));
    await h.idle();
    expect(h.prompts).toEqual([]);
  });
});

test("passing only the first step cannot clear a failed chain", () => {
  const tracker = new PlateauTracker();
  const chain = "npm test && npm run build";
  tracker.observe(check("failed", 1, chain));
  tracker.observe(check("ok", 0, "npm test"));
  expect(tracker.repeated.unresolved).toBe("combined check");
  tracker.observe(check("failed", 1, "npm run build"));
  tracker.observe(check("ok", 0, chain));
  expect(tracker.repeated.unresolved).toBe("");
});

describe("JavaScript test discovery", () => {
  const node = (total: number, passed: number, skipped: number, todo: number) =>
    `# tests ${total}\n# suites 0\n# pass ${passed}\n# fail 0\n# cancelled 0\n# skipped ${skipped}\n# todo ${todo}\n# duration_ms 3.15`;
  test("zero-exit empty or skipped summaries cannot clear a failure", () => {
    for (const [command, output, hint] of [
      ["node --test", node(0,0,0,0), "No tests ran"],
      ["npm test", node(2,0,1,1).replaceAll("#", "ℹ"), "All tests were skipped"],
      ["bun test", " 0 pass\n 1 skip\n 1 todo\n 0 fail\nRan 2 tests across 1 file. [4.00ms]", "All tests were skipped"],
      ["npx jest --passWithNoTests", "No tests found, exiting with code 0", "No tests ran"],
      ["vitest run --passWithNoTests", "No test files found, exiting with code 0\n\ninclude: **/*.ts\nexclude: node_modules", "No tests ran"],
      ["npm test", "Tests:       1 skipped, 1 todo, 2 total\nSnapshots:   0 total\nTime:        0.198 s\nRan all test suites.", "All tests were skipped"],
      ["pnpm test", "      Tests  1 skipped | 1 todo (2)\n   Start at  16:59:47\n   Duration  165ms", "All tests were skipped"],
    ]) {
      const ev = check(output, 0, command);
      expect(checkPassed(ev)).toBe(false);
      expect(emptySuiteHint(ev)).toContain(hint);
      const mem = newProgressMemory();
      progressOf(check(FAIL_A, 1, command), mem);
      expect(progressOf(ev, mem)).toBeNull();
      expect(mem.lastCheckPassed).toBe(false);
    }
  });
  test("partial skips and printed fixtures are not mistaken for empty suites", () => {
    for (const output of [
      node(0,0,0,0) + "\n" + node(2,1,1,0),
      "No tests found, exiting with code 0\nTests: 1 passed, 1 total",
      " 0 pass\n 1 skip\n 0 fail\nRan 3 tests across 2 files. [3ms]",
    ]) {
      expect(checkPassed(check(output, 0))).toBe(true);
      expect(emptySuiteHint(check(output, 0))).toBeUndefined();
    }
    expect(emptySuiteHint(check(node(0,0,0,0), 0, "npm run build"))).toBeUndefined();
  });
});

test("empty Node discovery requests one real check before a code task can finish", async () => {
  const h = await boot();
  await h.userMessage("Fix the addition function and verify it");
  const path = join(h.dir, "calc.js");
  writeFileSync(path, "export const add = (a,b) => a+b");
  await h.toolRound(write(path));
  await h.toolRound(check("# tests 0\n# suites 0\n# pass 0\n# fail 0\n# cancelled 0\n# skipped 0\n# todo 0\n# duration_ms 1", 0, "node --test"));
  await h.idle();
  await h.toolRound(check("# tests 1\n# suites 0\n# pass 1\n# fail 0\n# cancelled 0\n# skipped 0\n# todo 0\n# duration_ms 4", 0, "node --test tests/add.js"));
  await h.idle();
  expect(h.prompts.filter(p => p.includes("smallest relevant existing check"))).toHaveLength(1);
});

test("pipefail does not make a masked check valid", () => {
  for (const cmd of ["pytest | tail || true", "pytest | tail; echo done", "pytest --collect-only | tail"]) {
    expect(checkPassed(check("ok", 0, "set -o pipefail; " + cmd))).toBe(false);
  }
});

test("browser progress ignores stale refs, repeat clicks and passive page reads", () => {
  const mem = newProgressMemory();
  const action = (ref: string): ToolEvent => ({
    tool: "computer_browser_click", args: { target_id: "b", tab_id: "t", ref }, output: "Delivered",
  });
  expect(progressOf({ ...action("p1:1"), metadata: { error: true } }, mem)).toBeNull();
  expect(progressOf(action("p1:1"), mem)).toBeTruthy();
  expect(progressOf(action("p2:1"), mem)).toBeNull();
  expect(progressOf(action("p2:2"), mem)).toBeTruthy();
  expect(progressOf({ ...action("p2:3"), tool: "computer_get_browser_state" }, mem)).toBeNull();
  expect(mem.lastCheckPassed).toBeNull();
});

test("grouped actions count once and inspections never claim an edit", () => {
  const mem = newProgressMemory();
  const desktop = {tool:"computer_act", args:{op:"click", window_id:1, element_token:"s01:3"}, output:"Sent"};
  expect(progressOf(desktop, mem)).toBeTruthy();
  expect(progressOf({...desktop, args:{...desktop.args, element_token:"s02:3"}}, mem)).toBeNull();
  expect(progressOf({tool:"computer_inspect", args:{op:"get_window_state"}, output:"Updated"}, mem)).toBeNull();
  const web = {tool:"computer_browser", args:{op:"browser_click", target_id:"t", tab_id:"a", ref:"p1:2"}, output:"Sent"};
  expect(progressOf(web, mem)).toBeTruthy();
  expect(progressOf({...web, args:{...web.args, ref:"p2:2"}}, mem)).toBeNull();
  expect(mem.changedPaths.size).toBe(0);
  expect(mem.lastCheckPassed).toBeNull();
});

describe("test coverage on retries", () => {
  test("passing one subset cannot clear another failing test or a broader suite", () => {
    for (const [failed, partial, retry] of [
      ["set -o pipefail; pytest -q 2>&1 | tail -30", "pytest tests/test_one.py", "python3 -m pytest -v"],
      ["pytest -k 'bad input'", "pytest -k 'good input'", "pytest -q -k 'bad input'"],
      ["python -m unittest discover -s tests", "python -m unittest tests.test_one", "python3 -m unittest discover -s tests"],
      ["node --test a.js", "node --test b.js", "node --test a.js"],
      ["npm test", "npm test -- one && npm run build", "npm test && npm run build"],
      ["npm test", "npm test:unit", "npm test"],
      ["go test ./...", "go test ./pkg", "go test ./..."],
    ]) {
      const tracker = new PlateauTracker();
      tracker.observe(check("failed", 1, failed));
      tracker.observe(check("ok", 0, partial));
      expect(tracker.repeated.unresolved).toBe("test");
      tracker.observe(check("ok", 0, retry));
      expect(tracker.repeated.unresolved).toBe("");
    }
  });

  test("different failing selections do not trigger the repeated-failure stop", () => {
    const tracker = new PlateauTracker();
    for (const suite of ["a", "b", "c"]) {
      tracker.observe(check("AssertionError", 1, "pytest -k " + suite));
      expect(tracker.endRound()).toBe("none");
    }
  });
});
