/** Regressions for the rc3 review of the UI plugin (engine `localcode.ts`, v2 adapter `server.ts`). */
import { afterAll, describe, expect, spyOn, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Plugin, { filesCreatedSince, filesCreatedSinceAsync, missingCitations, projectStateDir, removedPaths } from "../../src/localcode/ui/plugin/localcode";
import server, { engineEvents } from "../../src/localcode/ui/plugin/server";

const P = Plugin as any;
const { checkPassed, failureSignatures, PlateauTracker, RepeatedCheckTracker, SAME_CALL_STOP_AFTER } = P;

const dirs: string[] = [];
const tempDir = (prefix = "rc3-") => { const d = mkdtempSync(join(tmpdir(), prefix)); dirs.push(d); return d; };
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });
const tick = () => new Promise((r) => setTimeout(r, 0));
const check = (output: string, exit: number, command = "npm test") => ({ tool: "bash", args: { command }, output, metadata: { exit } });

/** The engine with a recording client. */
async function engine(directory = tempDir()) {
  const prompts: string[] = [];
  const toasts: any[] = [];
  const hooks: any = await P({ directory, client: { session: { prompt: async (p: any) => { prompts.push(p.body.parts[0].text); } }, tui: { showToast: async (t: any) => { toasts.push(t.body); } } } });
  const user = async (sessionID: string, text: string) => {
    const output = { parts: [{ type: "text", text }] as any[] };
    await hooks["chat.message"]({ sessionID, agent: "build" }, output);
    return output.parts;
  };
  const idle = (sessionID: string) => hooks.event({ event: { type: "session.idle", properties: { sessionID } } });
  const todos = (sessionID: string | undefined, list: any[]) => hooks.event({ event: { type: "todo.updated", properties: { sessionID, todos: list } } });
  return { directory, hooks, prompts, toasts, user, idle, todos };
}

/** A fake opencode v2 plugin context (see server-adapter.test.ts). `subscribe` can be replaced. */
function runtime(subscribe?: (signal: AbortSignal) => AsyncIterable<any>) {
  const directory = tempDir("rc3-adapter-");
  const sessionHooks = new Map<string, (event: any) => any>();
  const toolHooks = new Map<string, (event: any) => any>();
  const tools: any[] = [];
  const synthetic: any[] = [];
  const queue: any[] = [];
  let wake: (() => void) | undefined;
  let subscriptions = 0;
  const ctx = {
    location: { directory },
    rpc: { async register() { return { events: { async emit() {} } }; } },
    tool: { async transform(fn: any) { fn({ add: (tool: any) => tools.push(tool) }); }, async hook(name: string, fn: any) { toolHooks.set(name, fn); } },
    session: {
      async hook(name: string, fn: any) { sessionHooks.set(name, fn); },
      async get(input: { sessionID: string }) { return input.sessionID.startsWith("child") ? { data: { agent: "explore", parentID: "ses" } } : { agent: "build" }; },
      async synthetic(input: any) { synthetic.push(input); },
      async interrupt() {},
    },
    event: {
      subscribe({ signal }: { signal: AbortSignal }) {
        subscriptions += 1;
        if (subscribe) return subscribe(signal);
        return { async *[Symbol.asyncIterator]() {
          while (!signal.aborted) {
            if (queue.length) { yield queue.shift(); continue; }
            await new Promise<void>((resolve) => { wake = resolve; signal.addEventListener("abort", () => resolve(), { once: true }); });
          }
        } };
      },
    },
  };
  return { ctx, directory, sessionHooks, toolHooks, tools, synthetic, subscriptions: () => subscriptions, publish(event: any) { queue.push(event); wake?.(); } };
}
const settle = async (until: () => boolean, rounds = 100) => { for (let i = 0; i < rounds && !until(); i++) await Bun.sleep(10); };

describe("1. an explicit exit 0 is trusted unless the output has a real failure summary", () => {
  test("passing runs that print console.error, an error-* asset or an error-* crate pass", () => {
    const jest = "PASS src/app.test.ts\n  ● Console\n\n    console.error\n      Error: boom (expected, logged by the test)\n\nTests: 3 passed, 3 total";
    const vite = "vite v5.0.0 building for production...\ndist/assets/error-page-x.js  1.2 kB\n✓ built in 1.1s";
    const cargo = "   Compiling error-chain v0.12.4\n   Compiling app v0.1.0\n    Finished dev [unoptimized] target(s) in 3.2s";
    expect(checkPassed(check(jest, 0, "npx jest"))).toBe(true);
    expect(checkPassed(check(vite, 0, "npx vite build"))).toBe(true);
    expect(checkPassed(check(cargo, 0, "cargo build"))).toBe(true);
    expect(failureSignatures(cargo)).toEqual([]);
    expect(failureSignatures(vite)).toEqual([]);
    expect(failureSignatures("  ● Console\n    console.error")).toEqual([]);
  });
  test("a real failure summary still fails a run that exited 0", () => {
    expect(checkPassed(check("Tests: 2 failed, 5 passed", 0, "npx jest"))).toBe(false);
    expect(checkPassed(check("error[E0308]: mismatched types\n --> src/main.rs:3:5", 0, "cargo build"))).toBe(false);
    expect(checkPassed(check("FAIL src/app.test.ts\n  ● adds", 0, "npx jest"))).toBe(false);
    expect(checkPassed(check("src/a.ts(2,3): error TS2322: bad", 0, "npx tsc --noEmit"))).toBe(false);
    expect(checkPassed(check("x Build failed in 1.08s", 0, "npm run build"))).toBe(false);
    // Failing exit codes still fail; without an exit code the output decides.
    expect(checkPassed(check("ok", 1))).toBe(false);
    expect(checkPassed({ tool: "bash", args: { command: "npx jest" }, output: "  ● Calculator › adds\n    AssertionError" })).toBe(false);
  });
  test("a passing jest run that logs console.error is never nudged or stopped by the repeated-check guard", () => {
    const tracker = new RepeatedCheckTracker();
    const out = "PASS src/app.test.ts\n  ● Console\n    console.error\n      Error: boom\nTests: 1 passed";
    for (let i = 0; i < 10; i++) expect(tracker.observe(check(out, 0, "npx jest"))).toBe("none");
  });
});

describe("2. citations: hosts with ports and files the turn removed are not missing", () => {
  test("host:port is not a file:line; files with a citable extension still are", async () => {
    const dir = tempDir();
    expect(await missingCitations(dir, "Connect to db.example.com:5432 or api.local.dev:8080")).toEqual([]);
    expect(await missingCitations(dir, "see config.py:12")).toEqual(["config.py"]);
    expect(await missingCitations(dir, "see notes.md:3")).toEqual(["notes.md"]);
  });
  test("paths the turn deleted or moved, or that the answer says were removed, are skipped", async () => {
    const dir = tempDir();
    expect(await missingCitations(dir, "I cleaned up src/old_mod.py:4", "", { gone: [join(dir, "src/old_mod.py")] })).toEqual([]);
    expect(await missingCitations(dir, "Removed src/legacy/util.py since nothing imports it.")).toEqual([]);
    expect(await missingCitations(dir, "See src/legacy/util.py for details.")).toEqual(["src/legacy/util.py"]);
  });
  test("removedPaths reads rm, mv, git rm, git mv and patch deletions and moves", () => {
    const d = "/proj";
    expect(removedPaths({ tool: "bash", args: { command: "rm -f a.py b.py && git mv src/x.ts src/y.ts" } }, d)).toEqual(["/proj/a.py", "/proj/b.py", "/proj/src/x.ts"]);
    expect(removedPaths({ tool: "bash", args: { command: "git rm -r old", workdir: "pkg" } }, d)).toEqual(["/proj/pkg/old"]);
    expect(removedPaths({ tool: "bash", args: { command: "ls -la" } }, d)).toEqual([]);
    expect(removedPaths({ tool: "apply_patch", args: { patchText: "*** Begin Patch\n*** Delete File: a.py\n*** Update File: b.py\n*** Move to: c.py\n*** End Patch" } }, d)).toEqual(["/proj/a.py", "/proj/b.py"]);
  });
  test("an answer citing a file the agent just deleted is not sent back", async () => {
    const e = await engine();
    mkdirSync(join(e.directory, "src"));
    await e.user("s", "delete the unused helper");
    await e.hooks["tool.execute.before"]({ tool: "bash", sessionID: "s" }, { args: { command: "rm src/helper.py" } });
    await e.hooks["tool.execute.after"]({ tool: "bash", args: { command: "rm src/helper.py" }, sessionID: "s" }, { output: "", metadata: { exit: 0 } });
    await e.hooks.event({ event: { type: "message.part.updated", properties: { part: { type: "text", text: "Done: src/helper.py:1 is gone.", sessionID: "s" } } } });
    await e.idle("s");
    expect(e.prompts.filter((p) => p.includes("do not exist"))).toEqual([]);
  });
});

describe("3. a same-call stop is its own kind and cannot be overwritten by a nudge", () => {
  test("five identical calls stop as same-call, not as a repair stall", () => {
    const t = new PlateauTracker();
    const search = { tool: "websearch", args: { q: "x" }, output: "none" };
    for (let i = 0; i < SAME_CALL_STOP_AFTER; i++) t.observe(search);
    expect(t.endRound()).toBe("stop");
    expect(t.stopKind).toBe("same-call");
    expect(t.repairStopped).toBe(false);
  });
  test("a repair nudge later in the same round does not replace the pending stop", () => {
    const t = new PlateauTracker();
    const search = { tool: "websearch", args: { q: "x" }, output: "none" };
    for (let i = 0; i < SAME_CALL_STOP_AFTER; i++) t.observe(search);
    const failing = check("FAILED tests/test_a.py::test_x - AssertionError", 1, "pytest");
    for (let i = 0; i < 3; i++) t.observe(failing);   // 3rd identical failure: a repair nudge
    expect(t.endRound()).toBe("stop");
    expect(t.stopKind).toBe("same-call");
  });
  test("the plugin tells the user and the model that the same call was repeating", async () => {
    const e = await engine();
    await e.user("s", "find the price");
    const search = { tool: "websearch", args: { query: "RKLB" } };
    for (let i = 0; i < SAME_CALL_STOP_AFTER; i++) {
      await e.hooks["tool.execute.after"]({ ...search, sessionID: "s" }, { output: "No results", metadata: {} });
      await e.hooks.event({ event: { type: "message.part.updated", properties: { part: { id: `p${i}`, type: "step-finish", sessionID: "s" } } } });
    }
    expect(e.toasts.at(-1)?.title).toBe("Stopped: repeating itself");
    expect(e.hooks["localcode.stopReason"]("s")).toContain("same tool call was repeated");
    expect(e.hooks["localcode.stopReason"]("s")).not.toContain("check has kept failing");
  });
});

describe("4. todos are kept per session and survive a restart", () => {
  test("switching sessions restores each session's own plan", async () => {
    const e = await engine();
    await e.user("A", "build A");
    await e.todos("A", [{ content: "write A", status: "pending" }]);
    await e.user("B", "build B");
    await e.todos("B", [{ content: "write B", status: "pending" }]);
    const back = await e.user("A", "continue");
    const text = back.map((p) => p.text).join("\n");
    expect(text).toContain("write A");
    expect(text).not.toContain("write B");
    // A restarted plugin (or the next headless run) reads the plan back from disk.
    const again = await engine(e.directory);
    const parts = await again.user("B", "continue");
    expect(parts.map((p) => p.text).join("\n")).toContain("write B");
  });
  test("an interrupted turn's plan is still dropped", async () => {
    const e = await engine();
    await e.user("A", "build A");
    await e.todos("A", [{ content: "write A", status: "pending" }]);
    await e.hooks.event({ event: { type: "session.error", properties: { sessionID: "A", error: { name: "MessageAbortedError" }, at: Date.now() + 1 } } });
    const parts = await e.user("A", "something else");
    expect(parts.map((p) => p.text).join("\n")).not.toContain("write A");
  });
});

test("6. the vision guard sees the prompt's image files and removes them from the prompt", async () => {
  const rt = runtime();
  const prev = process.env.LOCALCODE_CONTROL_URL;
  process.env.LOCALCODE_CONTROL_URL = "http://control.invalid";
  const request = spyOn(globalThis, "fetch").mockImplementation(async (url) => String(url).endsWith("/status") ? Response.json({ vision: false }) : Response.json({}));
  const dispose = await server.setup(rt.ctx);
  try {
    const image = { data: "AA==", mime: "image/png", source: { type: "inline" }, name: "shot.png" };
    const notes = { data: "AA==", mime: "text/plain", source: { type: "inline" }, name: "notes.txt" };
    const event: any = { sessionID: "ses", messageID: "m", prompt: { text: "what is this", files: [image, notes] }, metadata: {} };
    await rt.sessionHooks.get("prompt")!(event);
    expect(event.prompt.files).toEqual([notes]);
    expect(event.prompt.text).toBe("what is this");
    // File parts are not turn context.
    expect(event.metadata.localcode?.context ?? []).toEqual([]);
  } finally {
    await dispose();
    request.mockRestore();
    if (prev === undefined) delete process.env.LOCALCODE_CONTROL_URL; else process.env.LOCALCODE_CONTROL_URL = prev;
  }
});

describe("7. a late interrupt from an earlier turn does not disable the new turn", () => {
  const openTodoTurn = async () => {
    const e = await engine();
    await e.user("s", "build it");
    await e.todos("s", [{ content: "write app", status: "in_progress" }]);
    await e.hooks["tool.execute.after"]({ tool: "edit", args: { filePath: "app.py", oldString: "a", newString: "b" }, sessionID: "s" }, { output: "ok", metadata: {} });
    return e;
  };
  const interrupt = (e: any, props: any) => e.hooks.event({ event: { type: "session.error", properties: { sessionID: "s", error: { name: "MessageAbortedError" }, ...props } } });
  test("an interrupt that happened before the turn started is ignored", async () => {
    const e = await openTodoTurn();
    await interrupt(e, { reason: "user", at: Date.now() - 60_000 });
    await e.idle("s");
    expect(e.prompts.some((p) => p.includes("unfinished todo"))).toBe(true);
  });
  test("a superseded execution that started before the turn is ignored", async () => {
    const e = await openTodoTurn();
    await interrupt(e, { reason: "superseded", at: Date.now() + 5, startedAt: Date.now() - 60_000 });
    await e.idle("s");
    expect(e.prompts.some((p) => p.includes("unfinished todo"))).toBe(true);
  });
  test("an interrupt during the turn still pauses the gates", async () => {
    const e = await openTodoTurn();
    await interrupt(e, { reason: "user", at: Date.now() + 5 });
    await e.idle("s");
    expect(e.prompts).toEqual([]);
  });
  test("the adapter tags interrupts with when they happened and when the execution started", () => {
    const [ev] = engineEvents({ type: "session.execution.interrupted", created: 2000, data: { sessionID: "s", reason: "superseded" } }, "build", 1000);
    expect(ev.properties).toMatchObject({ sessionID: "s", reason: "superseded", at: 2000, startedAt: 1000, error: { name: "MessageAbortedError" } });
  });
});

test("8. a failed event subscription is reopened and logged", async () => {
  let calls = 0;
  const rt = runtime((signal) => ({
    async *[Symbol.asyncIterator]() {
      calls += 1;
      if (calls === 1) throw new Error("stream reset");
      yield { type: "session.execution.succeeded", data: { sessionID: "ses" } };
      await new Promise<void>((resolve) => signal.addEventListener("abort", () => resolve(), { once: true }));
    },
  }));
  const dispose = await server.setup(rt.ctx);
  try {
    await settle(() => calls >= 2, 200);
    expect(calls).toBeGreaterThanOrEqual(2);
    const log = join(projectStateDir(rt.directory), "localcode-plugin.log");
    await settle(() => existsSync(log) && readFileSync(log, "utf8").includes("event stream failed"));
    expect(readFileSync(log, "utf8")).toContain("event stream failed: stream reset");
  } finally { await dispose(); }
});

test("9. a subagent's agent does not relabel the parent's step, so output-limit continuation still fires", async () => {
  const rt = runtime();
  const dispose = await server.setup(rt.ctx);
  try {
    await rt.sessionHooks.get("prompt")!({ sessionID: "ses", messageID: "m", prompt: { text: "explain it" }, metadata: {} });
    // A subagent runs a tool while the parent waits.
    await rt.toolHooks.get("execute.before")!({ tool: "read", sessionID: "child-1", agent: "explore", input: { path: "x" } }).catch(() => {});
    await rt.sessionHooks.get("generate")!({ sessionID: "child-1", agent: "explore", system: [], messages: [], tools: {} });
    rt.publish({ type: "session.step.ended", id: "e1", data: { sessionID: "ses", finish: "length" } });
    rt.publish({ type: "session.execution.succeeded", data: { sessionID: "ses" } });
    await settle(() => rt.synthetic.length > 0);
    expect(rt.synthetic.some((s) => s.text.includes("output-token limit"))).toBe(true);
  } finally { await dispose(); }
});

test("10. the model name in place of __pending__ is fixed by the session's first request", async () => {
  const dir = tempDir();
  const prev = process.env.LOCALCODE_CONTROL_URL;
  process.env.LOCALCODE_CONTROL_URL = "http://control.invalid";
  let up = false;
  const request = spyOn(globalThis, "fetch").mockImplementation(async () => {
    if (!up) throw new Error("not reachable yet");
    return Response.json({ state: "ready", current: "Qwen 3.8" });
  });
  try {
    const e = await engine(dir);
    const system = () => ({ system: ["You are powered by the model __pending__."] });
    const first = system();
    await e.hooks["experimental.chat.system.transform"]({ agent: "build", sessionID: "s1" }, first);
    up = true;
    const second = system();
    await e.hooks["experimental.chat.system.transform"]({ agent: "build", sessionID: "s1" }, second);
    expect(second.system).toEqual(first.system);
    // Survives a restart of the plugin.
    const restarted = await engine(dir);
    const third = system();
    await restarted.hooks["experimental.chat.system.transform"]({ agent: "build", sessionID: "s1" }, third);
    expect(third.system).toEqual(first.system);
    // A new session gets the loaded name.
    const other = system();
    await e.hooks["experimental.chat.system.transform"]({ agent: "build", sessionID: "s2" }, other);
    expect(other.system[0]).toContain("Qwen 3.8");
  } finally {
    request.mockRestore();
    if (prev === undefined) delete process.env.LOCALCODE_CONTROL_URL; else process.env.LOCALCODE_CONTROL_URL = prev;
  }
});

describe("11. project walks", () => {
  test("the async walk finds what the sync walk finds", async () => {
    const dir = tempDir();
    mkdirSync(join(dir, "src"));
    writeFileSync(join(dir, "src", "a.ts"), "x");
    writeFileSync(join(dir, "b.py"), "x");
    writeFileSync(join(dir, "notes.md"), "x");
    expect((await filesCreatedSinceAsync(dir, 0)).sort()).toEqual(filesCreatedSince(dir, 0).sort());
  });
  test("old paths cannot exhaust the new-file limit and directory links are skipped", async () => {
    const { directory: root } = await engine();
    const { directory: other } = await engine();
    writeFileSync(join(other, "outside.ts"), "external");
    symlinkSync(other, join(root, "link"), "dir");
    writeFileSync(join(root, "a.ts"), "old");
    const existing = new Set(await filesCreatedSinceAsync(root, 0, 20000));
    expect(existing.has(join(root, "link", "outside.ts"))).toBe(false);
    writeFileSync(join(root, "z.ts"), "new");
    expect(await filesCreatedSinceAsync(root, 1, 1, existing)).toEqual([join(root, "z.ts")]);
  });
  test("a named write ignores unrelated files but still verifies its own code", async () => {
    const e = await engine();
    await e.user("s", "write the module");
    const args = { path: "module.py", content: "x = 1" };
    await e.hooks["tool.execute.before"]({ tool: "write", sessionID: "s" }, { args });
    writeFileSync(join(e.directory, args.path), args.content);
    await e.hooks["tool.execute.after"]({ tool: "write", sessionID: "s", args }, { metadata: {} });
    await Bun.sleep(5);
    writeFileSync(join(e.directory, "external.py"), "# TODO in another project");
    await e.hooks.event({ event: { type: "message.part.updated", properties: { part: { type: "text", text: "Done.", sessionID: "s" } } } });
    await e.idle("s");
    expect(e.prompts.join(" ")).toContain("smallest relevant existing check");
    expect(e.prompts.join(" ")).not.toContain("external.py");
  });
  test("named edits and shell-created files both retain placeholder checks", async () => {
    for (const tool of ["write", "edit", "bash"]) {
      const e = await engine();
      await e.user("s", "implement a module");
      const text = "raise NotImplementedError";
      const args = tool === "bash" ? { command: "generate" } : tool === "edit"
        ? { filePath: "module.py", oldString: "pass", newString: text }
        : { path: "module.py", content: text };
      if (tool === "edit") writeFileSync(join(e.directory, "module.py"), "pass");
      await e.hooks["tool.execute.before"]({ tool, sessionID: "s" }, { args });
      await Bun.sleep(5);
      writeFileSync(join(e.directory, "module.py"), text);
      await e.hooks["tool.execute.after"]({ tool, sessionID: "s", args }, { metadata: { exit: 0 } });
      await e.hooks.event({ event: { type: "message.part.updated", properties: { part: { type: "text", text: "Done.", sessionID: "s" } } } });
      await e.idle("s");
      expect(e.prompts.join(" ")).toContain("module.py: raise NotImplementedError");
    }
  });
  test("citation lookup resolves nested files without following directory links", async () => {
    const root = tempDir(), outside = tempDir();
    for (let i = 0; i < 20; i++) mkdirSync(join(root, "dir" + i));
    writeFileSync(join(root, "dir10", "note.md"), "a\nb");
    writeFileSync(join(outside, "external.ts"), "a");
    symlinkSync(outside, join(root, "external"), "dir");
    symlinkSync(root, join(root, "cycle"), "dir");
    expect(await missingCitations(root, "note.md:2 external.ts:1")).toEqual(["external.ts"]);
  });
  test("a turn of reads only never treats files that appear as the agent's", async () => {
    const e = await engine();
    await e.user("s", "what does main do?");
    await e.hooks["tool.execute.before"]({ tool: "read", sessionID: "s" }, { args: { filePath: "main.py" } });
    await e.hooks["tool.execute.after"]({ tool: "read", args: { filePath: "main.py" }, sessionID: "s" }, { output: "def main(): ...", metadata: {} });
    await Bun.sleep(5);
    writeFileSync(join(e.directory, "generated.py"), "x = 1\n");   // written by something else meanwhile
    await e.hooks.event({ event: { type: "message.part.updated", properties: { part: { type: "text", text: "It prints hello.", sessionID: "s" } } } });
    await e.idle("s");
    expect(e.prompts.filter((p) => p.includes("smallest relevant existing check"))).toEqual([]);
  });
});

describe("13. change reports: agent edits are per session, and a shell turn's changes are the agent's", () => {
  const withContext = async (run: () => Promise<void>) => {
    const mode = process.env.LOCALCODE_CONTEXT;
    process.env.LOCALCODE_CONTEXT = "full";
    try { await run(); } finally { if (mode === undefined) delete process.env.LOCALCODE_CONTEXT; else process.env.LOCALCODE_CONTEXT = mode; }
  };
  const report = (parts: any[]) => parts.map((p) => p.text).find((t: string) => t.startsWith("WORKSPACE CHANGED")) ?? "";
  test("files a bash command changed during the turn are not reported as outside changes", () => withContext(async () => {
    const e = await engine();
    writeFileSync(join(e.directory, "app.py"), "a\n");
    await e.user("s", "generate the client");
    await e.hooks["tool.execute.before"]({ tool: "bash", sessionID: "s" }, { args: { command: "python gen.py" } });
    writeFileSync(join(e.directory, "client.py"), "x\n");   // what the command wrote
    await e.hooks["tool.execute.after"]({ tool: "bash", args: { command: "python gen.py" }, sessionID: "s" }, { output: "", metadata: { exit: 0 } });
    await e.idle("s");
    expect(report(await e.user("s", "thanks"))).toBe("");
    // A change made after the turn ended is the user's and is reported.
    writeFileSync(join(e.directory, "user.py"), "y\n");
    expect(report(await e.user("s", "and now?"))).toContain("user.py");
  }));
  test("one session's edits do not hide changes from another session, and are reported again later", () => withContext(async () => {
    const e = await engine();
    const file = join(e.directory, "x.py");
    writeFileSync(file, "1\n");
    await e.user("B", "hello");
    await e.user("A", "edit x");
    writeFileSync(file, "2\n"); utimesSync(file, new Date(), new Date(Date.now() + 5_000));
    await e.hooks["tool.execute.after"]({ tool: "edit", args: { filePath: "x.py", oldString: "1", newString: "2" }, sessionID: "A" }, { output: "ok", metadata: {} });
    expect(report(await e.user("B", "anything new?"))).toContain("x.py");
    expect(report(await e.user("A", "thanks"))).toBe("");
    // Later the user edits x.py: A now hears about it (the agent's own edit no longer hides it).
    writeFileSync(file, "3\n"); utimesSync(file, new Date(), new Date(Date.now() + 10_000));
    expect(report(await e.user("A", "I changed it"))).toContain("x.py");
  }));
});

describe("loop-breaker state is per session", () => {
  const search = { tool: "websearch", args: { query: "RKLB" } };
  const loop = async (e: any, sid: string) => {
    for (let i = 0; i < SAME_CALL_STOP_AFTER; i++) {
      await e.hooks["tool.execute.after"]({ ...search, sessionID: sid }, { output: "No results", metadata: {} });
      await e.hooks.event({ event: { type: "message.part.updated", properties: { part: { id: `${sid}-p${i}`, type: "step-finish", sessionID: sid } } } });
    }
  };
  test("typing into another session keeps the first session's stop", async () => {
    const e = await engine();
    await e.user("A", "find the price");
    await loop(e, "A");
    expect(e.hooks["localcode.stopReason"]("A")).toContain("same tool call was repeated");
    await e.user("B", "something else");
    // A is still stopped: its next request forbids tools and its tool calls are refused.
    expect(e.hooks["localcode.stopReason"]("A")).toContain("same tool call was repeated");
    await expect(e.hooks["tool.execute.before"]({ tool: "read", sessionID: "A" }, { args: {} })).rejects.toThrow("LocalCode stopped this task");
    // B starts clean.
    expect(e.hooks["localcode.stopReason"]("B")).toBe("");
    await expect(e.hooks["tool.execute.before"]({ tool: "read", sessionID: "B" }, { args: {} })).resolves.toBeUndefined();
  });
  test("another session's tool calls never feed the active session's tracker", async () => {
    const e = await engine();
    await e.user("A", "first");
    await e.user("B", "second");
    // A keeps looping in the background while B is the session being typed in.
    await loop(e, "A");
    expect(e.hooks["localcode.stopReason"]("B")).toBe("");
    // B's own repeats still stop B.
    await loop(e, "B");
    expect(e.hooks["localcode.stopReason"]("B")).toContain("same tool call was repeated");
  });
  test("a new typed message clears only that session's stop", async () => {
    const e = await engine();
    await e.user("A", "find the price");
    await loop(e, "A");
    await e.user("A", "try again");
    expect(e.hooks["localcode.stopReason"]("A")).toBe("");
  });
});

test("open todo numbers stay stable after a restart even with hidden closed items", async () => {
  const e = await engine();
  await e.user("A", "plan");
  await e.todos("A", [{content:"first",status:"completed"}, {content:"second",status:"pending"}]);
  const again = await engine(e.directory);
  const parts = await again.user("A", "continue");
  expect(parts.map(p => p.text).join("\n")).toContain("2. [ ] second");
});
