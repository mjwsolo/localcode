/** Regressions for the rc3 review of the UI plugin (engine `localcode.ts`, v2 adapter `server.ts`). */
import { afterAll, describe, expect, spyOn, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Plugin, { projectStateDir } from "../../src/localcode/ui/plugin/localcode";
import server, { engineEvents } from "../../src/localcode/ui/plugin/server";

const P = Plugin as any;
const { SAME_CALL_STOP_AFTER } = P;

const dirs: string[] = [];
const tempDir = (prefix = "rc3-") => { const d = mkdtempSync(join(tmpdir(), prefix)); dirs.push(d); return d; };
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });
const tick = () => new Promise((r) => setTimeout(r, 0));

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

describe("3. a same-call stop", () => {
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

test("10. the model name in place of __pending__ is fixed by the session's first successful lookup", async () => {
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
    const unknown = system();
    await e.hooks["experimental.chat.system.transform"]({ agent: "build", sessionID: "s1" }, unknown);
    up = true;
    // A lookup that failed is tried again, not kept for the whole session.
    const restartedEarly = await engine(dir);
    const first = system();
    await restartedEarly.hooks["experimental.chat.system.transform"]({ agent: "build", sessionID: "s1" }, first);
    expect(first.system[0]).toContain("Qwen 3.8");
    const second = system();
    await restartedEarly.hooks["experimental.chat.system.transform"]({ agent: "build", sessionID: "s1" }, second);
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
