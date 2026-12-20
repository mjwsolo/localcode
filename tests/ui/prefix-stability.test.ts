// The cached prompt prefix: what LocalCode sends must only grow at the end, except in rare, large
// steps. Also: LocalCode writes nothing of its own into the user's project folder.
import { expect, test } from "bun:test";
import { existsSync, mkdtempSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { isTurnStart, turnStartIndices } from "../../src/localcode/ui/plugin/context";
import { projectStateDir } from "../../src/localcode/ui/plugin/localcode";
import server, { splitSessionInstructions, stableTools, withSessionContext } from "../../src/localcode/ui/plugin/server";

const typed = (text: string) => ({ role: "user", metadata: { localcode: { turn: true } }, content: [{ type: "text", text }] });

test("a message typed mid-turn continues that turn; one queued after the answer starts a new one", () => {
  const messages = [
    typed("fix it"),
    { role: "assistant", content: [{ type: "tool-call", id: "c1", name: "read", input: { path: "a.py" } }] },
    { role: "tool", content: [{ type: "tool-result", id: "c1", name: "read", result: { type: "text", value: "x = 1" } }] },
    { role: "user", metadata: { localcode: { mid: "m2" } }, content: [{ type: "text", text: "also the readme" }] },
    { role: "assistant", content: [{ type: "text", text: "Done." }] },
    { role: "user", metadata: { localcode: { mid: "m3" } }, content: [{ type: "text", text: "and then the tests" }] },
  ];
  expect(isTurnStart(messages[3], true, messages[2])).toBe(false);
  expect(isTurnStart(messages[5], true, messages[4])).toBe(true);
  expect(turnStartIndices(messages)).toEqual([0, 5]);
});

test("per-session instructions leave the system message and lead the first user message", () => {
  const system = [
    { type: "text", text: "You are localcode." },
    { type: "text", text: "Today's date: X\n\nenv: /a\n\nproject rules", metadata: { experimental: { instructions: [
      { key: "core/date", text: "Today's date: X" },
      { key: "core/environment", text: "env: /a" },
      { key: "core/instructions", text: "project rules" },
    ] } } },
  ];
  const split = splitSessionInstructions(system);
  expect(split.system.map((p) => p.text)).toEqual(["You are localcode.", "project rules"]);
  expect(split.session).toBe("Today's date: X\n\nenv: /a");
  const messages = withSessionContext([typed("hello"), { role: "assistant", content: [] }, typed("again")], split.session);
  expect(messages[0].content[0].text).toBe("Today's date: X\n\nenv: /a\n\n");
  expect(messages[0].content[1].text).toBe("hello");
  expect(messages[2].content).toHaveLength(1);
  // Without instruction metadata nothing moves.
  expect(splitSessionInstructions([{ type: "text", text: "plain" }])).toEqual({ system: [{ type: "text", text: "plain" }], session: "" });
});

test("tools keep the session's first order; tools that arrive later go at the end", () => {
  const order: string[] = [];
  const first = stableTools({ edit: 1, read: 2, shell: 3 }, order);
  expect(Object.keys(first)).toEqual(["edit", "read", "shell"]);
  // The runtime sorts by name, so computer_* would land first.
  const later = stableTools({ computer_click: 4, edit: 1, read: 2, shell: 3 }, order);
  expect(Object.keys(later)).toEqual(["edit", "read", "shell", "computer_click"]);
  const off = stableTools({ edit: 1, read: 2, shell: 3 }, order);
  expect(Object.keys(off)).toEqual(["edit", "read", "shell"]);
  expect(Object.keys(stableTools({ computer_click: 4, edit: 1, read: 2, shell: 3 }, order))).toEqual(["edit", "read", "shell", "computer_click"]);
});

function runtime() {
  const directory = mkdtempSync(join(tmpdir(), "prefix-adapter-"));
  writeFileSync(join(directory, "a.py"), "x = 1\n");
  const sessionHooks = new Map<string, (event: any) => any>();
  const toolHooks = new Map<string, (event: any) => any>();
  const queue: any[] = [];
  let wake: (() => void) | undefined;
  const ctx = {
    location: { directory },
    rpc: { async register() { return { events: { async emit() {} } }; } },
    tool: { async transform(fn: any) { fn({ add() {} }); }, async hook(name: string, fn: any) { toolHooks.set(name, fn); } },
    model: { async list() { return []; } },
    session: {
      async hook(name: string, fn: any) { sessionHooks.set(name, fn); },
      async get() { return { agent: "build" }; },
      async synthetic() {},
      async interrupt() {},
    },
    event: {
      subscribe({ signal }: { signal: AbortSignal }) {
        return { async *[Symbol.asyncIterator]() {
          while (!signal.aborted) {
            if (queue.length) { yield queue.shift(); continue; }
            await new Promise<void>((resolve) => { wake = resolve; signal.addEventListener("abort", () => resolve(), { once: true }); });
          }
        } };
      },
    },
  };
  return { ctx, directory, sessionHooks, toolHooks, publish(event: any) { queue.push(event); wake?.(); } };
}
const settle = async (until: () => boolean) => { for (let i = 0; i < 100 && !until(); i++) await Bun.sleep(10); };

test("typed while the agent works: marked as mid-turn, and the turn's gates are not reset", async () => {
  const rt = runtime();
  const dispose = await server.setup(rt.ctx);
  try {
    const prompt = rt.sessionHooks.get("prompt")!;
    const first = { sessionID: "ses", messageID: "m1", prompt: { text: "fix it" }, metadata: {}, delivery: "steer" };
    await prompt(first);
    expect(first.metadata).toEqual({ localcode: { turn: true } });
    rt.publish({ type: "session.execution.started", created: Date.now(), data: { sessionID: "ses" } });
    await Bun.sleep(30);
    const steer = { sessionID: "ses", messageID: "m2", prompt: { text: "also the readme" }, metadata: {}, delivery: "steer" };
    await prompt(steer);
    expect(steer.metadata).toEqual({ localcode: { mid: "m2" } });
    rt.publish({ type: "session.execution.succeeded", data: { sessionID: "ses" } });
    await Bun.sleep(30);
    const next = { sessionID: "ses", messageID: "m3", prompt: { text: "thanks" }, metadata: {}, delivery: "steer" };
    await prompt(next);
    expect(next.metadata).toEqual({ localcode: { turn: true } });
  } finally { await dispose(); }
});

test("a session leaves nothing new in the project folder except the user's own files", async () => {
  const rt = runtime();
  const dispose = await server.setup(rt.ctx);
  try {
    const prompt = rt.sessionHooks.get("prompt")!;
    await prompt({ sessionID: "ses", messageID: "m1", prompt: { text: "fix it" }, metadata: {} });
    const event = { sessionID: "ses", agent: "build", model: { providerID: "localcode", id: "m" }, system: [{ type: "text", text: "sys" }],
      messages: [typed("fix it")], tools: { read: { description: "r", input: {} }, shell: { description: "s", input: {} } } };
    await rt.sessionHooks.get("context")!(event);
    const before = rt.toolHooks.get("execute.before")!;
    const after = rt.toolHooks.get("execute.after")!;
    for (const command of ["pytest | tail -1", "echo hi"]) {
      const call = { tool: "shell", sessionID: "ses", agent: "build", input: { command } };
      await before(call);
      await after({ ...call, status: "completed", result: { content: "ok", metadata: { exit: 0 } } });
    }
    await rt.toolHooks.get("execute.before")!({ tool: "read", sessionID: "ses", agent: "build", input: { path: "/nowhere/" + rt.directory + "/a.py" } }).catch(() => {});
    rt.publish({ type: "session.execution.succeeded", data: { sessionID: "ses" } });
    await settle(() => existsSync(projectStateDir(rt.directory)));
    expect(readdirSync(rt.directory)).toEqual(["a.py"]);
    // State and the log live per user instead.
    expect(projectStateDir(rt.directory).startsWith(rt.directory)).toBe(false);
    expect(readdirSync(projectStateDir(rt.directory)).length).toBeGreaterThan(0);
  } finally { await dispose(); }
});

test("the environment note shortens only identical roots and leaves other instructions alone", () => {
  const text = "  Working directory: /repo/a b\n  Workspace root folder: /repo/a b"
  const split = (value: string, key = "core/environment") =>
    splitSessionInstructions([{ metadata: { experimental: { instructions: [{ key, text: value }] } } }]).session
  expect(split(text)).toBe("  Working directory: . (workspace root)\n  Absolute path: /repo/a b")
  expect(split(text, "core/date")).toBe(text)
  expect(split(text + "-other")).toBe(text + "-other")
  expect(split(text.replace("a b\n", "a b/src\n"))).toBe(text.replace("a b\n", "a b/src\n"))
})
