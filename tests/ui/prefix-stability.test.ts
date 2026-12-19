// The cached prompt prefix: what LocalCode sends must only grow at the end, except in rare, large
// steps. Also: LocalCode writes nothing of its own into the user's project folder.
import { expect, test } from "bun:test";
import { existsSync, mkdtempSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { isTurnStart, leanBoundary, leanMessages, leanMinimum, turnStartIndices } from "../../src/localcode/ui/plugin/context";
import Plugin, { projectStateDir } from "../../src/localcode/ui/plugin/localcode";
import server, { splitSessionInstructions, stableTools, withSessionContext } from "../../src/localcode/ui/plugin/server";

const typed = (text: string) => ({ role: "user", metadata: { localcode: { turn: true } }, content: [{ type: "text", text }] });
const turn = (n: number, size: number) => [
  typed("request " + n),
  { role: "assistant", content: [{ type: "reasoning", text: "thinking " + n }, { type: "tool-call", id: "c" + n, name: "shell", input: { command: "seq " + n } }] },
  { role: "tool", content: [{ type: "tool-result", id: "c" + n, name: "shell", result: { type: "text", value: String(n).repeat(size) } }] },
  { role: "assistant", content: [{ type: "text", text: "done " + n }] },
];
const conversation = (turns: number, size: number) => Array.from({ length: turns }, (_, i) => turn(i + 1, size)).flat();
const sent = (messages: any[], minimum: number) => leanMessages(messages, false, { minimum }).map((m) => JSON.stringify(m));

test("a follow-up keeps the earlier turns byte-identical until a large enough step", () => {
  const minimum = 20_000;
  let previous: string[] = [];
  const breaks: number[] = [];
  for (let turns = 1; turns <= 12; turns++) {
    const now = sent(conversation(turns, 3000), minimum);
    // The first changed message: anything before it is reused from the cache.
    const changed = previous.findIndex((m, i) => m !== now[i]);
    if (changed >= 0) breaks.push(turns);
    previous = now;
  }
  // ~3,000 characters saved per turn: one step every 7 turns, not one per message.
  expect(breaks.length).toBeGreaterThan(0);
  expect(breaks.length).toBeLessThanOrEqual(2);
});

test("the last two turns are never abbreviated, and a step once taken never moves", () => {
  const messages = conversation(6, 9000);
  const boundary = leanBoundary(messages, { minimum: 1 });
  const starts = turnStartIndices(messages);
  expect(boundary).toBe(starts.at(-2));
  const lean = leanMessages(messages, false, { minimum: 1 });
  expect(lean.at(-2).content[0].result.value).toHaveLength(9000);          // current turn
  expect(lean[starts.at(-2)! + 2].content[0].result.value).toHaveLength(9000); // previous turn
  expect(lean[2].content[0].result.value.length).toBeLessThanOrEqual(800);  // older
  expect(lean[1].content.some((p: any) => p.type === "reasoning")).toBe(false);
  // More turns: every earlier abbreviated message stays exactly as it was.
  const more = sent(conversation(9, 9000), 1);
  const before = sent(messages, 1);
  for (let i = 0; i < boundary; i++) expect(more[i]).toBe(before[i]);
});

test("the step size follows the input budget in powers of two", () => {
  expect(leanMinimum(0)).toBe(8192 * 4);
  expect(leanMinimum(6_000)).toBe(2048 * 4);
  expect(leanMinimum(24_000)).toBe(4096 * 4);
  expect(leanMinimum(32_000)).toBe(4096 * 4);
  expect(leanMinimum(43_690)).toBe(8192 * 4);
  expect(leanMinimum(65_536)).toBe(16384 * 4);
});

test("a message typed mid-turn continues that turn; one queued after the answer starts a new one", () => {
  const big = "r".repeat(5000);
  const messages = [
    typed("fix it"),
    { role: "assistant", content: [{ type: "tool-call", id: "c1", name: "read", input: { path: "a.py" } }] },
    { role: "tool", content: [{ type: "tool-result", id: "c1", name: "read", result: { type: "text", value: big } }] },
    { role: "user", metadata: { localcode: { mid: "m2" } }, content: [{ type: "text", text: "also the readme" }] },
    { role: "assistant", content: [{ type: "text", text: "Done." }] },
    { role: "user", metadata: { localcode: { mid: "m3" } }, content: [{ type: "text", text: "and then the tests" }] },
  ];
  expect(isTurnStart(messages[3], true, messages[2])).toBe(false);
  expect(isTurnStart(messages[5], true, messages[4])).toBe(true);
  expect(turnStartIndices(messages)).toEqual([0, 5]);
  expect(leanMessages(messages.slice(0, 4), false, { keep: 1, minimum: 0 })[2].content[0].result.value).toBe(big);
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

test("a passing check stays valid after a non-code edit, and goes stale after a code edit", () => {
  const { progressOf, newProgressMemory } = Plugin as any;
  const mem = newProgressMemory();
  progressOf({ tool: "bash", args: { command: "pytest -q" }, output: "3 passed in 0.12s", metadata: { exit: 0 } }, mem, "/p");
  expect(mem.lastCheckPassed).toBe(true);
  progressOf({ tool: "edit", args: { filePath: "README.md" }, metadata: { diff: "a" } }, mem, "/p");
  expect(mem.lastCheckPassed).toBe(true);
  progressOf({ tool: "edit", args: { filePath: "app.py" }, metadata: { diff: "b" } }, mem, "/p");
  expect(mem.lastCheckPassed).toBe(null);
});

test("minimal environment shortens only identical roots and leaves other instructions alone", () => {
  const text = "  Working directory: /repo/a b\n  Workspace root folder: /repo/a b"
  const split = (value: string, minimal: boolean, key = "core/environment") =>
    splitSessionInstructions([{ metadata: { experimental: { instructions: [{ key, text: value }] } } }], minimal).session
  expect(split(text, true)).toBe("  Working directory: . (workspace root)\n  Absolute path: /repo/a b")
  expect(split(text, false)).toBe(text)
  expect(split(text, true, "core/date")).toBe(text)
  expect(split(text + "-other", true)).toBe(text + "-other")
  expect(split(text.replace("a b\n", "a b/src\n"), true)).toBe(text.replace("a b\n", "a b/src\n"))
})

test("same-model compaction retains the coding turn's read allowance and history prefix", async () => {
  const rt = runtime();
  const model = { providerID: "localcode", id: "coding" };
  const original = process.env.LOCALCODE_CONTEXT;
  process.env.LOCALCODE_CONTEXT = "minimal";
  const dispose = await server.setup({ ...rt.ctx, model: { list: async () => [{ ...model, limit: { input: 131072 } }] } });
  try {
    const request = (selected = model) => {
      const messages = [...turn(0, 4000), ...turn(1, 160000), ...turn(2, 6000), ...turn(3, 6000)];
      messages[1].content[1].name = "read";
      messages[2].content[0].name = "read";
      return { sessionID: "prefix", agent: "build", model: selected, system: [], messages, tools: {} };
    };
    const coding = request();
    const summary = request();
    await rt.sessionHooks.get("context")!(coding);
    await rt.sessionHooks.get("compaction")!(summary);
    expect(coding.messages[2].content[0].result.value.length).toBe(4000);
    expect(coding.messages[6].content[0].result.value.length).toBeLessThan(1000);
    expect(summary.messages[2].content[0].result.value.length).toBe(4000);
    expect(JSON.stringify(summary.messages.slice(0, coding.messages.length))).toBe(JSON.stringify(coding.messages));
    const other = request({ ...model, id: "small" });
    await rt.sessionHooks.get("compaction")!(other);
    expect(other.messages[2].content[0].result.value.length).toBeLessThan(1000);
  } finally {
    if (original === undefined) delete process.env.LOCALCODE_CONTEXT;
    else process.env.LOCALCODE_CONTEXT = original;
    await dispose();
  }
});
