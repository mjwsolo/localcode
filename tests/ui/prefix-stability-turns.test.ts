/**
 * The cached prompt prefix must stay byte-identical across the things that happen inside a turn:
 * a LocalCode nudge, a screenshot in a tool result, and the plateau stop. Each test drives the real
 * server plugin's request hooks (the exact messages and tools sent to the model) and checks that the
 * earlier request is an unchanged prefix of the next one. Any rewrite of an earlier turn, or a change
 * to the tool list, makes llama-server re-read the conversation from its system-prompt checkpoint.
 */
import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import plugin from "../../src/localcode/ui/plugin/server";
import { approxTokens, leanBoundary, leanMessages, leanMinimum, MEDIA_TOKENS, pruneCandidates } from "../../src/localcode/ui/plugin/context";
import LocalcodePluginDefault from "../../src/localcode/ui/plugin/localcode";

const { SAME_CALL_STOP_AFTER } = LocalcodePluginDefault as any;
const directories: string[] = [];
afterAll(() => { for (const directory of directories) rmSync(directory, { recursive: true, force: true }); });

let mode: string | undefined;
beforeEach(() => { mode = process.env.LOCALCODE_CONTEXT; process.env.LOCALCODE_CONTEXT = "minimal"; });
afterEach(() => { if (mode === undefined) delete process.env.LOCALCODE_CONTEXT; else process.env.LOCALCODE_CONTEXT = mode; });

function fakeRuntime(budget?: { context: number; input: number; output: number }) {
  const directory = mkdtempSync(join(tmpdir(), "localcode-prefix-"));
  directories.push(directory);
  const sessionHooks = new Map<string, (event: any) => Promise<void> | void>();
  const toolHooks = new Map<string, (event: any) => Promise<void> | void>();
  const tools: any[] = [];
  const queue: any[] = [];
  let wake: (() => void) | undefined;
  const ctx = {
    location: { directory },
    rpc: { async register() { return { events: { async emit() {} } }; } },
    model: { async list() { return { data: budget ? [{ providerID: "localcode", id: "m", limit: budget }] : [] }; } },
    tool: {
      async transform(fn: (editor: any) => void) { fn({ add: (tool: any) => tools.push(tool) }); },
      async hook(name: string, fn: any) { toolHooks.set(name, fn); },
    },
    session: {
      async hook(name: string, fn: any) { sessionHooks.set(name, fn); },
      async get() { return { agent: "build" }; },
      async synthetic() {},
      async interrupt() {},
    },
    storage: undefined,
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
  return { ctx, sessionHooks, toolHooks, publish(event: any) { queue.push(event); wake?.(); } };
}

const SYSTEM = [{ type: "text", text: "You are a coding agent." }];
const TOOLS = () => ({
  read: { description: "Read a file", input: { type: "object", properties: { path: { type: "string" } } } },
  shell: { description: "Run a command", input: { type: "object", properties: { command: { type: "string" } } } },
});
const user = (text: string) => ({ role: "user", content: [{ type: "text", text }] });
const nudge = (text: string) => ({ role: "user", content: text, metadata: { localcode: { nudge: true } } });
const call = (id: string, name = "read") => ({ role: "assistant", content: [{ type: "tool-call", id, name, input: { path: `${id}.py` } }] });
const output = (id: string, value: string, name = "read") => ({ role: "tool", content: [{ type: "tool-result", id, name, result: { type: "text", value } }] });
// A 1280x800 PNG screenshot is a few hundred kilobytes of base64.
const screenshot = (id: string) => ({ role: "tool", content: [{ type: "tool-result", id, name: "read", result: { type: "content", value: [
  { type: "text", text: "Image read successfully" },
  { type: "media", mediaType: "image/png", data: "iVBORw0KGgo".repeat(30_000) },
] } }] });

/** Run one request through the plugin's context hook and return what would be sent. */
async function send(runtime: ReturnType<typeof fakeRuntime>, messages: any[], sessionID = "ses") {
  const event: any = { sessionID, agent: "build", model: { providerID: "localcode", id: "m" }, system: structuredClone(SYSTEM), tools: TOOLS(), messages: structuredClone(messages), options: {} };
  await runtime.sessionHooks.get("context")!(event);
  return { system: JSON.stringify(event.system), tools: JSON.stringify(event.tools), messages: event.messages.map((message: any) => JSON.stringify(message)) };
}

/** The earlier request is a byte-identical prefix of the later one: same system, same tools, same leading messages. */
function expectPrefix(earlier: Awaited<ReturnType<typeof send>>, later: Awaited<ReturnType<typeof send>>) {
  expect(later.system).toBe(earlier.system);
  expect(later.tools).toBe(earlier.tools);
  expect(later.messages.length).toBeGreaterThanOrEqual(earlier.messages.length);
  expect(later.messages.slice(0, earlier.messages.length)).toEqual(earlier.messages);
}

test("a screenshot costs its image tokens, not its base64 length", () => {
  const shot = screenshot("s1");
  expect(JSON.stringify(shot).length).toBeGreaterThan(300_000);
  expect(approxTokens(shot)).toBeLessThan(MEDIA_TOKENS + 100);
  expect(approxTokens({ type: "text", text: "x".repeat(4000) })).toBeGreaterThanOrEqual(1000);
});

test("a nudge does not move the abbreviation boundary or the pruning window", () => {
  const history = [user("turn 1"), call("c1"), output("c1", "x".repeat(12_000)), user("turn 2"), call("c2"), output("c2", "w".repeat(12_000)),
    user("turn 3"), call("c3"), output("c3", "y".repeat(40_000))];
  const options = { minimum: 1024 };
  const before = leanBoundary(history, options);
  expect(before).toBe(3);
  const withNudge = [...history, nudge("No new progress for 6 steps.")];
  expect(leanBoundary(withNudge, options)).toBe(before);
  // The current turn's own tool output is kept whole after the nudge.
  expect(leanMessages(withNudge, false, options)[8].content[0].result.value.length).toBe(40_000);
  // The nudge is not a turn: turn 3's output stays inside the last two turns and is not pruned.
  expect(pruneCandidates(withNudge, { protect: 1000, minimum: 1000 }, new Set(["c1"]))).toEqual([]);
});

test("a screenshot in an older turn is not a saving worth an abbreviation step", () => {
  const history = [user("look at the page"), call("s1"), screenshot("s1"), { role: "assistant", content: [{ type: "text", text: "Seen." }] },
    user("turn 2"), call("c2"), output("c2", "ok"), user("turn 3"), call("c3"), output("c3", "ok")];
  expect(leanBoundary(history, { minimum: leanMinimum(0) })).toBe(0);
});

test("the prefix is byte-identical before and after a nudge", async () => {
  const runtime = fakeRuntime({ context: 16384, input: 8192, output: 4096 });
  const dispose = await plugin.setup(runtime.ctx);
  try {
    const history = [user("turn 1"), call("c1"), output("c1", "x".repeat(12_000)), user("turn 2"), call("c2"), output("c2", "y".repeat(12_000))];
    const first = await send(runtime, history);
    const second = await send(runtime, [...history, nudge("No new progress for 6 steps. Finish now.")]);
    expectPrefix(first, second);
    // and the steps after the nudge keep it
    const third = await send(runtime, [...history, nudge("No new progress for 6 steps. Finish now."), call("c3"), output("c3", "z".repeat(12_000))]);
    expectPrefix(second, third);
  } finally {
    await dispose();
  }
});

test("the prefix is byte-identical across a screenshot turn and the next user message", async () => {
  const runtime = fakeRuntime();
  const dispose = await plugin.setup(runtime.ctx);
  try {
    const history = [user("look at the page"), call("s1"), screenshot("s1"), { role: "assistant", content: [{ type: "text", text: "The button is misaligned." }] }];
    const first = await send(runtime, history);
    const second = await send(runtime, [...history, user("fix it")]);
    expectPrefix(first, second);
  } finally {
    await dispose();
  }
});

test("the stop keeps the tool list and only asks the server for a text answer", async () => {
  const runtime = fakeRuntime();
  const dispose = await plugin.setup(runtime.ctx);
  try {
    await runtime.sessionHooks.get("prompt")!({ sessionID: "ses", messageID: "m1", prompt: { text: "what is the price" }, metadata: {} });
    const history = [user("what is the price"), call("w1", "websearch"), output("w1", "No results", "websearch")];
    const first = await send(runtime, history);
    // The same search with the same result until LocalCode stops the task.
    const search = { tool: "websearch", sessionID: "ses", input: { query: "price" } };
    for (let i = 0; i < SAME_CALL_STOP_AFTER; i++) {
      await runtime.toolHooks.get("execute.after")!({ ...search, status: "completed", result: { content: [{ type: "text", text: "No results" }] } });
      runtime.publish({ type: "session.step.ended", id: `step-${i}`, data: { sessionID: "ses", finish: "tool-calls" } });
      await Bun.sleep(5);
    }
    await expect(runtime.toolHooks.get("execute.before")!(search)).rejects.toThrow("stopped");

    const stopped = await send(runtime, history);
    expectPrefix(first, stopped);
    expect(stopped.messages).toHaveLength(first.messages.length + 1);
    expect(stopped.messages.at(-1)).toContain("LocalCode stopped this task");

    // The HTTP body gets tool_choice "none"; tools stay in it.
    const body = JSON.stringify({ model: "m", messages: [], tools: [{ type: "function", function: { name: "read" } }] });
    const http: any = { sessionID: "ses", kind: "primary", request: new Request("http://127.0.0.1:1/v1/chat/completions", { method: "POST", headers: { "content-type": "application/json" }, body }) };
    await runtime.sessionHooks.get("http.request")!(http);
    const sent = JSON.parse(await http.request.text());
    expect(sent.tool_choice).toBe("none");
    expect(sent.tools).toHaveLength(1);
    // Another session, or a side request, is left alone.
    for (const other of [{ sessionID: "other", kind: "primary" }, { sessionID: "ses", kind: "title" }]) {
      const request = new Request("http://127.0.0.1:1/v1/chat/completions", { method: "POST", body });
      const event: any = { ...other, request };
      await runtime.sessionHooks.get("http.request")!(event);
      expect(event.request).toBe(request);
    }
  } finally {
    await dispose();
  }
});

test("a budget measured again mid-session does not change which old reads stay whole", async () => {
  const limit = { context: 131072, input: 90_000, output: 8192 };
  const runtime = fakeRuntime(limit);
  const dispose = await plugin.setup(runtime.ctx);
  try {
    const turns = (n: number) => Array.from({ length: n }, (_, i) =>
      [user(`turn ${i}`), call(`r${i}`), output(`r${i}`, "r".repeat(5_000)), call(`c${i}`, "skill"), output(`c${i}`, "s", "skill"),
        call(`g${i}`, "grep"), output(`g${i}`, "x".repeat(i === 2 ? 80_000 : 400), "grep")]).flat();
    const first = await send(runtime, turns(5));
    expect(first.messages[20].length).toBeLessThan(2_000);   // the first three turns were abbreviated
    limit.input = 50_000;
    const second = await send(runtime, [...turns(5), user("next")]);
    expectPrefix(first, second);
  } finally {
    await dispose();
  }
});

test("a restart sends the same abbreviated and cleared history", async () => {
  const runtime = fakeRuntime({ context: 16384, input: 8192, output: 4096 });
  // Turn 3 clears some of the first results. Turn 4 clears nothing more: the extra saving is too small.
  const turns = [16, 3, 4, 1].map((count, i) => [user(`turn ${i}`), ...Array.from({ length: count }, (_, n) =>
    [call(`c${i}-${n}`, "grep"), output(`c${i}-${n}`, "x".repeat(760), "grep")]).flat()]);
  const history = turns.flat();
  let dispose = await plugin.setup(runtime.ctx);
  let before: Awaited<ReturnType<typeof send>> | undefined;
  for (let n = 1; n <= turns.length; n++) before = await send(runtime, turns.slice(0, n).flat(), "ses_restart");
  expect(before!.messages.filter((message) => message.includes("content cleared")).length).toBeGreaterThan(0);
  await dispose();
  dispose = await plugin.setup(runtime.ctx);
  try {
    expectPrefix(before!, await send(runtime, [...history, nudge("go on")], "ses_restart"));
  } finally {
    await dispose();
  }
});

test("a message that makes the chat due for compaction does not abbreviate another turn first", async () => {
  const runtime = fakeRuntime({ context: 32768, input: 16384, output: 8192 });
  const dispose = await plugin.setup(runtime.ctx);
  try {
    const history = Array.from({ length: 3 }, (_, i) =>
      [user(`turn ${i}`), call(`c${i}`, "grep"), output(`c${i}`, "x".repeat(20_000), "grep")]).flat();
    const coding = await send(runtime, history);
    const event: any = { sessionID: "ses", agent: "build", model: { providerID: "localcode", id: "m" }, system: structuredClone(SYSTEM),
      tools: TOOLS(), messages: structuredClone([...history, user("one more thing")]), options: {} };
    await runtime.sessionHooks.get("compaction")!(event);
    const summary = event.messages.map((message: any) => JSON.stringify(message));
    expect(summary.slice(0, history.length)).toEqual(coding.messages);
    expect(summary[history.length]).toContain("one more thing");
  } finally {
    await dispose();
  }
});

test("the same model loaded with a much smaller context abbreviates for that context", async () => {
  const limit = { context: 131072, input: 65_536, output: 8192 };
  const runtime = fakeRuntime(limit);
  const dispose = await plugin.setup(runtime.ctx);
  try {
    const history = Array.from({ length: 4 }, (_, i) =>
      [user(`turn ${i}`), call(`c${i}`, "grep"), output(`c${i}`, "x".repeat(20_000), "grep")]).flat();
    const large = await send(runtime, history);
    expect(large.messages[2].length).toBeGreaterThan(20_000);
    limit.context = 16384; limit.input = 10_922;
    const small = await send(runtime, [...history, user("next")]);
    expect(small.messages[2].length).toBeLessThan(2_000);
  } finally {
    await dispose();
  }
});
