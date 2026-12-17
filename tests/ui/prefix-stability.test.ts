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
import plugin, { textOnlyRequest } from "../../src/localcode/ui/plugin/server";
import { approxTokens, leanBoundary, leanMessages, MEDIA_TOKENS, pruneCandidates } from "../../src/localcode/ui/plugin/context";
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
  const history = [user("turn 1"), call("c1"), output("c1", "x".repeat(12_000)), user("turn 2"), call("c2"), output("c2", "y".repeat(40_000))];
  const before = leanBoundary(history, 0, 1024);
  expect(before).toBe(3);
  const withNudge = [...history, nudge("No new progress for 6 steps.")];
  expect(leanBoundary(withNudge, before, 1024)).toBe(before);
  // The current turn's own tool output is kept whole after the nudge.
  expect(leanMessages(withNudge, false, before)[5].content[0].result.value.length).toBe(40_000);
  // The nudge is not a turn: turn 2's output stays inside the last two turns and is not pruned.
  expect(pruneCandidates(withNudge, { protect: 1000, minimum: 1000 }, new Set(["c1"]))).toEqual([]);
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

test("a text-only body sets tool_choice none and leaves tool-less bodies alone", () => {
  expect(JSON.parse(textOnlyRequest(JSON.stringify({ tools: [{ type: "function" }], tool_choice: "auto" }))!)).toEqual({ tools: [{ type: "function" }], tool_choice: "none" });
  expect(textOnlyRequest(JSON.stringify({ messages: [] }))).toBeUndefined();
  expect(textOnlyRequest(JSON.stringify({ tools: [] }))).toBeUndefined();
  expect(textOnlyRequest(JSON.stringify({ tools: [{}], tool_choice: "none" }))).toBeUndefined();
  expect(textOnlyRequest("not json")).toBeUndefined();
});
