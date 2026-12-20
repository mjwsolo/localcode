import { readStops } from "../../src/localcode/ui/plugin/server";
import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import plugin, { engineEvents, engineTool, parseTodos, renderChecklist, transformSystem, withToolChoiceNone, withTurnContext } from "../../src/localcode/ui/plugin/server";

const directories: string[] = [];
afterAll(() => { for (const directory of directories) rmSync(directory, { recursive: true, force: true }); });

/** A fake opencode v2 plugin context recording what LocalCode registers and calls. */
function fakeRuntime() {
  const directory = mkdtempSync(join(tmpdir(), "localcode-adapter-"));
  directories.push(directory);
  writeFileSync(join(directory, "app.py"), "print('hi')\n");
  const sessionHooks = new Map<string, (event: any) => Promise<void> | void>();
  const toolHooks = new Map<string, (event: any) => Promise<void> | void>();
  const tools: any[] = [];
  const synthetic: any[] = [];
  const interrupts: any[] = [];
  const toasts: any[] = [];
  const queue: any[] = [];
  let wake: (() => void) | undefined;
  const ctx = {
    location: { directory },
    rpc: { async register(definition: any) {
      expect(definition.id).toBe("localcode");
      return { events: { async emit(name: string, data: any) { toasts.push({ name, data }); } } };
    } },
    tool: {
      async transform(fn: (editor: any) => void) { fn({ add: (tool: any) => tools.push(tool) }); },
      async hook(name: string, fn: any) { toolHooks.set(name, fn); },
    },
    session: {
      async hook(name: string, fn: any) { sessionHooks.set(name, fn); },
      async get(input: { sessionID: string }) { return input?.sessionID?.startsWith("child") ? { data: { agent: "explore", parentID: "ses" } } : { agent: "build" }; },
      async synthetic(input: any) { synthetic.push(input); },
      async interrupt(input: any) { interrupts.push(input); },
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
  return {
    ctx, directory, tools, synthetic, interrupts, toasts, sessionHooks, toolHooks,
    publish(event: any) { queue.push(event); wake?.(); },
  };
}

const settle = async (until: () => boolean) => { for (let i = 0; i < 100 && !until(); i++) await Bun.sleep(5); };

test("v2 tool names map to the names the engine's gates were written for", () => {
  expect(engineTool("shell")).toBe("bash");
  expect(engineTool("patch")).toBe("apply_patch");
  expect(engineTool("read")).toBe("read");
});

test("the todo tool validates its input and renders a checklist", () => {
  expect(parseTodos({ todos: [{ content: "plan", status: "completed", priority: "high" }, { content: "build", status: "in_progress", extra: 1 }] }))
    .toEqual([{ content: "plan", status: "completed", priority: "high" }, { content: "build", status: "in_progress" }]);
  expect(() => parseTodos({})).toThrow("todos array");
  expect(() => parseTodos({ todos: [{ content: "x", status: "done" }] })).toThrow("status must be one of");
  expect(() => parseTodos({ todos: [{ content: "", status: "pending" }] })).toThrow("content");
  expect(renderChecklist([{ content: "a", status: "completed" }, { content: "b", status: "in_progress" }, { content: "c", status: "pending" }, { content: "d", status: "cancelled" }]))
    .toBe("1. [x] a\n2. [>] b\n3. [ ] c\n4. [-] d");
});

test("turn context stored on a user message is added back as LocalCode text parts", () => {
  class Message { constructor(public role: string, public content: any[], public metadata?: any) {} }
  const messages = [new Message("user", [{ type: "text", text: "hi" }], { localcode: { context: ["WORKSPACE SNAPSHOT AT SESSION START\napp.py"] } }), new Message("assistant", [{ type: "text", text: "ok" }])];
  const result = withTurnContext(messages);
  expect(result[0]).toBeInstanceOf(Message);
  expect(result[0].content).toEqual([{ type: "text", text: "hi" }, { type: "text", text: "WORKSPACE SNAPSHOT AT SESSION START\napp.py", metadata: { localcode: true } }]);
  expect(result[1]).toBe(messages[1]);
  expect(messages[0].content).toHaveLength(1);
});

test("system parts become one merged system message", async () => {
  const hooks = { async "experimental.chat.system.transform"(_: any, output: { system: string[] }) { output.system.splice(0, output.system.length, output.system.join("\n") + "\nRULE"); } };
  expect(await transformSystem(hooks, "build", [{ type: "text", text: "a" }, { type: "text", text: "b" }])).toEqual([{ type: "text", text: "a\nb\nRULE" }]);
});

test("runtime events translate to the events the engine's gates read", () => {
  expect(engineEvents({ type: "session.step.ended", id: "e1", data: { sessionID: "s", finish: "length" } }, "build").map((e) => e.type)).toEqual(["message.updated", "message.part.updated"]);
  expect(engineEvents({ type: "session.step.ended", id: "e1", data: { sessionID: "s", finish: "length" } }, "build")[0].properties.info.finish).toBe("length");
  expect(engineEvents({ type: "session.text.ended", data: { sessionID: "s", text: "done" } }, "build")[0].properties.part).toEqual({ type: "text", text: "done", sessionID: "s" });
  expect(engineEvents({ type: "session.tool.called", data: { sessionID: "s" } }, "build")[0].properties.part).toEqual({ type: "tool", sessionID: "s" });
  expect(engineEvents({ type: "session.execution.succeeded", data: { sessionID: "s" } }, "build")).toEqual([{ type: "session.idle", properties: { sessionID: "s" } }]);
  expect(engineEvents({ type: "session.execution.interrupted", data: { sessionID: "s", reason: "user" } }, "build")[0].properties.error.name).toBe("MessageAbortedError");
  expect(engineEvents({ type: "session.execution.interrupted", data: { sessionID: "s", reason: "shutdown" } }, "build")).toEqual([]);
  expect(engineEvents({ type: "session.updated", data: {} }, "build")).toEqual([]);
});

test("the server plugin registers the todo tool, guards tools and nudges on open todos", async () => {
  const runtime = fakeRuntime();
  const dispose = await plugin.setup(runtime.ctx);
  try {
    expect(runtime.tools.map((tool) => tool.name)).toEqual(["todowrite", "todoprogress", "localcode"]);
    expect(runtime.tools[0].options).toEqual({ codemode: false });
    expect(runtime.tools[0].input.properties.todos.items.required).toEqual(["content", "status"]);
    for (const name of ["context", "compaction", "generate", "prompt"]) expect(runtime.sessionHooks.has(name)).toBe(true);

    const prompt: any = { sessionID: "ses", messageID: "msg", prompt: { text: "build it" }, metadata: {} };
    await runtime.sessionHooks.get("prompt")!(prompt);
    // The request for that turn: system merged, the message as typed.
    const request: any = {
      agent: "build",
      system: [{ type: "text", text: "You are a coding agent." }, { type: "text", text: "Environment" }],
      messages: [{ role: "user", content: [{ type: "text", text: "build it" }], metadata: prompt.metadata }],
      tools: { shell: { description: "Run a command" }, todowrite: { description: "todo" } },
    };
    await runtime.sessionHooks.get("context")!(request);
    expect(request.system).toHaveLength(1);
    expect(request.messages[0].content).toEqual([{ type: "text", text: "build it" }]);

    // Not stopped: tools stay.
    expect(Object.keys(request.tools)).toEqual(["shell", "todowrite"]);

    // Compaction requests carry LocalCode's checklist as its own labelled message, never
    // inside the user's turn (summaries recorded it as the user's words).
    const compaction: any = { agent: "build", system: [{ type: "text", text: "Summarize" }], messages: [{ role: "user", content: [{ type: "text", text: "build it" }] }], tools: {} };
    await runtime.sessionHooks.get("compaction")!(compaction);
    expect(compaction.messages).toHaveLength(2);
    expect(compaction.messages[0].content).toHaveLength(1);
    expect(compaction.messages[1].content[0].text).toStartWith("[Summary guidance from LocalCode, not from the user]");

    // A newline in a file path is refused before the tool runs.
    await expect(runtime.toolHooks.get("execute.before")!({ tool: "read", sessionID: "ses", input: { path: "app.py\nx" } })).rejects.toThrow("newline");

    // Two open todos, then a shell call and an idle session: the open-todo gate continues the turn.
    const result = await runtime.tools[0].execute({ todos: [{ content: "write app", status: "in_progress" }, { content: "test app", status: "pending" }] }, { sessionID: "ses" });
    expect(result.content).toContain("[>] write app");
    expect(result.content).toContain("2 open, 0 done.");
    expect(result.metadata.todos).toHaveLength(2);
    const shell = { tool: "shell", sessionID: "ses", input: { command: "ls" } };
    await runtime.toolHooks.get("execute.before")!(shell);
    await runtime.toolHooks.get("execute.after")!({ ...shell, status: "completed", result: { content: [{ type: "text", text: "app.py" }], metadata: { exit: 0 } } });
    runtime.publish({ type: "session.step.ended", id: "step-1", data: { sessionID: "ses", finish: "tool-calls" } });
    runtime.publish({ type: "session.execution.succeeded", data: { sessionID: "ses" } });
    await settle(() => runtime.synthetic.length > 0);
    expect(runtime.synthetic).toHaveLength(1);
    expect(runtime.synthetic[0]).toMatchObject({ sessionID: "ses", delivery: "steer", metadata: { localcode: { nudge: true } } });
    expect(runtime.synthetic[0].text).toContain("2 unfinished todo(s)");
    expect(runtime.synthetic[0].text).toContain("write app");
    await settle(() => runtime.toasts.length > 0);
    expect(runtime.toasts[0]).toMatchObject({ name: "toast", data: { title: "Continuing", variant: "info" } });
  } finally {
    await dispose();
  }
});

test("a picture a tool returned this turn reaches the model request; a refused fetch reads as a dead end", async () => {
  const runtime = fakeRuntime();
  const dispose = await plugin.setup(runtime.ctx);
  try {
    const image = { type: "file", uri: "data:image/png;base64,iVBORw0KGgo=", mime: "image/png", name: "https://example.com/shot.png" };
    const request: any = {
      agent: "build",
      sessionID: "ses-images",
      system: [{ type: "text", text: "You are a coding agent." }],
      messages: [
        { role: "user", content: [{ type: "text", text: "find screenshots of the game" }] },
        { role: "assistant", content: [
          { type: "tool-call", id: "f1", name: "webfetch", input: { url: "https://example.com/shot.png" } },
          { type: "tool-call", id: "f2", name: "webfetch", input: { url: "https://www.example.org/game" } },
        ] },
        { role: "tool", content: [
          { type: "tool-result", id: "f1", name: "webfetch", result: { type: "content", value: [{ type: "text", text: "Fetched image https://example.com/shot.png (image/png, 1 KB)." }, image] } },
          { type: "tool-result", id: "f2", name: "webfetch", result: { type: "error", value: { error: { type: "unknown", message: "StatusCode: non 2xx status code (403 GET https://www.example.org/game)" }, content: [] } } },
        ] },
      ],
      tools: { webfetch: { description: "Fetch a URL" } },
    };
    await runtime.sessionHooks.get("context")!(request);
    const results = request.messages.find((message: any) => message.role === "tool").content;
    // The runtime lowers this file part to an image_url the vision model sees, as it does for read and screenshots.
    expect(results[0].result.value).toContainEqual(image);
    expect(results[1].result.value).toContain("refused this automated fetch (HTTP 403). Do not retry it; use another source");
  } finally {
    await dispose();
  }
});

test("a subagent's first prompt leaves the parent's turn alone", async () => {
  const runtime = fakeRuntime();
  const dispose = await plugin.setup(runtime.ctx);
  try {
    await runtime.sessionHooks.get("prompt")!({ sessionID: "ses", messageID: "msg", prompt: { text: "build it" }, metadata: {} });
    await runtime.tools[0].execute({ todos: [{ content: "write app", status: "in_progress" }, { content: "test app", status: "pending" }] }, { sessionID: "ses" });
    const child = { sessionID: "child-1", messageID: "m2", prompt: { text: "You are a subagent spawned by another session.\nfind the config" }, metadata: {} as any };
    await runtime.sessionHooks.get("prompt")!(child);
    expect(child.metadata).toEqual({});
    // The parent still owns the turn: its open todos continue it when it stops, and the child's end does not.
    const shell = { tool: "shell", sessionID: "ses", input: { command: "ls" } };
    await runtime.toolHooks.get("execute.before")!(shell);
    await runtime.toolHooks.get("execute.after")!({ ...shell, status: "completed", result: { content: [{ type: "text", text: "app.py" }], metadata: { exit: 0 } } });
    runtime.publish({ type: "session.execution.succeeded", data: { sessionID: "child-1" } });
    await Bun.sleep(50);
    expect(runtime.synthetic).toHaveLength(0);
    runtime.publish({ type: "session.execution.succeeded", data: { sessionID: "ses" } });
    await settle(() => runtime.synthetic.length > 0);
    expect(runtime.synthetic[0]).toMatchObject({ sessionID: "ses" });
    expect(runtime.synthetic[0].text).toContain("2 unfinished todo(s)");
  } finally {
    await dispose();
  }
});

test("a loop stop keeps the tool list and system prompt byte-identical and forbids tools with tool_choice none", async () => {
  const runtime = fakeRuntime();
  const dispose = await plugin.setup(runtime.ctx);
  try {
    expect(runtime.sessionHooks.has("http.request")).toBe(true);
    await runtime.sessionHooks.get("prompt")!({ sessionID: "ses", messageID: "msg", prompt: { text: "find the price" }, metadata: {} });
    const tools = () => ({
      shell: { description: "Run a command", input: { type: "object", properties: { command: { type: "string" } } } },
      websearch: { description: "Search the web", input: { type: "object", properties: { query: { type: "string" } } } },
    });
    const request = (): any => ({
      sessionID: "ses", agent: "build", model: { providerID: "localcode", id: "m" },
      system: [{ type: "text", text: "You are a coding agent." }],
      messages: [{ role: "user", content: [{ type: "text", text: "find the price" }] }],
      tools: tools(),
    });
    const before = request();
    await runtime.sessionHooks.get("context")!(before);
    // The same search, same result, until the same-call breaker stops the task.
    for (let i = 0; i < 5; i++) {
      const search = { tool: "websearch", sessionID: "ses", input: { query: "RKLB" } };
      await runtime.toolHooks.get("execute.before")!(search);
      await runtime.toolHooks.get("execute.after")!({ ...search, status: "completed", result: { content: [{ type: "text", text: "No results" }], metadata: {} } });
      runtime.publish({ type: "session.step.ended", id: `step-${i}`, data: { sessionID: "ses", finish: "tool-calls" } });
    }
    await settle(() => runtime.toasts.some((t) => t.data?.title === "Stopped: repeating itself"));
    const after = request();
    await runtime.sessionHooks.get("context")!(after);
    // The stop reason rides at the end; everything the prompt starts with is unchanged.
    expect(JSON.stringify(after.tools)).toBe(JSON.stringify(before.tools));
    expect(JSON.stringify(after.system)).toBe(JSON.stringify(before.system));
    expect(after.messages.at(-1).content[0].text).toContain("LocalCode stopped this task");
    expect(JSON.stringify(after.messages.slice(0, -1))).toBe(JSON.stringify(before.messages));
    // On the wire: tool_choice "none", the tools array as sent.
    const body = { model: "m", messages: [], tools: [{ type: "function", function: { name: "websearch" } }], stream: true };
    const http: any = { sessionID: "ses", kind: "primary", request: new Request("http://127.0.0.1:1/v1/chat/completions", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) }) };
    await runtime.sessionHooks.get("http.request")!(http);
    const sent = JSON.parse(await http.request.text());
    expect(sent.tool_choice).toBe("none");
    expect(JSON.stringify(sent.tools)).toBe(JSON.stringify(body.tools));
    // Another session, and side requests, are left alone.
    const other: any = { sessionID: "other", kind: "primary", request: new Request("http://x/", { method: "POST", body: JSON.stringify(body) }) };
    const original = other.request;
    await runtime.sessionHooks.get("http.request")!(other);
    expect(other.request).toBe(original);
    const title: any = { sessionID: "ses", kind: "title", request: original };
    await runtime.sessionHooks.get("http.request")!(title);
    expect(title.request).toBe(original);
  } finally {
    await dispose();
  }
});

test("tool_choice none is only added to a JSON request that carries tools", async () => {
  const req = (body: string) => new Request("http://x/", { method: "POST", body });
  expect(await withToolChoiceNone(req("not json"))).toBeUndefined();
  expect(await withToolChoiceNone(req(JSON.stringify({ messages: [] })))).toBeUndefined();
  expect(await withToolChoiceNone(req(JSON.stringify({ tools: [] })))).toBeUndefined();
  const next = await withToolChoiceNone(req(JSON.stringify({ tools: [{ a: 1 }], max_tokens: 5 })));
  expect(JSON.parse(await next!.text())).toEqual({ tools: [{ a: 1 }], max_tokens: 5, tool_choice: "none" });
});

test("numbered progress records the named state and keeps task text", () => {
  const current = parseTodos({ todos: [
    { content: "compile", status: "in_progress", priority: "high", id: "build" },
    { content: "test", status: "pending" },
    { content: "deploy", status: "cancelled" },
  ] });
  expect(parseTodos({ done: 1, start: 2 }, current)).toEqual([
    { ...current[0], status: "completed" }, { ...current[1], status: "in_progress" }, current[2],
  ]);
  expect(parseTodos({ done: 1 }, current)[1].status).toBe("pending");
  // Like Codex's update_plan, the model's call is recorded, not judged.
  expect(parseTodos({ done: 2 }, current).map(t => t.status)).toEqual(["in_progress", "completed", "cancelled"]);
  expect(parseTodos({ start: 3 }, current)[2].status).toBe("in_progress");
  for (const invalid of [{done:0}, {done:4}, {start:9}, {done:1.5}, {done:"1"}]) {
    expect(() => parseTodos(invalid, current)).toThrow("There is no item");
  }
  // An echoed list next to the numbers is ignored, never a replacement or a reason to refuse.
  for (const todos of [[], current, [{content: "other", status: "pending"}]]) {
    expect(parseTodos({ done: 1, todos }, current)).toEqual(parseTodos({ done: 1 }, current));
  }
  expect(current.map(t => t.status)).toEqual(["in_progress", "pending", "cancelled"]);
});

test("the same number in done and start completes that item instead of rejecting the call", () => {
  // Gemma sent {"done":2,"start":2} 382 times: each call was rejected whole, so the done never landed.
  const current = parseTodos({ todos: [
    { content: "add test", status: "completed" }, { content: "run pytest", status: "in_progress" },
  ] });
  expect(parseTodos({ done: 2, start: 2 }, current).map(t => t.status)).toEqual(["completed", "completed"]);
  const fresh = parseTodos({ todos: [{ content: "a", status: "pending" }, { content: "b", status: "pending" }] });
  expect(parseTodos({ done: 1, start: 1 }, fresh).map(t => t.status)).toEqual(["completed", "pending"]);
  expect(parseTodos({ done: 2, start: 2, todos: [{ content: "run pytest", status: "completed" }] }, current)[1].status)
    .toBe("completed");
});

test("an unknown item number is refused with the list to choose from", () => {
  const current = parseTodos({ todos: [{ content: "a", status: "completed" }, { content: "b", status: "pending" }] });
  expect(() => parseTodos({ start: 3 }, current)).toThrow(/There is no item 3[\s\S]*2\. \[ \] b/);
});

test("when only one step was asked for, other changes are ignored and explained, never refused", async () => {
  const runtime = fakeRuntime();
  const dispose = await plugin.setup(runtime.ctx);
  try {
    const [write] = runtime.tools;
    const ctx = { sessionID: "scoped" };
    const plan = [{content: "a", status: "completed"}, {content: "b", status: "pending"}, {content: "c", status: "pending"}];
    await write.execute({todos: plan}, ctx);
    await runtime.sessionHooks.get("prompt")!({ sessionID: "scoped", messageID: "m", prompt: { text: "Do only step 2." }, metadata: {} });
    // Resending only the remaining work would cancel step 3: ignored, with the reason, not an error.
    const dropped = await write.execute({todos: [{content: "c", status: "cancelled"}]}, ctx);
    expect(dropped.metadata.todos.map((t: any) => t.status)).toEqual(["completed", "pending", "pending"]);
    expect(dropped.content).toContain("asked for item 2 only");
    const done = await write.execute({todos: plan.map((t, i) => i === 1 ? {...t, status: "completed"} : i === 2 ? {...t, status: "completed"} : t)}, ctx);
    expect(done.metadata.todos.map((t: any) => t.status)).toEqual(["completed", "completed", "pending"]);
  } finally { await dispose?.(); }
});

test("numbered checklist updates are isolated by session", async () => {
  const runtime = fakeRuntime();
  const dispose = await plugin.setup(runtime.ctx);
  try {
    const call = runtime.tools[0].execute;
    for (const sessionID of ["left", "right"]) {
      await call({todos:[{content: sessionID, status:"in_progress"}]}, {sessionID});
    }
    for (const sessionID of ["left", "right"]) {
      const updated = await call({done:1}, {sessionID});
      expect(updated.metadata.todos).toEqual([{content: sessionID, status:"completed"}]);
      expect((await call({done:1}, {sessionID})).metadata.todos).toEqual(updated.metadata.todos);
    }
  } finally { await dispose?.(); }
});

test("an echoed list cannot change task text through numbered progress", () => {
  const current = parseTodos({ todos: [{ content: "check", status: "in_progress", id: "a" }] });
  for (const edit of [{content:"different"}, {status:"pending"}, {id:"b"}]) {
    expect(parseTodos({ done: 1, todos: [{ content: "check", status: "completed", ...edit }] }, current))
      .toEqual([{ content: "check", status: "completed", id: "a" }]);
  }
});

test("a scoped update cannot renumber completed work or cancel a deferred step", async () => {
  const runtime = fakeRuntime();
  const dispose = await plugin.setup(runtime.ctx);
  const sessionID = "limited";
  const prompt = (text: string) => runtime.sessionHooks.get("prompt")!({ sessionID, prompt: {text}, metadata: {} });
  try {
    const call = (input: unknown) => runtime.tools[0].execute(input, {sessionID});
    await prompt("Plan three steps");
    const first = {content:"one", status:"completed"};
    const third = {content:"three", status:"pending"};
    await call({todos:[first, {content:"two", status:"pending"}, third]});
    await prompt("Go ahead with step 2 only. Do not do step 3.");
    const second = {content:"two", status:"in_progress"};
    const result = await call({todos:[second, {...third, status:"cancelled"}]});
    expect(result.metadata.todos).toEqual([first, second, third]);
    const done = await call({done:2, start:3});
    expect(done.metadata.todos).toEqual([first, {...second,status:"completed"}, third]);
    expect(done.content).toContain("3. [ ] three");
    expect(done.content).not.toContain("start");
    await prompt("Now continue");
    expect((await call({start:3})).metadata.todos[2].status).toBe("in_progress");
    expect((await call({todos:[first, {...third,status:"cancelled"}]})).content).toContain("1 done. 1 cancelled.");
  } finally { await dispose?.(); }
});

test("progress updates cannot clear a checklist or overwrite task descriptions", async () => {
  const runtime = fakeRuntime();
  const dispose = await plugin.setup(runtime.ctx);
  try {
    const [write, progress] = runtime.tools;
    const ctx = { sessionID: "updates" };
    expect(engineTool(progress.name)).toBe("todowrite");
    expect(Object.keys(write.input.properties)).toEqual(["todos"]);
    expect(Object.keys(progress.input.properties)).toEqual(["done", "start"]);
    const todos = [{content: "create", status: "in_progress"}, {content: "test", status: "pending"}];
    await write.execute({todos}, ctx);
    for (const bad of [{}, {todos: []}, {start: 3}]) {
      await expect(Promise.resolve().then(() => progress.execute(bad, ctx))).rejects.toThrow();
    }
    // An echoed list rides along and is ignored: the numbers alone decide.
    const echoed = await progress.execute({done: 1, todos: []}, ctx);
    expect(echoed.metadata.todos).toHaveLength(2);
    await write.execute({todos}, ctx);
    const result = await progress.execute({done: 1, start: 2}, ctx);
    expect(result.content).toContain("2. [>] test");
    expect(result.content).not.toContain("create");
    const retry = await progress.execute({done: 1, start: 2}, ctx);
    expect(retry.content).toContain("1. [x] create");
    expect(retry.metadata.todos).toEqual(result.metadata.todos);
    expect(result.metadata.todos).toEqual([
      {content: "create", status: "completed"}, {content: "test", status: "in_progress"},
    ]);
  } finally { await dispose?.(); }
});

test("repeating a progress call changes nothing and never loops on a refusal", () => {
  const before = parseTodos({todos:[{content:"open",status:"in_progress"},{content:"search",status:"pending"}]});
  const next = parseTodos({done:1,start:2}, before);
  expect(next.map(t => t.status)).toEqual(["completed","in_progress"]);
  for (const retry of [{done:1,start:2},{done:1},{start:2}]) expect(parseTodos(retry,next)).toEqual(next);
  // Same as {done:2}: the repeated number cannot reopen the item it completes.
  expect(parseTodos({done:2,start:2}, next)).toEqual(parseTodos({done:2}, next));
  expect(parseTodos({start:1}, next).map(t => t.status)).toEqual(["in_progress","in_progress"]);
});

test("only a matching project read header loses the absolute prefix", async () => {
  const runtime = fakeRuntime();
  const dispose = await plugin.setup(runtime.ctx);
  try {
    const root = runtime.directory;
    async function read(path: string, label: string, tool = "read") {
      const event = { tool, sessionID: "ses", input: { path }, status: "completed",
        result: { content: [{ type: "text", text: label }], metadata: {} } };
      await runtime.toolHooks.get("execute.after")!(event);
      expect(event.input.path).toBe(path);
      return event.result.content[0].text;
    }
    const file = root + "/nested project/app.py";
    const body = "\n1: " + file + "\n2: Read file " + file + ", lines 1-2";
    const header = "Read file " + file + ", lines 1-2";
    expect(await read(file, header + body)).toBe("Read file nested project/app.py, lines 1-2" + body);
    expect(await read(root, "Read directory " + root + ", 0 entries")).toBe("Read directory ., 0 entries");
    expect(await read(file, header, "shell")).toBe(header);
    expect(await read(root + "/other", header)).toBe(header);
    for (const path of [root + "-other/app.py", root + "/link/../app.py", root + "/a\nb", "app.py"]) {
      const text = "Read file " + path + ", 0 lines";
      expect(await read(path, text)).toBe(text);
    }
  } finally {
    await dispose();
  }
});

test("a large replacement after compaction needs a fresh read in the same session", async () => {
  const rt = fakeRuntime();
  const dispose = await plugin.setup(rt.ctx);
  try {
    const before = rt.toolHooks.get("execute.before")!;
    const after = rt.toolHooks.get("execute.after")!;
    const write = { sessionID: "a", tool: "write", input: { path: "app.py", content: "a".repeat(13021) } };
    const shorter = { ...write, input: { path: "./app.py", content: "b".repeat(6158) } };
    const result = { content: [{ type: "text", text: "ok" }] };
    await after({ ...write, status: "completed", result });
    await before(shorter);
    rt.publish({ type: "session.compaction.ended", data: { sessionID: "a" } });
    await Bun.sleep(10);
    await before({ ...shorter, sessionID: "b" });
    await before(write);
    const read = { tool: "read", sessionID: "a", input: { path: join(rt.directory, "app.py") } };
    await after({ ...read, status: "error" });
    await after({ ...read, sessionID: "b", status: "completed", result });
    await expect(before(shorter)).rejects.toThrow("Read the current file");
    await after({ ...read, status: "completed", result });
    await before(shorter);
  } finally {
    await dispose();
  }
});

test("a fresh active checklist followed by a promise cannot silently end a build", async () => {
  const runtime = fakeRuntime();
  const dispose = await plugin.setup(runtime.ctx);
  const sessionID = "promised";
  try {
    await runtime.sessionHooks.get("prompt")!({sessionID, prompt:{text:"Implement the report"}, metadata:{}});
    await runtime.tools[0].execute({todos:[{content:"Implement report", status:"in_progress"}]}, {sessionID});
    runtime.publish({type:"session.text.ended", data:{sessionID, text:"I will implement the report."}});
    runtime.publish({type:"session.execution.succeeded", data:{sessionID}});
    await settle(() => runtime.synthetic.length > 0);
    expect(runtime.synthetic).toHaveLength(1);
    expect(runtime.synthetic[0].text).toContain("Implement report");
  } finally { await dispose?.(); }
});

test("with tools off, the loaded model's own tool-call token is forbidden too", async () => {
  // A long run of calls made a model write one more as text; it was shown as the final answer.
  const seen: string[] = [];
  const server = Bun.serve({ port: 0, async fetch(req) {
    if (!new URL(req.url).pathname.endsWith("/tokenize")) return new Response("no", { status: 404 });
    seen.push(req.headers.get("authorization") ?? "");
    const { content } = await req.json() as any;
    return Response.json({ tokens: content === "<tool_call>" ? [248058] : [1, 2, 3] });
  } });
  try {
    const ask = (body: any, base = `http://127.0.0.1:${server.port}`) => withToolChoiceNone(new Request(`${base}/v1/chat/completions`, {
      method: "POST", headers: { authorization: "Bearer k" }, body: JSON.stringify(body) }));
    const body = JSON.parse(await (await ask({ tools: [{ a: 1 }], logit_bias: [[5, 1]] }))!.text());
    expect(body).toEqual({ tools: [{ a: 1 }], tool_choice: "none", logit_bias: [[5, 1], [248058, false]] });
    expect(seen.every((key) => key === "Bearer k")).toBe(true);
    // A server that cannot say: the request still goes out.
    const plain = JSON.parse(await (await ask({ tools: [{ a: 1 }] }, "http://127.0.0.1:1"))!.text());
    expect(plain).toEqual({ tools: [{ a: 1 }], tool_choice: "none" });
  } finally { server.stop(true); }
});

test("rejecting a permission question stops the chat; the app closing does not count as that", () => {
  // The events the runtime sent on 2026-12-19 for Esc on a question about a file outside the project.
  const read = readStops();
  const ev = (type: string, data: any = {}) => ({ type, data: { sessionID: "s", ...data } });
  const shutdown = () => engineEvents(read(ev("session.execution.interrupted", { reason: "shutdown" })), "build");
  expect(shutdown()).toEqual([]);
  read(ev("permission.replied", { reply: "reject" })); read(ev("session.step.failed", { error: { type: "aborted" } }));
  expect(shutdown()[0].properties).toMatchObject({ error: { name: "MessageAbortedError" }, reason: "user" });
  expect(shutdown()).toEqual([]);   // once
  read(ev("permission.replied", { reply: "reject" })); read(ev("session.step.started"));
  expect(shutdown()).toEqual([]);   // the model went on after the refusal
  read(ev("permission.replied", { reply: "once" }));
  expect(shutdown()).toEqual([]);
});
