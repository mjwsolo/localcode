import { expect, test } from "bun:test";
import { realpathSync } from "node:fs";
import { tmpdir } from "node:os";
import { runOutsideTask, taskAnswer, taskDetails, taskProgress } from "../../src/localcode/ui/plugin/outside-task";

function window(options: { here?: string; busy?: boolean; statuses?: string[] } = {}) {
  const log: any[] = [];
  const statuses = options.statuses ?? ["idle"];
  const context: any = {
    client: {
      session: { create: async (input: any) => { log.push(["create", input]); return { id: "new" }; }, prompt: async (input: any) => { log.push(["prompt", input.sessionID, input.text]); } },
      experimental: { session: { wait: async () => { log.push(["wait"]); } } },
      message: { list: async () => ({ data: [{ type: "idle", outcome: "succeeded" }, { type: "assistant", content: [{ type: "text", text: "Done." }] }, { type: "user" }] }) },
    },
    data: { session: { status: (id: string) => id === "new" ? statuses.length > 1 ? statuses.shift() : statuses[0] : options.busy ? "running" : "idle" } },
    ui: {
      router: { current: () => options.here ? { type: "session", sessionID: options.here } : { type: "home" }, navigate: (to: any) => log.push(["navigate", to.sessionID]) },
      toast: { show: (t: any) => log.push(["toast", t.message]) },
      model: { current: () => ({ providerID: "localcode", modelID: "m-Q4", variant: "low" }) },
    },
  };
  return { context, log };
}

test("a task from another app opens on screen in its folder, with the loaded model, and returns the answer", async () => {
  const { context, log } = window();
  expect(await runOutsideTask(context, { folder: tmpdir(), task: "count files" }, { settle: 0 })).toEqual({ ok: true, message: "Done.", task: "new", details: "" });
  expect(log.slice(0, 3)).toEqual([
    ["create", { location: { directory: realpathSync(tmpdir()) }, permissions: [{ action: "question", resource: "*", effect: "deny" }], model: { id: "m-Q4", providerID: "localcode", variant: "low" } }],
    ["navigate", "new"], ["prompt", "new", "count files"]]);
  const reading = window({ here: "mine" });   // a chat on screen with nothing running gives way
  await runOutsideTask(reading.context, { folder: tmpdir(), task: "x" }, { settle: 0 });
  expect(reading.log).toContainEqual(["navigate", "new"]);
});

test("it does not take the screen from a reply that is running", async () => {
  const { context, log } = window({ here: "mine", busy: true });
  await runOutsideTask(context, { folder: tmpdir(), task: "x" }, { settle: 0 });
  expect(log.map((l) => l[0])).toEqual(["create", "toast", "prompt", "wait"]);
  expect(log[1][1]).toContain("/resume");
});

test("it waits for LocalCode's own follow-ups", async () => {
  const { context, log } = window({ statuses: ["running", "idle"] });
  await runOutsideTask(context, { folder: tmpdir(), task: "x" }, { settle: 0 });
  expect(log.filter((l) => l[0] === "wait")).toHaveLength(2);
});

test("a stopped or failed task is an error, and only this turn's words are its answer", () => {
  expect(() => taskAnswer([{ type: "idle", outcome: "interrupted" }])).toThrow("stopped");
  expect(() => taskAnswer([{ type: "idle", outcome: "failed", error: { message: "no memory" } }])).toThrow("no memory");
  expect(() => taskAnswer([{ type: "idle", outcome: "succeeded" }, { type: "assistant", error: { type: "aborted" }, content: [] }, { type: "assistant", content: [{ type: "text", text: "Let me search." }] }])).toThrow("stopped");
  expect(taskAnswer([{ type: "idle" }, { type: "user" }, { type: "assistant", content: [{ type: "text", text: "old" }] }])).toContain("without a written answer");
});

test("the chat stops when the app that asked no longer waits", async () => {
  const { context, log } = window();
  let end = () => {};
  context.client.session.interrupt = async (input: any) => { log.push(["interrupt", input.sessionID]); end(); };
  context.client.experimental.session.wait = () => new Promise<void>((resolve) => { end = resolve; });
  await runOutsideTask(context, { folder: tmpdir(), task: "x" }, { settle: 0, every: 5, waiting: async () => false });
  expect(log.at(-1)).toEqual(["interrupt", "new"]);
});

test("a task uses the model that is loaded, not the one this window still shows after a switch", async () => {
  const run = async (loaded: () => Promise<string | undefined>) => {
    const { context, log } = window();
    await runOutsideTask(context, { folder: tmpdir(), task: "x" }, { settle: 0, loaded });
    return log[0][1].model;
  };
  expect(await run(async () => "other-Q4")).toEqual({ id: "other-Q4", providerID: "localcode" });
  expect(await run(async () => "m-Q4")).toEqual({ id: "m-Q4", providerID: "localcode", variant: "low" });
  expect(await run(async () => { throw new Error("no answer"); })).toEqual({ id: "m-Q4", providerID: "localcode", variant: "low" });
});

const tool = (name: string, input: any, state: any = {}) => ({ type: "tool", name, state: { status: "completed", input, ...state } });
const worked = [
  { type: "idle", outcome: "failed", error: { message: "no room left" } },
  { type: "assistant", tokens: { input: 1000, cache: { read: 9000 } }, content: [{ type: "text", text: "Two of three are fixed." },
    tool("edit", { path: "a.py" }), tool("shell", { command: "pytest -q\nls" }, { metadata: { exit: 1 } }), tool("webfetch", { url: "https://example.com/x" }),
    { type: "tool", name: "read", state: { status: "error", input: { path: "b.py" }, error: { message: "File not found\nmore" } } }] },
  { type: "user" }, { type: "assistant", content: [tool("edit", { path: "old.py" })] }];

test("the result names the files, commands, pages and failed steps of this task only", () => {
  expect(taskDetails(worked)).toBe("Files changed:\n- a.py\nCommands run:\n- pytest -q (exit 1)\nPages opened:\n- https://example.com/x\nFailed steps:\n- read: File not found");
});

test("a task that fails still returns what it wrote and did", async () => {
  const { context } = window();
  context.client.message.list = async () => ({ data: worked });
  const result = await runOutsideTask(context, { folder: tmpdir(), task: "x" }, { settle: 0 });
  expect(result.ok).toBe(false);
  expect(result.message).toContain("no room left");
  expect(result.message).toContain("Two of three are fixed.");
  expect(result.details).toContain("- a.py");
});

test("a follow-up goes on in the same chat", async () => {
  const { context, log } = window();
  expect((await runOutsideTask(context, { folder: "", task: "and now?", resume: "new" }, { settle: 0 })).task).toBe("new");
  expect(log.map((l) => l[0])).toEqual(["navigate", "prompt", "wait"]);
  const running = window({ statuses: ["running"] });
  expect((await runOutsideTask(running.context, { folder: "", task: "x", resume: "new" }, { settle: 0 })).ok).toBe(false);
  expect(running.log).toEqual([]);
});

test("progress says the current step, a waiting question and the context used", async () => {
  const { context } = window();
  context.client.message.list = async () => ({ data: [{ type: "assistant", tokens: { input: 1000, cache: { read: 9000 } }, content: [tool("read", {}), { type: "tool", name: "shell", state: { status: "running", input: { command: "pytest" } } }] }, { type: "user" }] });
  expect(await taskProgress(context, "new")).toEqual({ text: "step 2: shell pytest", tokens: 10000 });
  context.client.permission = { list: async () => [{}] };
  expect((await taskProgress(context, "new")).text).toBe("step 2: waiting for your approval in LocalCode");
});

test("a task that outgrew the model's context gets advice the other app can follow", () => {
  const full = "This chat no longer fits the model's context. Run /compact to summarize it and go on, or start a new chat with /new.";
  for (const messages of [[{ type: "idle", error: { message: full } }], [{ type: "assistant", error: { type: "x", message: full } }]]) {
    expect(() => taskAnswer(messages)).toThrow("Give a smaller task");
    expect(() => taskAnswer(messages)).not.toThrow("/new");
  }
});
