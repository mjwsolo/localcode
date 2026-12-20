/** The one loop breaker, the open-todo backstop and the user's scope, driven through the engine's hooks. */
import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Plugin from "../../src/localcode/ui/plugin/localcode";

const { SAME_CALL_NUDGE_AFTER, SAME_CALL_STOP_AFTER } = Plugin as any;
type Call = { tool: string; args: any; output?: string; metadata?: any };
const edit = (filePath: string, n = 0): Call => ({ tool: "edit", args: { filePath, oldString: `${n}`, newString: "x" }, output: "Edited" });
const read = (filePath: string): Call => ({ tool: "read", args: { filePath }, output: "text" });
const dirs: string[] = [];
afterAll(() => { for (const dir of dirs) rmSync(dir, { recursive: true, force: true }); });

async function boot() {
  const prompts: string[] = [], aborts: string[] = [];
  const client = { session: { prompt: async (o: any) => { prompts.push(o.body.parts[0].text); }, abort: async (o: any) => { aborts.push(o.path.id); } } };
  const dir = mkdtempSync(join(tmpdir(), "same-call-")); dirs.push(dir);
  const hooks: any = await (Plugin as any)({ client, directory: dir });
  const sessionID = "ses_1";
  return {
    hooks, prompts, aborts, sessionID,
    call: (c: Call) => hooks["tool.execute.after"]({ tool: c.tool, sessionID, args: c.args }, { output: c.output ?? "", metadata: c.metadata ?? {} }),
    before: (c: Call) => hooks["tool.execute.before"]({ tool: c.tool, sessionID }, { args: c.args }),
    user: (text: string, session = sessionID) => hooks["chat.message"]({ sessionID: session }, { parts: [{ type: "text", text }] }),
    todos: (todos: any[], session = sessionID) => hooks.event({ event: { type: "todo.updated", properties: { sessionID: session, todos } } }),
    idle: () => hooks.event({ event: { type: "session.idle", properties: { sessionID } } }),
  };
}

test("the same call with the same result is pointed out, then stopped; a new message lifts the stop", async () => {
  const h = await boot();
  await h.user("what is RKLB trading at");
  const search = { tool: "websearch", args: { query: "RKLB" }, output: "No search results found." };
  for (let i = 0; i < SAME_CALL_NUDGE_AFTER; i++) await h.call(search);
  expect(h.prompts).toHaveLength(1);
  expect(h.prompts[0]).toContain("websearch was called");
  for (let i = SAME_CALL_NUDGE_AFTER; i < SAME_CALL_STOP_AFTER; i++) await h.call(search);
  await expect(h.before(read("a"))).rejects.toThrow("stopped");
  expect(h.prompts).toHaveLength(1);
  expect(h.aborts).toHaveLength(0);
  await h.user("ok try again");
  await expect(h.before(read("a"))).resolves.toBeUndefined();
});

test("long work is never judged: different searches, repeated edits of one file, failing checks between edits", async () => {
  const h = await boot();
  await h.user("research and fix it");
  for (let i = 0; i < 40; i++) {
    await h.call({ tool: "websearch", args: { query: `space stocks ${i}` }, output: "none" });
    await h.call(edit("/p/a.py", i));
    await h.call({ tool: "bash", args: { command: "pytest" }, output: "FAILED test_a.py::test_x", metadata: { exit: 1 } });
  }
  expect(h.prompts).toHaveLength(0);
  await expect(h.before(read("a"))).resolves.toBeUndefined();
});

test("told to do step 2 only, the agent stops with step 3 pending", async () => {
  const h = await boot();
  await h.user("Go ahead with step 2 only. Do not do step 3.");
  await h.todos([{ content: "Docstring for add()", status: "completed" }, { content: "Docstring for div()", status: "completed" }, { content: "Docstring for money()", status: "pending" }]);
  await h.call(edit("/p/app/calc.py"));
  await h.idle();
  expect(h.prompts).toHaveLength(0);
});

test("a limit that is unfinished, unclear or taken back still gets the ordinary scope review", async () => {
  for (const text of ["Do only step 2", "Complete only item 4", "Do step 1 only if necessary", "Do only step 1. Then implement the rest.",
                      "Do only step 1 and 2", "Do only task 1. Don't stop until everything is done."]) {
    const h = await boot();
    await h.user(text);
    await h.todos([{ content: "first", status: "completed" }, { content: "next", status: "pending" }]);
    await h.call(read("README.md"));
    await h.idle();
    expect(h.prompts[0]).toContain("leave the remaining todos pending");
    expect(h.prompts[0]).toContain(text);
  }
});

test("ordinary unfinished work is pushed on, and checked again after more work", async () => {
  const h = await boot();
  await h.user("build the whole app");
  await h.todos([{ content: "Write the API", status: "completed" }, { content: "Write the UI", status: "pending" }]);
  await h.call(edit("/p/api.ts"));
  await h.idle();
  expect(h.prompts).toHaveLength(1);
  expect(h.prompts[0]).toContain("continue now with: Write the UI");
  await h.call(edit("/p/ui.ts"));
  await h.idle();
  expect(h.prompts).toHaveLength(2);
});

test("a plan made without starting it is the answer; a started item is not", async () => {
  for (const [status, nudges] of [["pending", 0], ["in_progress", 1]] as const) {
    const h = await boot();
    await h.user("make a plan for the app");
    await h.todos([{ content: "Write the API", status }, { content: "Write the UI", status: "pending" }]);
    await h.idle();
    expect(h.prompts).toHaveLength(nudges);
  }
});

test("finished work ends in silence: no check, page or source is asked for", async () => {
  const h = await boot();
  await h.user("add a page");
  await h.todos([{ content: "Write the page", status: "completed" }]);
  await h.call(edit("/p/index.html"));
  await h.hooks.event({ event: { type: "message.part.updated", properties: { part: { sessionID: h.sessionID, type: "text", text: "Done. Let me search for more later. See src/missing.py:12." } } } });
  await h.idle();
  expect(h.prompts).toHaveLength(0);
});

test("a new session does not inherit open todos or late events from the previous one", async () => {
  const h = await boot();
  await h.user("old task");
  await h.todos([{ content: "Old unfinished item", status: "pending" }]);
  const parts = [{ type: "text", text: "new task" }];
  await h.hooks["chat.message"]({ sessionID: "ses_2" }, { parts });
  await h.todos([{ content: "Late old item", status: "pending" }]);
  expect(parts).toHaveLength(1);
  await h.idle();
  expect(h.prompts).toHaveLength(0);
});

test("an interruption drops the plan and stays an interruption until the next message", async () => {
  const h = await boot();
  await h.user("build the app");
  await h.todos([{ content: "Finish it", status: "pending" }]);
  await h.hooks.event({ event: { type: "session.error", properties: { sessionID: h.sessionID, error: { name: "MessageAbortedError", data: {} } } } });
  for (let i = 0; i < 8; i++) await h.call(read("/p/app.ts"));
  await h.idle();
  expect(h.prompts).toHaveLength(0);
  await h.user("yo");
  await h.idle();
  expect(h.prompts).toHaveLength(0);
  await h.user("continue now");
  await h.todos([{ content: "Resumed task", status: "pending" }]);
  await h.call(read("/p/app.ts"));
  await h.idle();
  expect(h.prompts).toHaveLength(1);
});

test("a checklist call refused the same way each time is a loop like any other", async () => {
  // Gemma sent one refused checklist call 357 times; checklist calls used to be exempt from this guard.
  const h = await boot();
  await h.user("fix both bugs");
  const refused = { tool: "todowrite", args: { done: 1, start: 1 }, output: "No change. Start a pending item when none is active.", metadata: { error: true } };
  for (let i = 0; i < SAME_CALL_NUDGE_AFTER; i++) await h.call(refused);
  expect(h.prompts).toHaveLength(1);
  expect(h.prompts[0]).toContain("todowrite was called");
  for (let i = SAME_CALL_NUDGE_AFTER; i < SAME_CALL_STOP_AFTER; i++) await h.call(refused);
  await expect(h.before(refused)).rejects.toThrow("stopped");
});
