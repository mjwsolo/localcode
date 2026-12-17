import { afterAll, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import LocalcodePlugin from "../../src/localcode/ui/plugin/localcode";
import { splitSessionInstructions, withSessionContext } from "../../src/localcode/ui/plugin/server";

const dirs: string[] = [];
afterAll(() => { for (const dir of dirs) rmSync(dir, { recursive: true, force: true }); });
const tempDir = () => { const dir = mkdtempSync(join(tmpdir(), "session-state-")); dirs.push(dir); return dir; };
const tick = () => new Promise((r) => setTimeout(r, 0));

/** One plugin process in `dir`: a headless `run` starts a new one per turn. */
async function proc(dir: string) {
  const prompts: string[] = [];
  const client: any = { session: { prompt: async (o: any) => { prompts.push(o.body.parts[0].text); return {}; }, abort: async () => ({}) } };
  const hooks: any = await (LocalcodePlugin as any)({ client, directory: dir });
  const sid = "ses_1";
  let n = 0;
  return {
    hooks, prompts, sid,
    user: async (text: string) => { const out = { parts: [{ type: "text", text }] }; await hooks["chat.message"]({ sessionID: sid }, out); return out.parts.slice(1).map((p: any) => p.text); },
    todos: (todos: any[]) => hooks.event({ event: { type: "todo.updated", properties: { sessionID: sid, todos } } }),
    tool: async (tool: string, args: any, output = "") => {
      await hooks["tool.execute.after"]({ tool, sessionID: sid, callID: `c${++n}`, args }, { title: "", output, metadata: {} });
      await hooks.event({ event: { type: "message.part.updated", properties: { part: { id: `p${n}`, type: "step-finish", sessionID: sid } } } });
    },
    idle: async () => { await hooks.event({ event: { type: "session.idle", properties: { sessionID: sid } } }); await tick(); },
  };
}

const PLAN = [
  { content: "Add a docstring", status: "completed" },
  { content: "Add sub(a, b)", status: "pending" },
  { content: "Run the tests", status: "pending" },
];

describe("open todos survive a new process (run --continue)", () => {
  test("a continued session's next user message carries the open todos and the gate still sees them", async () => {
    const dir = tempDir();
    const first = await proc(dir);
    await first.user("Plan three steps; do only the first.");
    await first.todos(PLAN);
    // The next turn runs in a new process, as `localcode-ui run --continue` does.
    const second = await proc(dir);
    const added = await second.user("Now do the rest.");
    expect(added.join("\n")).toContain("OPEN TODOS FROM AN EARLIER REQUEST");
    expect(added.join("\n")).toContain("2. [ ] Add sub(a, b)");
    await second.tool("read", { filePath: join(dir, "calc.py") });
    await second.idle();
    expect(second.prompts).toHaveLength(1);
    expect(second.prompts[0]).toContain("2 unfinished todo(s)");
  });

  test("a finished plan stays finished, and another session starts with none", async () => {
    const dir = tempDir();
    const first = await proc(dir);
    await first.user("go");
    await first.todos(PLAN.map((t) => ({ ...t, status: "completed" })));
    const second = await proc(dir);
    expect((await second.user("thanks")).join("\n")).not.toContain("OPEN TODOS FROM AN EARLIER REQUEST");
    const other = await proc(dir);
    const out = { parts: [{ type: "text", text: "hi" }] };
    first.hooks["localcode.saveSession"]("ses_1", { todos: PLAN });
    await other.hooks["chat.message"]({ sessionID: "ses_other" }, out);
    expect(out.parts).toHaveLength(1);
  });

  test("an interrupted turn leaves no todos for the next process", async () => {
    const dir = tempDir();
    const first = await proc(dir);
    await first.user("go");
    await first.todos(PLAN);
    await first.hooks.event({ event: { type: "session.error", properties: { sessionID: first.sid, error: { name: "MessageAbortedError" } } } });
    expect(first.hooks["localcode.loadSession"](first.sid).todos).toEqual([]);
    const second = await proc(dir);
    expect((await second.user("go on")).join("\n")).not.toContain("OPEN TODOS FROM AN EARLIER REQUEST");
  });
});

describe("the open-todo nudge respects a narrowed scope for the rest of the turn", () => {
  test("declined once, it does not fire again after a later nudge makes the model run a check", async () => {
    const dir = tempDir();
    const h = await proc(dir);
    await h.user("Add a docstring, add sub(a, b), then run the tests. Do only the first step for now.");
    await h.todos(PLAN);
    await h.tool("edit", { filePath: join(dir, "calc.py"), oldString: "a", newString: "b" });
    await h.idle();
    expect(h.prompts).toHaveLength(1);
    expect(h.prompts[0]).toContain("2 unfinished todo(s)");
    // The model stops without a tool: it kept the user's limit.
    await h.idle();
    // Something else (the verification nudge) has it run the tests; it then stops again.
    await h.tool("bash", { command: "python3 -m unittest -q" }, "OK");
    await h.idle();
    expect(h.prompts.filter((p) => p.includes("unfinished todo"))).toHaveLength(1);
    // A new user message starts a new turn: the gate is armed again.
    await h.user("Now do the rest.");
    await h.tool("read", { filePath: join(dir, "calc.py") });
    await h.idle();
    expect(h.prompts.filter((p) => p.includes("unfinished todo"))).toHaveLength(2);
  });
});

test("the runtime date stays out of the shared prefix and reaches the first user message", () => {
  const split = (date: string) => splitSessionInstructions([{ metadata: { experimental: { instructions: [
    { key: "core/date", text: date }, { key: "core/base", text: "rules" },
  ] } } }]);
  const a = split("Wed Dec 16 2026");
  expect(a.system).toEqual(split("Thu Dec 17 2026").system);
  expect(JSON.stringify(a.system)).not.toContain("Dec");
  const messages = [{ role: "user", content: "hello" }];
  expect(JSON.stringify(withSessionContext(messages, a.session))).toContain("Wed Dec 16 2026");
  expect(messages[0].content).toBe("hello");
});

test("compaction guidance asks for user-given facts word for word, not file pointers", async () => {
  const hooks: any = await (LocalcodePlugin as any)({ client: {}, directory: tempDir() });
  const output = { context: [] as string[] };
  await hooks["experimental.session.compacting"]({}, output);
  expect(output.context).toHaveLength(1);
  expect(output.context[0]).toContain("Copy word for word");
  expect(output.context[0]).toContain("without opening any file");
});
