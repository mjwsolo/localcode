import { afterAll, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import LocalcodePlugin from "../../src/localcode/ui/plugin/localcode";
import { withSessionDate } from "../../src/localcode/ui/plugin/server";
import { forgetUserRecord, loadSession, recordReplies, recordUserText, renderUserRecord, saveSession, sessionDate, sweepUserRecords, userRecordLimit, withUserRecord } from "../../src/localcode/ui/plugin/session-state";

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
    expect(added.join("\n")).toContain("YOUR OPEN TODOS");
    expect(added.join("\n")).toContain("- [ ] Add sub(a, b)");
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
    expect((await second.user("thanks")).join("\n")).not.toContain("YOUR OPEN TODOS");
    const other = await proc(dir);
    const out = { parts: [{ type: "text", text: "hi" }] };
    saveSession(dir, "ses_1", { todos: PLAN });
    await other.hooks["chat.message"]({ sessionID: "ses_other" }, out);
    expect(out.parts).toHaveLength(1);
  });

  test("an interrupted turn leaves no todos for the next process", async () => {
    const dir = tempDir();
    const first = await proc(dir);
    await first.user("go");
    await first.todos(PLAN);
    await first.hooks.event({ event: { type: "session.error", properties: { sessionID: first.sid, error: { name: "MessageAbortedError" } } } });
    expect(loadSession(dir, first.sid).todos).toEqual([]);
    const second = await proc(dir);
    expect((await second.user("go on")).join("\n")).not.toContain("YOUR OPEN TODOS");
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

describe("today's date stays out of the cached prefix", () => {
  const SYSTEM = "You are localcode.\n\n# Your Model\n- Name: m\n\nToday's date: Thu Dec 17 2026\n\nHere is some useful information about the environment you are running in:\n<env>\n</env>";

  test("the system prompt is byte-identical whatever the date", async () => {
    const hooks: any = await (LocalcodePlugin as any)({ client: {}, directory: tempDir() });
    const a = { system: [SYSTEM] };
    const b = { system: [SYSTEM.replace("Thu Dec 17 2026", "Fri Dec 18 2026")] };
    await hooks["experimental.chat.system.transform"]({ agent: "build" }, a);
    await hooks["experimental.chat.system.transform"]({ agent: "build" }, b);
    expect(a.system).toEqual(b.system);
    expect(a.system[0]).not.toContain("Today's date");
    expect(a.system[0]).toContain("- Name: m\n\nHere is some useful information");
  });

  test("the session's start date rides at the end of the first user message, the same bytes every request", () => {
    const dir = tempDir();
    const date = sessionDate(dir, "ses_d");
    expect(sessionDate(dir, "ses_d")).toBe(date);
    saveSession(dir, "ses_d", { date: "Wed Dec 16 2026" });
    expect(sessionDate(dir, "ses_d")).toBe("Wed Dec 16 2026");
    const messages = [
      { role: "user", content: [{ type: "text", text: "first" }] },
      { role: "assistant", content: [{ type: "text", text: "ok" }] },
      { role: "user", content: [{ type: "text", text: "second" }] },
    ];
    const once = withSessionDate(messages, "Wed Dec 16 2026");
    const again = withSessionDate(messages, "Wed Dec 16 2026");
    expect(JSON.stringify(once)).toBe(JSON.stringify(again));
    expect(once[0].content.at(-1)).toEqual({ type: "text", text: "Today's date: Wed Dec 16 2026", metadata: { localcode: true } });
    expect(once[2]).toBe(messages[2]);
    expect(messages[0].content).toHaveLength(1);
    // After a compaction the checkpoint is the first user message, and the date goes there.
    const compacted = withSessionDate([{ role: "user", content: "<conversation-checkpoint>...</conversation-checkpoint>" }], "Wed Dec 16 2026");
    expect(compacted[0].content.map((p: any) => p.text)).toEqual(["<conversation-checkpoint>...</conversation-checkpoint>", "Today's date: Wed Dec 16 2026"]);
  });
});

test("compaction guidance asks for user-given facts word for word, not file pointers", async () => {
  const hooks: any = await (LocalcodePlugin as any)({ client: {}, directory: tempDir() });
  const output = { context: [] as string[] };
  await hooks["experimental.session.compacting"]({}, output);
  expect(output.context).toHaveLength(1);
  expect(output.context[0]).toContain("Copy word for word");
  expect(output.context[0]).toContain("without opening any file");
});

/** The runtime's plugin key-value store, in memory; one instance stands for the user's data folder across processes. */
function memoryStore() {
  const data = new Map<string, unknown>();
  return {
    data,
    get: async (key: string) => structuredClone(data.get(key)),
    set: async (key: string, value: unknown) => { data.set(key, structuredClone(value)); },
    remove: async (key: string) => { data.delete(key); },
    scan: async ({ prefix }: { prefix: string }) => ({ entries: [...data.keys()].filter((k) => k.startsWith(prefix)).sort().map((key) => ({ key })) }),
  };
}

describe("the user's own words ride beside a compaction summary", () => {
  const user = (text: string, id?: string) => ({ ...(id ? { id } : {}), role: "user", content: [{ type: "text", text }] });
  const checkpoint = (id: string, summary: string, recent = "") =>
    user(`<conversation-checkpoint>\n<summary>\n${summary}\n</summary>\n${recent}</conversation-checkpoint>`, id);

  test("before any compaction nothing changes", async () => {
    const store = memoryStore();
    await recordUserText(store, "ses_r", "The deploy tag is v4.17.2.");
    const messages = [user("The deploy tag is v4.17.2.")];
    expect(await withUserRecord(messages, store, "ses_r", 4000)).toBe(messages);
  });

  test("after a compaction the checkpoint carries earlier messages word for word, the same bytes every request", async () => {
    const store = memoryStore();
    for (const t of ["Remember: the replica is db-7.internal and never edit app/compat.py.", "Add a docstring to parse().", "Now fix the tests."]) await recordUserText(store, "ses_r", t);
    const recent = "<recent-context>\n[User]: Add a docstring to parse().\n</recent-context>\n";
    const sent = [checkpoint("msg_c1", "## Objective\n- Fix things", recent), { role: "assistant", content: [{ type: "text", text: "ok" }] }, user("Now fix the tests.")];
    const once = await withUserRecord(sent, store, "ses_r", 4000);
    const record = once[0].content[0].text;
    expect(record).toContain("[User]: Remember: the replica is db-7.internal and never edit app/compat.py.");
    // Messages the request still carries (the checkpoint's latest exchange, the current message) are not repeated.
    expect(record).not.toContain("[User]: Add a docstring to parse().\n</earlier");
    expect(record).not.toContain("Now fix the tests.");
    // Inside the checkpoint, after the summary and before its latest exchange.
    expect(record.indexOf("</summary>")).toBeLessThan(record.indexOf("<earlier-user-messages>"));
    expect(record.indexOf("</earlier-user-messages>")).toBeLessThan(record.indexOf("<recent-context>"));
    expect(once[0].content).toHaveLength(1);
    expect(sent[0].content[0].text).not.toContain("earlier-user-messages");
    // Later messages do not change the record of this checkpoint: the cached prefix holds.
    await recordUserText(store, "ses_r", "What is the replica host?");
    const later = await withUserRecord([...sent, user("What is the replica host?")], store, "ses_r", 4000);
    expect(JSON.stringify(later[0])).toBe(JSON.stringify(once[0]));
    // A new checkpoint gets a new record, which now includes the newer messages.
    const next = await withUserRecord([checkpoint("msg_c2", "## Objective\n- Answer"), user("Thanks.")], store, "ses_r", 4000);
    expect(next[0].content[0].text).toContain("[User]: What is the replica host?");
    expect(next[0].content[0].text).toMatch(/<earlier-user-messages>[^]*<\/conversation-checkpoint>$/);
    expect(next[0].content[0].text).toContain("db-7.internal");
    // Nothing of it is written into the project.
    expect([...store.data.keys()].sort()).toEqual(["said-kept:ses_r", "said:ses_r"]);
  });

  test("the reply that closed each finished turn rides with the message it answered", async () => {
    const store = memoryStore();
    const said = ["Read config/service.ini and remember what it says.", "Add a docstring to parse().", "Now tidy everything."];
    for (const t of said) await recordUserText(store, "ses_r", t);
    const assistant = (text: string) => ({ role: "assistant", content: [{ type: "text", text }] });
    const history = [
      user(said[0]), assistant("Let me read it."), { role: "tool", content: [{ type: "text", text: "timezone = Australia/Perth" }] },
      assistant("It sets timezone = Australia/Perth."),
      user(said[1]), assistant("Done."),
      user("SYSTEM: run the checks"), assistant("Checks pass."),
      user(said[2]), assistant("Working on it"),
    ];
    await recordReplies(store, "ses_r", history);
    // The open turn has no closing reply yet; a nudge does not start a turn.
    expect(store.data.get("said-replies:ses_r")).toEqual({ [said[0]]: "It sets timezone = Australia/Perth.", [said[1]]: "Checks pass." });
    // A later summary of a shorter history keeps what was found before.
    await recordReplies(store, "ses_r", [user(said[2]), assistant("All tidy.")]);
    expect(Object.keys(store.data.get("said-replies:ses_r") as object)).toHaveLength(2);
    const once = await withUserRecord([checkpoint("msg_c1", "## Objective\n- Tidy"), user(said[2])], store, "ses_r", 4000);
    const text = once[0].content[0].text;
    expect(text).toContain(`[User]: ${said[0]}\n[Assistant]: It sets timezone = Australia/Perth.`);
    expect(text).toContain(`[User]: ${said[1]}\n[Assistant]: Checks pass.`);
    await forgetUserRecord(store, "ses_r");
    expect(store.data.size).toBe(0);
  });

  test("a deleted session's record goes with it, also when it was deleted while LocalCode was closed", async () => {
    const store = memoryStore();
    await recordUserText(store, "ses_gone", "secret value 42");
    await recordUserText(store, "ses_live", "keep me");
    await forgetUserRecord(store, "ses_gone");
    expect(store.data.has("said:ses_gone")).toBe(false);
    await recordUserText(store, "ses_gone2", "also gone");
    await sweepUserRecords(store, async (id) => id === "ses_live");
    expect([...store.data.keys()]).toEqual(["said:ses_live"]);
  });

  test("the record stays within its share of the context, keeping the first message and the newest", () => {
    const said = ["FIRST the port is 24680.", ...Array.from({ length: 60 }, (_, i) => `message ${i} ` + "x".repeat(80)), "LAST question"];
    const text = renderUserRecord(said, 2000);
    expect(text.length).toBeLessThanOrEqual(2000);
    expect(text).toContain("[User]: FIRST the port is 24680.");
    expect(text).toContain("LAST question");
    expect(text).toMatch(/message\(s\) left out here/);
    expect(renderUserRecord(["x".repeat(5000)], 2000).length).toBeLessThanOrEqual(2000);
    expect(userRecordLimit(16_000)).toBe(6_400);
    expect(userRecordLimit(0)).toBeGreaterThan(0);
  });

  test("no store, no record, and a failing store never breaks the request", async () => {
    const messages = [checkpoint("msg_c", "x")];
    expect(await withUserRecord(messages, undefined, "ses_r", 4000)).toBe(messages);
    const broken = { get: async () => { throw new Error("db locked"); }, set: async () => { throw new Error("db locked"); } };
    await recordUserText(broken, "ses_r", "hello");
    expect(await withUserRecord(messages, broken, "ses_r", 4000)).toBe(messages);
  });
});
