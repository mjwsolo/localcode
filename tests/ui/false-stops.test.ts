/** Cases where a gate stopped, refused or sent back work that was fine, or let unfinished work end as done. */
import { afterAll, describe, expect, test } from "bun:test";
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Plugin, { SameCall } from "../../src/localcode/ui/plugin/localcode";
import { MAX_TERMS, searchTerms } from "../../src/localcode/ui/plugin/retrieval";
import { recordReplies, recordUserText, renderUserRecord } from "../../src/localcode/ui/plugin/session-state";

const { BACKGROUND_WAIT, SAME_CALL_STOP_AFTER } = Plugin as any;

const dirs: string[] = [];
const children: { kill(): unknown }[] = [];
afterAll(() => { for (const c of children) c.kill(); for (const d of dirs) rmSync(d, { recursive: true, force: true }); });
function project(files: Record<string, string> = { "a.py": "x = 1\n" }) {
  const dir = mkdtempSync(join(tmpdir(), "false-stops-")); dirs.push(dir);
  for (const [name, text] of Object.entries(files)) writeFileSync(join(dir, name), text);
  return dir;
}
async function engine(dir = project()) {
  const nudges: string[] = [];
  const to: string[] = [];
  const client = {
    session: { prompt: async (i: any) => { nudges.push(i.body.parts[0].text); to.push(i.path.id); }, abort: async () => {} },
    tui: { showToast: async () => {} },
  };
  const hooks = await (Plugin as any)({ client, directory: dir });
  let n = 0;
  const part = (sessionID: string, p: any) => hooks.event({ event: { type: "message.part.updated", properties: { part: { sessionID, ...p } } } });
  return {
    dir, hooks, nudges, to,
    user: (text: string, continuation = false, s = "A") => hooks["chat.message"]({ sessionID: s, agent: "build", continuation }, { parts: [{ type: "text", text }] }),
    tool: async (tool: string, args: any, output = "ok", metadata: any = {}, s = "A") => {
      await hooks["tool.execute.before"]({ tool, sessionID: s }, { args });
      await part(s, { type: "tool" });
      await hooks["tool.execute.after"]({ tool, args, sessionID: s }, { output, metadata });
      await part(s, { type: "step-finish", id: `p${++n}` });
    },
    say: (text: string) => part("A", { type: "text", text }),
    idle: (s = "A") => hooks.event({ event: { type: "session.idle", properties: { sessionID: s } } }),
    todos: (todos: any[]) => hooks.event({ event: { type: "todo.updated", properties: { sessionID: "A", todos } } }),
    edit: async function (n = 1) { await this.tool("edit", { path: join(dir, "a.py"), oldString: `${n}`, newString: `n${n}` }, "Edited", { diff: `d${n}` }); },
  };
}

describe("the turn's end", () => {
  const waiting = async (pid: number) => {
    const e = await engine();
    await e.user("build and deploy");
    await e.todos([{ content: "build", status: "in_progress" }, { content: "deploy", status: "pending" }]);
    await e.tool("bash", { command: "npm run build", background: true }, "moved to the background", { status: "running", pid });
    await e.say("The build is running.");
    await e.idle();
    return e;
  };
  const sleeper = () => { const c = spawn("sleep", ["60"]); children.push(c); return c; };
  test("waiting for a running background command is not unfinished work; an ended command is not waited for", async () => {
    const child = sleeper();
    expect((await waiting(child.pid!)).nudges).toEqual([]);
    const gone = spawn("true"); await new Promise((r) => gone.on("exit", r));
    expect((await waiting(gone.pid!)).nudges).toHaveLength(1);
  });
  test("the gates run on their own when the command ends without a notice or takes too long, and not when the session woke", async () => {
    const saved = { ...BACKGROUND_WAIT };
    BACKGROUND_WAIT.every = 20;
    try {
      const child = sleeper();
      const e = await waiting(child.pid!);
      const woken = await waiting(child.pid!);
      woken.hooks["localcode.refusals"]("A", []);
      await Bun.sleep(100);
      expect(e.nudges).toEqual([]);
      await new Promise((r) => { child.on("exit", r); child.kill(); });
      await Bun.sleep(150);
      expect(e.nudges).toHaveLength(1);
      expect(e.nudges[0]).toContain("unfinished todo");
      expect(woken.nudges).toEqual([]);
      await woken.idle();
      expect(woken.nudges).toHaveLength(1);
      BACKGROUND_WAIT.max = 60;
      const slow = await waiting(sleeper().pid!);
      expect(slow.nudges).toEqual([]);
      await Bun.sleep(250);
      expect(slow.nudges).toHaveLength(1);
    } finally { Object.assign(BACKGROUND_WAIT, saved); }
  });

  test("a question, or an answer without any edit, does not reopen an earlier request's plan; work on the files does", async () => {
    for (const edits of [0, 1]) {
      const e = await engine();
      await e.user("build"); await e.todos([{ content: "old work", status: "pending" }]);
      await e.user("Now look at a.py.");
      await e.tool("read", { path: "a.py" }); if (edits) await e.edit();
      await e.say("It sets x to 1."); await e.idle();
      expect(e.nudges).toHaveLength(edits);
    }
  });
  test("a turn that ended by asking the user waits for them, open todos or not", async () => {
    const e = await engine();
    await e.user("build it"); await e.todos([{ content: "pick a database", status: "in_progress" }, { content: "write it", status: "pending" }]);
    await e.edit();
    await e.tool("question", { questions: [{ question: "Postgres or SQLite?" }] }, "dismissed");
    await e.say("Tell me which database you want."); await e.idle();
    expect(e.nudges).toEqual([]);
  });

  test("the todo nudge quotes what the user typed last, and the end of a long message", async () => {
    const long = "Do this long job. " + "details ".repeat(80);
    for (const typed of [[long, "Leave the second part for tomorrow"], [long + "Leave the second part for tomorrow"]]) {
      const e = await engine();
      await e.user(typed[0]);
      await e.todos([{ content: "one", status: "completed" }, { content: "two", status: "pending" }]);
      if (typed[1]) await e.user(typed[1], true);
      await e.edit();
      await e.say("The first part is finished."); await e.idle();
      expect(e.nudges[0].split("latest message: ")[1]).toContain("for tomorrow");
    }
  });
});

describe("sessions the user is not typing in", () => {
  const loop = async (e: any, s: string, rounds = SAME_CALL_STOP_AFTER) => { for (let i = 0; i < rounds; i++) await e.tool("websearch", { q: "same" }, "none", {}, s); };
  test("a subagent repeating one call is nudged, then stopped; its parent is not, and its next run starts clean", async () => {
    const e = await engine();
    await e.user("look into it"); await e.todos([{ content: "parent item", status: "pending" }]);
    await loop(e, "child");
    expect(e.to).toEqual(["child"]);
    expect(e.nudges[0]).not.toContain("parent item");
    expect(e.hooks["localcode.stopReason"]("child")).toContain("same tool call was repeated");
    await expect(e.tool("read", { path: "a.py" }, "", {}, "child")).rejects.toThrow("LocalCode stopped this task");
    expect(e.hooks["localcode.stopReason"]("A")).toBe("");
    await e.idle("child");
    expect(e.hooks["localcode.stopReason"]("child")).toBe("");
    await e.tool("read", { path: "a.py" }, "x", {}, "child");
  });
  test("a subagent that keeps reading the same files is left alone: only repetition is judged", async () => {
    const e = await engine();
    await e.user("look into it");
    for (let i = 0; i < 40; i++) await e.tool("read", { path: `f${i % 3}.py` }, "x", {}, "child");
    expect(e.nudges).toEqual([]);
  });
});

test("the same call is a loop only while its result stays the same", () => {
  const observe = (events: any[]) => { const t = new SameCall(); return events.map((e) => t.observe(e)); };
  const call = (output: string, args: any = { command: "tail build.log" }) => ({ tool: "bash", args, output });
  expect(observe(Array.from({ length: 5 }, () => call("same")))).toEqual(["none", "none", "nudge", "none", "stop"]);
  expect(observe(Array.from({ length: 20 }, (_, i) => call(`line ${i}`))).every((d) => d === "none")).toBe(true);
  expect(observe(Array.from({ length: 20 }, (_, i) => call("same", { command: `x${i % 2}` }))).every((d) => d === "none")).toBe(true);
});

test("a pasted log cannot start hundreds of searches, and the question's own words are kept", () => {
  const log = Array.from({ length: 600 }, (_, i) => `sym${i.toString(36)}x`).join(" ");
  for (const text of [`where is the plateau tracker ${log}`, `${log} where is the plateau tracker`]) {
    const terms = searchTerms(text);
    expect(terms).toHaveLength(MAX_TERMS);
    expect(terms).toEqual(expect.arrayContaining(["plateau", "tracker"]));
  }
  expect(searchTerms("plateau tracker")).toEqual(["plateau", "tracker"]);
});

test("a message sent more than once does not carry its first reply each time", async () => {
  const data = new Map<string, unknown>();
  const store = { get: async (k: string) => data.get(k), set: async (k: string, v: unknown) => { data.set(k, v); } };
  const turns = [["Port is 8080", "noted"], ["continue", "Step 1 done"], ["now tests", "written"], ["continue", "Step 2 failed, use port 9090"]];
  const messages = turns.flatMap(([u, a]) => [{ role: "user", content: [{ type: "text", text: u }] }, { role: "assistant", content: [{ type: "text", text: a }] }]);
  for (const [u] of turns) await recordUserText(store, "s", u);
  await recordReplies(store, "s", messages);
  const record = renderUserRecord(data.get("said:s") as string[], 4000, data.get("said-replies:s") as any);
  expect(record).toContain("[Assistant]: noted");
  expect(record).toContain("[Assistant]: written");
  expect(record).not.toContain("Step 1 done");
});
