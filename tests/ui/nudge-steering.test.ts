import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import LocalcodePluginDefault from "../../src/localcode/ui/plugin/localcode";
import { toolErrorText } from "../../src/localcode/ui/plugin/context";

const Plugin = LocalcodePluginDefault as any;
const { shellTimeoutMs } = Plugin;
type ToolEvent = { tool: string; args: any; output?: string; metadata?: any };

const dirs: string[] = [];
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });
const tempDir = (prefix: string) => { const d = mkdtempSync(join(tmpdir(), prefix)); dirs.push(d); return d; };

async function boot() {
  const prompts: string[] = [];
  const client: any = { session: { prompt: async (o: any) => { prompts.push(o.body.parts[0].text); return {}; }, abort: async () => ({}) } };
  const dir = tempDir("steering-");
  const hooks: any = await Plugin({ client, directory: dir });
  const sid = "ses_1";
  let n = 0;
  const toolRound = async (ev: ToolEvent) => {
    await hooks["tool.execute.after"]({ tool: ev.tool, sessionID: sid, args: ev.args }, { output: ev.output ?? "", metadata: ev.metadata ?? {} });
    await hooks.event({ event: { type: "message.part.updated", properties: { part: { id: `p${++n}`, type: "step-finish", sessionID: sid } } } });
  };
  const userMessage = (text: string) => hooks["chat.message"]({ sessionID: sid }, { parts: [{ type: "text", text }] });
  const idle = () => hooks.event({ event: { type: "session.idle", properties: { sessionID: sid } } });
  const setTodos = (todos: any[]) => hooks.event({ event: { type: "todo.updated", properties: { todos } } });
  const before = async (tool: string, args: any) => { const output = { args }; await hooks["tool.execute.before"]({ tool, sessionID: sid }, output); return output.args; };
  const event = (e: any) => hooks.event({ event: e });
  return { dir, prompts, toolRound, userMessage, idle, setTodos, before, event };
}
const tick = () => new Promise((r) => setTimeout(r, 0));
const edit = (filePath: string): ToolEvent => ({ tool: "edit", args: { filePath, oldString: "a", newString: "b" } });
const bash = (command: string, exit = 0): ToolEvent => ({ tool: "bash", args: { command }, output: "", metadata: { exit } });

test("a shell timeout under 1000 is read as seconds", async () => {
  expect(shellTimeoutMs(120)).toBe(120_000);
  expect(shellTimeoutMs("30")).toBe(30_000);
  expect(shellTimeoutMs(0.5)).toBe(500);
  expect(shellTimeoutMs(120_000)).toBeUndefined();
  expect(shellTimeoutMs(undefined)).toBeUndefined();
  const h = await boot();
  await h.userMessage("build it");
  expect((await h.before("bash", { command: "make", timeout: 120 })).timeout).toBe(120_000);
  expect((await h.before("bash", { command: "make", timeout: 300_000 })).timeout).toBe(300_000);
  expect((await h.before("bash", { command: "make" })).timeout).toBeUndefined();
});

test("a follow-up sent after the answer asks for what is new, not for the answer again", async () => {
  const h = await boot();
  await h.userMessage("add an export button to the page");
  writeFileSync(join(h.dir, "notes.md"), "x\n");
  await h.setTodos([{ content: "Add the button", status: "in_progress" }]);
  await h.toolRound(bash("ls"));
  await h.event({ type: "message.part.updated", properties: { part: { sessionID: "ses_1", type: "text", text: "The export button is in place and downloads a CSV." } } });
  await h.idle();
  expect(h.prompts).toHaveLength(1);
  expect(h.prompts[0]).toContain("unfinished todo");
  expect(h.prompts[0]).toContain("already shown to the user: do not write it again");
});
