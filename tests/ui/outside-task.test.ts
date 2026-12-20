import { expect, test } from "bun:test";
import { realpathSync } from "node:fs";
import { tmpdir } from "node:os";
import { runOutsideTask, taskAnswer } from "../../src/localcode/ui/plugin/outside-task";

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
  expect(await runOutsideTask(context, tmpdir(), "count files", 0)).toBe("Done.");
  expect(log.slice(0, 3)).toEqual([
    ["create", { location: { directory: realpathSync(tmpdir()) }, model: { id: "m-Q4", providerID: "localcode", variant: "low" } }],
    ["navigate", "new"], ["prompt", "new", "count files"]]);
  const reading = window({ here: "mine" });   // a chat on screen with nothing running gives way
  await runOutsideTask(reading.context, tmpdir(), "x", 0);
  expect(reading.log).toContainEqual(["navigate", "new"]);
});

test("it does not take the screen from a reply that is running", async () => {
  const { context, log } = window({ here: "mine", busy: true });
  await runOutsideTask(context, tmpdir(), "x", 0);
  expect(log.map((l) => l[0])).toEqual(["create", "toast", "prompt", "wait"]);
  expect(log[1][1]).toContain("/resume");
});

test("it waits for LocalCode's own follow-ups", async () => {
  const { context, log } = window({ statuses: ["running", "idle"] });
  await runOutsideTask(context, tmpdir(), "x", 0);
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
  await runOutsideTask(context, tmpdir(), "x", 0, async () => false, 5);
  expect(log.at(-1)).toEqual(["interrupt", "new"]);
});

test("a task uses the model that is loaded, not the one this window still shows after a switch", async () => {
  const run = async (loaded: () => Promise<string | undefined>) => {
    const { context, log } = window();
    await runOutsideTask(context, tmpdir(), "x", 0, undefined, undefined, loaded);
    return log[0][1].model;
  };
  expect(await run(async () => "other-Q4")).toEqual({ id: "other-Q4", providerID: "localcode" });
  expect(await run(async () => "m-Q4")).toEqual({ id: "m-Q4", providerID: "localcode", variant: "low" });
  expect(await run(async () => { throw new Error("no answer"); })).toEqual({ id: "m-Q4", providerID: "localcode", variant: "low" });
});
