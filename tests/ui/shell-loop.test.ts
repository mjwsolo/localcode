/** A shell command repeated with the same result, through the real adapter path, is pointed out. */
import { expect, test } from "bun:test";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import plugin from "../../src/localcode/ui/plugin/server";

test("the same shell command with the same result is pointed out after three runs", async () => {
  const directory = mkdtempSync(join(tmpdir(), "shell-loop-"));
  writeFileSync(join(directory, "app.py"), "x = 1\n");
  const toolHooks = new Map<string, any>(), sessionHooks = new Map<string, any>();
  const synthetic: any[] = [];
  const ctx: any = {
    location: { directory },
    rpc: { async register() { return { events: { async emit() {} } }; } },
    tool: { async transform(fn: any) { fn({ add() {} }); }, async hook(n: string, f: any) { toolHooks.set(n, f); } },
    session: { async hook(n: string, f: any) { sessionHooks.set(n, f); }, async get() { return { agent: "build" }; },
      async synthetic(i: any) { synthetic.push(i); }, async interrupt() {} },
    event: { subscribe() { return { async *[Symbol.asyncIterator]() {} }; }, async *stream() {} },
  };
  const dispose = await plugin.setup(ctx);
  try {
    await sessionHooks.get("prompt")!({ sessionID: "ses", messageID: "m", prompt: { text: "fix the failing test" }, metadata: {} });
    const shell = { tool: "shell", sessionID: "ses", input: { command: "python3 -m unittest test_shipping.py" } };
    const text = "\n----------------------------------------------------------------------\nRan 0 tests in 0.000s\n\nNO TESTS RAN\n";
    for (let i = 0; i < 3; i++) {
      await toolHooks.get("execute.before")!(shell);
      await toolHooks.get("execute.after")!({ ...shell, status: "completed", result: { content: [{ type: "text", text }, { type: "text", text: "Exit code: 5" }], metadata: { exit: 5 } } });
    }
    for (let i = 0; i < 50 && !synthetic.length; i++) await new Promise(r => setTimeout(r, 10));
    expect(synthetic.map(s => s.text).join("\n")).toContain("bash was called 3 times");
  } finally { await dispose?.(); }
});
