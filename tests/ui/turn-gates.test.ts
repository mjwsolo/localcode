import { expect, test } from "bun:test";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import LocalcodePlugin from "../../src/localcode/ui/plugin/localcode";

async function turn(dir: string, ask: string) {
  const h: any = await (LocalcodePlugin as any)({ client: { session: { prompt: async () => {} }, tui: { showToast: async () => {} } }, directory: dir });
  await h["chat.message"]({ sessionID: "A", agent: "build" }, { parts: [{ type: "text", text: ask }] });
  return { h };
}

test("a dev server is the shell tool's business: it has a background parameter and a timeout", async () => {
  const { h } = await turn(mkdtempSync(join(tmpdir(), "lc-")), "start the app");
  await h["tool.execute.before"]({ tool: "bash", sessionID: "A" }, { args: { command: "npm run dev", background: true } });
  await h["tool.execute.before"]({ tool: "bash", sessionID: "A" }, { args: { command: "npm run dev" } });
});

test("read refuses a URL and points at webfetch", async () => {
  const { h } = await turn(mkdtempSync(join(tmpdir(), "lc-")), "look up the docs");
  await expect(h["tool.execute.before"]({ tool: "read", sessionID: "A" }, { args: { filePath: "https://example.com/docs/page" } }))
    .rejects.toThrow(/local files only[\s\S]*webfetch/);
});

test("a shell command runs exactly as the model wrote it", async () => {
  const { h } = await turn(mkdtempSync(join(tmpdir(), "lc-")), "run the tests");
  for (const command of ["python3 -m unittest test_sum 2>&1 | tail -1", "npm test | head -5; echo done", "python3 -m http.server 8000"]) {
    const output = { args: { command } };
    await h["tool.execute.before"]({ tool: "bash", sessionID: "A" }, output);
    expect(output.args).toEqual({ command });
  }
});
