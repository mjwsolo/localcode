import { expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import LocalcodePlugin from "../../src/localcode/ui/plugin/localcode";

async function turn(dir: string, ask: string) {
  const nudges: string[] = [];
  const h: any = await (LocalcodePlugin as any)({ client: { session: { prompt: async (i: any) => { nudges.push(i.body.parts[0].text); } }, tui: { showToast: async () => {} } }, directory: dir });
  await h["chat.message"]({ sessionID: "A", agent: "build" }, { parts: [{ type: "text", text: ask }] });
  const finish = async () => {
    for (const part of [{ type: "tool" }, { type: "step-finish", id: "1" }, { type: "text", text: "Done." }]) {
      await h.event({ event: { type: "message.part.updated", properties: { part: { ...part, sessionID: "A" } } } });
    }
    await h.event({ event: { type: "session.idle", properties: { sessionID: "A" } } });
  };
  return { h, nudges, finish };
}

test("a dev server started with the shell tool's background parameter is allowed", async () => {
  const { h } = await turn(mkdtempSync(join(tmpdir(), "lc-")), "start the app");
  await h["tool.execute.before"]({ tool: "bash", sessionID: "A" }, { args: { command: "npm run dev", background: true } });
  await expect(h["tool.execute.before"]({ tool: "bash", sessionID: "A" }, { args: { command: "npm run dev" } })).rejects.toThrow(/"background": true/);
});

test("read refuses a URL and points at webfetch", async () => {
  const { h } = await turn(mkdtempSync(join(tmpdir(), "lc-")), "look up the docs");
  await expect(h["tool.execute.before"]({ tool: "read", sessionID: "A" }, { args: { filePath: "https://example.com/docs/page" } }))
    .rejects.toThrow(/local files only[\s\S]*webfetch/);
});

test("a documentation-only edit is not asked to run a check", async () => {
  const dir = mkdtempSync(join(tmpdir(), "lc-"));
  writeFileSync(join(dir, "README.md"), "Readme\n");
  const { h, nudges, finish } = await turn(dir, "fix the typo in the README");
  await h["tool.execute.before"]({ tool: "edit", sessionID: "A" }, { args: { filePath: "README.md" } });
  await h["tool.execute.after"]({ tool: "edit", args: { filePath: "README.md", oldString: "Readme", newString: "README" }, sessionID: "A" }, { output: "Edited", metadata: { diff: "-Readme\n+README" } });
  await finish();
  expect(nudges.filter((n) => n.includes("smallest relevant existing check"))).toHaveLength(0);
});

test("the user's own TODOs are not placeholders after the agent rewrites the file with sed -i", async () => {
  const dir = mkdtempSync(join(tmpdir(), "lc-"));
  writeFileSync(join(dir, "app.py"), "def f():\n    # TODO(user): handle unicode later\n    return 1\n");
  await Bun.sleep(1100);
  const { h, nudges, finish } = await turn(dir, "make f return 2");
  await h["tool.execute.before"]({ tool: "bash", sessionID: "A" }, { args: { command: "sed -i '' 's/return 1/return 2/' app.py" } });
  execFileSync("sed", ["-i", "", "s/return 1/return 2/", join(dir, "app.py")]);
  await h["tool.execute.after"]({ tool: "bash", args: { command: "sed -i '' 's/return 1/return 2/' app.py" }, sessionID: "A" }, { output: "", metadata: { exit: 0 } });
  await finish();
  expect(nudges.filter((n) => n.includes("placeholders"))).toHaveLength(0);
});
