import { expect, test } from "bun:test";
import { mkdtempSync, writeFileSync, utimesSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import LocalcodePluginDefault from "../../src/localcode/ui/plugin/localcode";
const { addedLines, filesCreatedSince, isStubLine } = LocalcodePluginDefault as any;

test("only the text an edit added counts as the agent's own lines", () => {
  expect(addedLines({ tool: "write", args: { path: "a.py", content: "x = 1\n# TODO wire it" } })).toEqual(["x = 1", "# TODO wire it"]);
  expect(addedLines({ tool: "edit", args: { path: "a.py", oldString: "# TODO old", newString: "done()" } })).toEqual(["done()"]);
  const patch = "*** Begin Patch\n*** Update File: a.py\n@@\n-# TODO old\n+fixed()\n+# FIXME later\n*** End Patch";
  expect(addedLines({ tool: "apply_patch", args: { patchText: patch } }).filter((l: string) => isStubLine(l))).toEqual(["# FIXME later"]);
});

test("a project's existing files are not 'created this turn', even when their modified time is new", async () => {
  const root = mkdtempSync(join(tmpdir(), "lc-gate-"));
  writeFileSync(join(root, "old.py"), "# TODO from the user\n");
  await new Promise((r) => setTimeout(r, 30));
  const turnStart = Date.now();
  const now = new Date();
  utimesSync(join(root, "old.py"), now, now);                 // touched by git, an editor or the harness
  writeFileSync(join(root, "new.py"), "# TODO by the agent\n"); // created during the turn
  const created = filesCreatedSince(root, turnStart).map((p: string) => p.split("/").pop());
  expect(created).toEqual(["new.py"]);
});
