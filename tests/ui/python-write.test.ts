import { expect, test } from "bun:test";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pythonWriteHint } from "../../src/localcode/ui/plugin/server";

test("compile the write body in isolation without executing it", async () => {
  const python = Bun.which("python3")!;
  const root = mkdtempSync(join(tmpdir(), "compile-"));
  try {
    const marker = join(root, "executed");
    const hint = (content: string) => pythonWriteHint("write", { filePath: "test.py", content }, python);
    expect(await hint(`open(${JSON.stringify(marker)}, "w").close()`)).toBeUndefined();
    expect(existsSync(marker)).toBe(false);
    expect(await hint("def f():\n    continue")).toContain("SyntaxError on line 2");
    expect(await hint("def f():\n    for i in range(3):\n        continue")).toBeUndefined();
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("skip partial edits, other types, large writes and unavailable compilers", async () => {
  const args = { path: "foo.py", content: "return" };
  const python = Bun.which("python3")!;
  expect(await pythonWriteHint("edit", args, python)).toBeUndefined();
  expect(await pythonWriteHint("write", { ...args, path: "foo.txt" }, python)).toBeUndefined();
  expect(await pythonWriteHint("write", { ...args, content: "return\n".repeat(50000) }, python)).toBeUndefined();
  expect(await pythonWriteHint("write", args, "/missing/python")).toBeUndefined();
  expect(await pythonWriteHint("write", args, "python")).toBeUndefined();
});
