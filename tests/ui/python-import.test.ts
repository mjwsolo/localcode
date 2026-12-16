import { expect, test } from "bun:test";
import { mkdtempSync, mkdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pythonImportHint } from "../../src/localcode/ui/plugin/localcode";

test("Python check advice requires a failed check and a matching source inside its workspace", () => {
  const parent = mkdtempSync(join(tmpdir(), "lc-import-"));
  try {
    const root = join(parent, "workspace");
    const src = join(root, "sub project", "src");
    mkdirSync(join(src, "pkg"), { recursive: true });
    writeFileSync(join(src, "pkg", "__init__.py"), "");
    writeFileSync(join(src, "local_mod.py"), "");
    writeFileSync(join(parent, "external.py"), "");
    symlinkSync(join(parent, "external.py"), join(src, "external.py"));
    const hint = (name: string, command = "pytest", exit = 1, workdir = "sub project") =>
      pythonImportHint({ tool: "bash", args: { command, workdir }, metadata: { exit },
        output: "E   ModuleNotFoundError: No module named '" + name + "'" }, root);
    expect(hint("pkg")).toContain("src/pkg/__init__.py");
    expect(hint("pkg")).toContain("report the exact command and the original import failure");
    expect(hint("local_mod", 'cd "sub project" && PYTHONDONTWRITEBYTECODE=1 python -m unittest discover', 1, ".")).toContain("PYTHONPATH=src");
    expect(hint("external")).toBeUndefined();
    expect(hint("unknown")).toBeUndefined();
    expect(hint("pkg.child")).toBeUndefined();
    expect(hint("pkg", "pytest", 0)).toBeUndefined();
    expect(hint("pkg", "PYTHONPATH=src pytest")).toBeUndefined();
    expect(hint("pkg", "cat test.log")).toBeUndefined();
    expect(hint("pkg", "pytest", 1, ".")).toBeUndefined();
    symlinkSync(join(root, "sub project"), join(parent, "alias"));
    expect(hint("pkg", "pytest", 1, "../alias")).toContain("PYTHONPATH=src");
    expect(hint("pkg", "pytest", 1, "..")).toBeUndefined();
  } finally {
    rmSync(parent, { recursive: true, force: true });
  }
});
