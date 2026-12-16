import { expect, test } from "bun:test";
import { mkdtempSync, mkdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pythonImportHint, pythonTestHint } from "../../src/localcode/ui/plugin/localcode";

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

test("test reads only suggest a source path for a matching local import", () => {
  const parent = mkdtempSync(join(tmpdir(), "lc-read-import-"));
  try {
    const root = join(parent, "project");
    const src = join(root, "src");
    mkdirSync(join(src, "pkg"), { recursive: true });
    mkdirSync(join(root, "tests"));
    writeFileSync(join(src, "pkg", "__init__.py"), "");
    writeFileSync(join(src, "calc.py"), "raise RuntimeError()");
    writeFileSync(join(root, "tests", "test_calc.py"), "");
    writeFileSync(join(parent, "outside.py"), "");
    symlinkSync(join(parent, "outside.py"), join(src, "outside.py"));
    const hint = (line: string, file = "tests/test_calc.py") =>
      pythonTestHint(root, file, "Read file " + file + ", lines 1-2\n1: import unittest\n2: " + line);
    expect(hint("from calc import add")).toContain("PYTHONPATH=src");
    expect(hint("from src.calc import add")).toBeUndefined();
    expect(pythonTestHint(parent, "project/tests/test_calc.py", "Read file test_calc.py, lines 1-1\n1: import calc"))
      .toContain('workdir "project"');
    expect(hint("import pkg.submodule")).toContain("src/pkg/__init__.py");
    expect(hint("import outside")).toBeUndefined();
    expect(hint("import missing")).toBeUndefined();
    expect(hint("from .calc import add")).toBeUndefined();
    expect(hint("import calc\n3: sys.path.insert(0, 'src')")).toBeUndefined();
    expect(hint("import calc", "src/calc.py")).toBeUndefined();
    writeFileSync(join(root, "calc.py"), "");
    expect(hint("import calc")).toBeUndefined();
  } finally {
    rmSync(parent, { recursive: true, force: true });
  }
});
