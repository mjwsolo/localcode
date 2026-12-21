import { expect, test } from "bun:test";
import { mkdtempSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CHANGED_HEADER, changedFiles, changedTokens, refresh, renderChanged, toolPath } from "../../src/localcode/ui/plugin/changed";

const dir = () => mkdtempSync(join(tmpdir(), "lc-changed-"));
const touch = (file: string, text: string, secs: number) => { writeFileSync(file, text); utimesSync(file, secs, secs); };

test("only files the session saw are checked, and only an outside edit is reported", () => {
  const d = dir(), a = join(d, "a.py"), b = join(d, "b.py");
  touch(a, "x = 1\n", 1000); touch(b, "y = 1\n", 1000);
  let seen = refresh({}, toolPath({ filePath: "a.py" }, d));
  expect(Object.keys(seen)).toEqual([a]);
  touch(b, "y = 2\n", 2000);                       // never read: not news
  expect(changedFiles(seen)).toEqual([]);
  touch(a, "x = 2\n", 2000);                       // edited outside the chat
  expect(changedFiles(seen)).toEqual([a]);
  seen = refresh(seen);                            // the session's own step takes the new time
  expect(changedFiles(seen)).toEqual([]);
});

test("the note shows current numbered lines, or names a file that does not fit", () => {
  const d = dir(), a = join(d, "server.py");
  writeFileSync(a, "TIMEOUT = 45\n");
  const note = renderChanged([a], d, 1000);
  expect(note.startsWith(CHANGED_HEADER)).toBe(true);
  expect(note).toContain("server.py (current):\n1\tTIMEOUT = 45");
  expect(renderChanged([a], d, 1)).toContain("server.py (too long to show here; read it again");
  expect(renderChanged([], d, 1000)).toBe("");
});

test("a deleted file is dropped, and the budget is a share of the measured context", () => {
  const d = dir();
  expect(refresh({ [join(d, "gone.py")]: 1 })).toEqual({});
  expect(changedTokens(64_000, 128_000)).toBe(4_000);
  expect(changedTokens(undefined, 32_000)).toBe(2_000);
});
