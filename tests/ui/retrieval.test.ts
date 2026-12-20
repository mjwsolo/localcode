import { afterAll, describe, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import LocalcodePlugin from "../../src/localcode/ui/plugin/localcode";
import { EXCERPTS_HEADER, queryTerms, renderExcerpts, retrievalTokens, retrieve, tokens } from "../../src/localcode/ui/plugin/retrieval";

const dirs: string[] = [];
afterAll(() => { for (const dir of dirs) rmSync(dir, { recursive: true, force: true }); });
function project(files: Record<string, string>, git = false): string {
  const dir = mkdtempSync(join(tmpdir(), "retrieval-"));
  dirs.push(dir);
  for (const [name, body] of Object.entries(files)) {
    mkdirSync(dirname(join(dir, name)), { recursive: true });
    writeFileSync(join(dir, name), body);
  }
  if (git) execFileSync("git", ["-C", dir, "init", "-q"]);
  return dir;
}

const filler = (n: number, tag: string) => Array.from({ length: n }, (_, i) => `// ${tag} filler line ${i}`).join("\n");
const PICKER = [
  filler(40, "picker"),
  "export function nameWidth(columns: number, longest: number): number {",
  "  if (columns < 80) return 32;",
  "  return Math.min(longest + 4, columns - 40);",
  "}",
  filler(40, "picker"),
].join("\n");
const FILES = {
  "src/picker.ts": PICKER,
  "src/server.ts": [filler(30, "server"), "export const DEFAULT_PORT = 8471;", filler(30, "server")].join("\n"),
  "README.md": "# demo\n\nA small project.\n",
  "node_modules/dep/index.js": "export function nameWidth() { return 1; }\n",
  "logo.png": "not really a png but binary by name",
};

describe("terms", () => {
  test("identifiers split at camelCase and snake_case, keeping the whole name", async () => {
    expect(tokens("padEnd max_width HTTPServer")).toEqual(["pad", "end", "padend", "max", "width", "max_width", "http", "server", "httpserver"]);
  });
  test("stop words, numbers and one-letter words are not search terms", async () => {
    expect(queryTerms("What is the width on a 100-column terminal? Answer with the integer.")).toEqual(["column", "terminal", "width"]);
  });
});

describe("retrieve", () => {
  for (const git of [false, true]) {
    test(`finds the matching window, skips dependencies and binaries (${git ? "git" : "plain folder"})`, async () => {
      const dir = project(FILES, git);
      const excerpts = await retrieve(dir, "What width does nameWidth give the model name on a narrow terminal with few columns?", 4096);
      expect(excerpts.length).toBeGreaterThan(0);
      expect(excerpts[0].path).toBe("src/picker.ts");
      expect(excerpts[0].lines.join("\n")).toContain("42:   if (columns < 80) return 32;");
      expect(excerpts.some((e) => e.path.includes("node_modules"))).toBe(false);
    });
  }

  test("nothing is returned when the question names nothing in the project", async () => {
    const dir = project(FILES);
    expect(await retrieve(dir, "Thanks, that is all for now.", 4096)).toEqual([]);
    expect(await retrieve(dir, "continue", 4096)).toEqual([]);
  });

  test("overlapping windows of one file are merged into one excerpt", async () => {
    const dir = project(FILES);
    const excerpts = await retrieve(dir, "nameWidth columns longest", 4096);
    const picker = excerpts.filter((e) => e.path === "src/picker.ts");
    expect(picker).toHaveLength(1);
    expect(picker[0].lo).toBeLessThanOrEqual(41);
    expect(picker[0].hi).toBeGreaterThanOrEqual(44);
  });

  test("the excerpts stay within the token allowance", async () => {
    const dir = project(FILES);
    for (const allowance of [40, 80, 200]) {
      const text = renderExcerpts(await retrieve(dir, "nameWidth columns longest terminal", allowance)).replace(/^[^\n]*\n\n/, "");
      expect(Math.ceil(text.length / 4)).toBeLessThanOrEqual(allowance + 8);
    }
    expect(await retrieve(dir, "nameWidth columns", 0)).toEqual([]);
  });

  test("the same question on the same files gives the same bytes", async () => {
    const dir = project(FILES);
    const q = "Which port does the server use by default?";
    expect(renderExcerpts(await retrieve(dir, q, 2048))).toBe(renderExcerpts(await retrieve(dir, q, 2048)));
    expect(renderExcerpts(await retrieve(dir, q, 2048))).toContain("DEFAULT_PORT = 8471");
  });

  test("a name the excerpts use but do not define gets its definition, from a file beside them", async () => {
    for (const git of [false, true]) {
      const dir = project({
        "src/theme.ts": "// Layout.\nexport const HEADER_ROWS = 3;\nexport const FOOTER_ROWS = 4;\n",
        "src/pager.ts": 'import { HEADER_ROWS, FOOTER_ROWS } from "./theme";\n\nexport function pageSize(rows: number): number {\n  return rows - HEADER_ROWS - FOOTER_ROWS;\n}\n',
        "other/theme.ts": "export const UNRELATED_ROWS = 9;\n",
      }, git);
      const excerpts = await retrieve(dir, "What does pageSize(40) return?", 4096);
      expect(excerpts[0].path).toBe("src/pager.ts");
      const theme = excerpts.find((e) => e.path === "src/theme.ts");
      expect(theme?.lines.join("\n")).toContain("FOOTER_ROWS = 4");
      expect(excerpts.some((e) => e.path === "other/theme.ts")).toBe(false);
    }
  });

  test("in a git checkout, a file is found by its rare words among many sharing a common one", async () => {
    const files: Record<string, string> = {};
    // Many files early in path order that share a common word; the one that matters sorts last.
    for (let i = 0; i < 600; i++) files[`aaa/common${i}.ts`] = `export function load${i}() { return "config"; }\n`;
    files["zzz/settings.ts"] = "export const retryLimitConfig = 7; // config\n";
    const dir = project(files, true);
    const excerpts = await retrieve(dir, "What is retryLimitConfig in the config?", 4096);
    expect(excerpts[0].path).toBe("zzz/settings.ts");
  });

  test("the allowance is a share of the measured budget, else of the window", async () => {
    expect(retrievalTokens(20000, 65536)).toBe(1250);
    expect(retrievalTokens(undefined, 32768)).toBe(2048);
    expect(retrievalTokens(undefined, undefined)).toBe(0);
  });
});

/** One plugin process (a headless `run` is one per turn) against a control server reporting `status`. */
async function proc(dir: string, status: Record<string, unknown>) {
  const server = Bun.serve({ port: 0, fetch: () => Response.json(status) });
  const previous = process.env.LOCALCODE_CONTROL_URL;
  process.env.LOCALCODE_CONTROL_URL = `http://127.0.0.1:${server.port}`;
  const client: any = { session: { prompt: async () => ({}), abort: async () => ({}) } };
  const hooks: any = await (LocalcodePlugin as any)({ client, directory: dir });
  return {
    user: async (text: string, sid = "ses_1", nudge = false) => {
      const out = { parts: [{ type: "text", text }] };
      process.env.LOCALCODE_CONTROL_URL = `http://127.0.0.1:${server.port}`;
      await hooks["chat.message"]({ sessionID: sid, nudge }, out);
      return out.parts.slice(1).map((p: any) => p.text as string);
    },
    tool: (tool: string, sid = "ses_1") => hooks["tool.execute.after"]({ tool, args: {}, sessionID: sid }, { output: "ok" }),
    close: () => { server.stop(true); if (previous === undefined) delete process.env.LOCALCODE_CONTROL_URL; else process.env.LOCALCODE_CONTROL_URL = previous; },
  };
}

describe("source that changed since the session's last step", () => {
  const Q = "What does nameWidth return for a terminal narrower than 80 columns?";
  const ready = { state: "ready", ctx: 32768 };
  // The clock has moved on between two steps of a session, as it has between a person's messages.
  const later = () => Bun.sleep(5);
  const edit = async (dir: string, file = "src/picker.ts", from = "return 32", to = "return 48") => {
    await later();
    writeFileSync(join(dir, file), (FILES as Record<string, string>)[file].replace(from, to));
    await later();
  };

  test("an unchanged project adds nothing, however many processes the turns use", async () => {
    const dir = project(FILES);
    await later();
    for (let turn = 0; turn < 4; turn++) {
      const p = await proc(dir, ready);
      expect((await p.user(Q)).join("\n")).not.toContain(EXCERPTS_HEADER);
      p.close();
      await later();
    }
  });

  for (const same of [false, true]) test(`an edit made between turns is shown once (${same ? "same process" : "new process"})`, async () => {
    const dir = project(FILES);
    const first = await proc(dir, ready);
    await first.user(Q);
    await edit(dir);
    const second = same ? first : await proc(dir, ready);
    const added = await second.user(Q);
    expect(added[0]).toContain(EXCERPTS_HEADER);
    expect(added[0]).toContain("if (columns < 80) return 48;");
    expect((await second.user(Q)).join("\n")).not.toContain(EXCERPTS_HEADER);
    first.close();
    if (!same) second.close();
  });

  test("a file moved into place with an old modification time counts as changed", async () => {
    const dir = project(FILES);
    const p = await proc(dir, ready);
    await p.user(Q);
    await edit(dir);
    utimesSync(join(dir, "src/picker.ts"), new Date(2020, 0, 1), new Date(2020, 0, 1));
    expect((await p.user(Q))[0]).toContain("return 48");
    p.close();
  });

  test("the session's own edits, and edits to files the question is not about, add nothing", async () => {
    const dir = project(FILES);
    const p = await proc(dir, ready);
    await p.user(Q);
    await edit(dir);
    await p.tool("edit");
    await later();
    expect((await p.user(Q)).join("\n")).not.toContain(EXCERPTS_HEADER);
    await edit(dir, "src/server.ts", "8471", "9000");
    expect((await p.user(Q)).join("\n")).not.toContain(EXCERPTS_HEADER);
    p.close();
  });

  test("a new session, an unknown context size and LocalCode's own nudges add nothing", async () => {
    const dir = project(FILES);
    const p = await proc(dir, ready);
    await p.user(Q);
    await edit(dir);
    expect((await p.user(Q, "ses_2")).join("\n")).not.toContain(EXCERPTS_HEADER);
    expect((await p.user("SYSTEM: keep going with nameWidth columns", "ses_1", true)).join("\n")).not.toContain(EXCERPTS_HEADER);
    const unknown = await proc(dir, { state: "ready" });
    expect((await unknown.user(Q)).join("\n")).not.toContain(EXCERPTS_HEADER);
    unknown.close();
    p.close();
  });
});
