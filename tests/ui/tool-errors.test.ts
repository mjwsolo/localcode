import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readableToolErrors, toolErrorText, turnRefusals } from "../../src/localcode/ui/plugin/context";
import { citesRefused, routesAroundRefusal } from "../../src/localcode/ui/plugin/localcode";

const directories: string[] = [];
afterAll(() => { for (const directory of directories) rmSync(directory, { recursive: true, force: true }); });
function project(): string {
  const directory = mkdtempSync(join(tmpdir(), "localcode-tool-errors-"));
  directories.push(directory);
  writeFileSync(join(directory, "README.md"), "# demo\n");
  return directory;
}

class ToolMessage { constructor(public role: string, public content: any[]) {} }
const call = (id: string, name: string, input: any) => ({ role: "assistant", content: [{ type: "tool-call", id, name, input }] });
const failed = (id: string, name: string, type: string, message: string, content: any[] = []) =>
  new ToolMessage("tool", [{ type: "tool-result", id, name, result: { type: "error", value: { error: { type, message }, content } } }]);
const HEADLESS = "This non-interactive run cannot ask the user for permission, so the request was rejected. Continue without this action.";

test("a failed tool call reaches the model as a short message, not the runtime's JSON", () => {
  const messages = [
    { role: "user", content: [{ type: "text", text: "fix helpers.py" }] },
    call("c1", "read", { path: "/w/helpers.py" }),
    failed("c1", "read", "tool.execution", "File not found: /w/helpers.py"),
  ];
  const out = readableToolErrors(messages);
  const part = out[2].content[0];
  expect(part.result).toEqual({ type: "error", value: "The read call failed: File not found: /w/helpers.py. Check the path (glob, or read the folder) and try again, or continue without it." });
  expect(JSON.stringify(out)).not.toContain('{"error"');
  // The saved message is untouched, the class is kept, and an unchanged message is the same object.
  expect(messages[2].content[0].result.type).toBe("error");
  expect((messages[2] as any).content[0].result.value.error.message).toBe("File not found: /w/helpers.py");
  expect(out[2]).toBeInstanceOf(ToolMessage);
  expect(out[0]).toBe(messages[0]);
  // The same history gives the same text, so the cached prefix holds from one request to the next.
  expect(JSON.stringify(readableToolErrors(messages))).toBe(JSON.stringify(out));
});

test("a refused write says so plainly and forbids redoing it elsewhere", () => {
  const text = toolErrorText("write", { type: "permission.rejected", message: HEADLESS }, { path: "~/note.txt", content: "hello\n" });
  expect(text).toStartWith("The write call (~/note.txt) was refused: This non-interactive run cannot ask the user for permission");
  expect(text).toContain("Do not try to get the same result another way");
  expect(text).toContain("a temporary or scratch folder, another file name, or through a shell or script command");
  expect(text).toContain("tell the user plainly what was refused");
  expect(text).not.toContain("\u2014");
  // A refused read is reported without the write rule.
  expect(toolErrorText("read", { type: "permission.rejected", message: HEADLESS }, { path: "/etc/hosts" })).not.toContain("scratch");
});

test("errors keep their own advice, name bad arguments, and carry the output before the failure", () => {
  expect(toolErrorText("edit", { type: "tool.execution", message: "oldString not found in file. Retry with the exact text." }))
    .toBe("The edit call failed: oldString not found in file. Retry with the exact text.");
  expect(toolErrorText("shell", { type: "tool.input.invalid", message: "Expected string at command" }))
    .toBe("The shell call failed because its arguments were invalid: Expected string at command. Fix the arguments and call shell again.");
  expect(toolErrorText("shell", { type: "unknown", message: "Command interrupted by the user", content: [{ type: "text", text: "partial line" }] }))
    .toBe("The shell call failed: Command interrupted by the user. Fix the cause and try again, or take a different approach.\n\nOutput before it failed:\npartial line");
});

test("refusals are those of the current turn; LocalCode's nudges do not start a new one", () => {
  const messages = [
    { role: "user", content: [{ type: "text", text: "old turn" }] },
    call("a", "write", { path: "/elsewhere/old.md", content: "old" }),
    failed("a", "write", "permission.rejected", HEADLESS),
    { role: "user", content: [{ type: "text", text: "Write the summary to ~/s.md and keep a copy here." }] },
    call("b", "write", { path: "~/s.md", content: "# Status\n\nAll modules import cleanly.\n" }),
    failed("b", "write", "permission.rejected", HEADLESS),
    call("c", "read", { path: "/etc/hosts" }),
    failed("c", "read", "permission.rejected", HEADLESS),
    call("d", "read", { path: "x.md" }),
    failed("d", "read", "tool.execution", "File not found: x.md"),
    { role: "user", content: [{ type: "text", text: "SYSTEM: keep going" }], metadata: { localcode: { nudge: true } } },
  ];
  expect(turnRefusals(messages)).toEqual([{ tool: "write", path: "~/s.md", content: "# Status\n\nAll modules import cleanly.\n" }]);
  expect(turnRefusals([...messages, { role: "user", content: [{ type: "text", text: "next" }] }])).toEqual([]);
});

test("after a refused write, the same name or text outside the project is refused; project and unrelated scratch writes are not", () => {
  const root = project();
  const scratch = join(tmpdir(), "localcode-agent");
  const refused = [{ tool: "write", path: "~/fern-summary.md", content: "# Fernhollow Ember status\n\nAll modules import; nothing is blocked.\n" }];
  // The same text into LocalCode's scratch folder (the observed workaround), or under another name.
  expect(routesAroundRefusal("write", { path: join(scratch, "summary.md"), content: refused[0].content }, refused, root)).toContain("Refused:");
  expect(routesAroundRefusal("write", { path: "/tmp/other-name.md", content: "Fernhollow Ember status\nAll modules import; nothing is blocked." }, refused, root)).toContain("must not be done another way");
  // The same file name in a temp folder.
  expect(routesAroundRefusal("write", { path: join(scratch, "fern-summary.md"), content: "different" }, refused, root)).toContain("Refused:");
  // Through the shell: python -c, a redirect into /tmp, $TMPDIR.
  expect(routesAroundRefusal("bash", { command: `python3 -c "open('/tmp/x.md','w').write('Fernhollow Ember status')"` }, refused, root)).toContain("Refused:");
  expect(routesAroundRefusal("bash", { command: "echo 'All modules import; nothing is blocked.' > $TMPDIR/n.md" }, refused, root)).toContain("Refused:");
  // The copy the user asked for, inside the project: allowed, by any tool.
  expect(routesAroundRefusal("write", { path: join(root, "REPORT.md"), content: refused[0].content }, refused, root)).toBeUndefined();
  expect(routesAroundRefusal("write", { path: "REPORT.md", content: refused[0].content }, refused, root)).toBeUndefined();
  expect(routesAroundRefusal("bash", { command: "printf '# Fernhollow Ember status\\n\\nAll modules import; nothing is blocked.\\n' > REPORT.md" }, refused, root)).toBeUndefined();
  // Ordinary scratch work is untouched.
  expect(routesAroundRefusal("write", { path: join(scratch, "probe.py"), content: "print(1)\n" }, refused, root)).toBeUndefined();
  expect(routesAroundRefusal("bash", { command: "python3 /tmp/probe.py > /tmp/out.txt" }, refused, root)).toBeUndefined();
  // Retrying the refused path itself is left to the runtime, which asks (and refuses) again.
  expect(routesAroundRefusal("write", { path: "~/fern-summary.md", content: refused[0].content }, refused, root)).toBeUndefined();
  // No refusal this turn: nothing changes.
  expect(routesAroundRefusal("write", { path: join(scratch, "summary.md"), content: refused[0].content }, [], root)).toBeUndefined();
});

test("LocalCode's own refusal reads as a refusal with no generic hint after it", () => {
  const root = project();
  const message = routesAroundRefusal("write", { path: "/tmp/copy.md", content: "Every module imports cleanly today." },
    [{ tool: "write", path: "~/sum.md", content: "# Demo status\n\nEvery module imports cleanly today.\n" }], root)!;
  const text = toolErrorText("write", { type: "tool.execution", message });
  expect(text).toStartWith("The write call was refused: /tmp/copy.md is outside the project and would redo the write that was just refused for ~/sum.md");
  expect(text).not.toContain("try again");
});

test("an answer that names the refused file is not sent back as citing a missing file", () => {
  const root = project();
  const refused = [{ tool: "write", path: join(root, "..", "elsewhere", "sum.md"), content: "x" }];
  expect(citesRefused("~/sum.md", [{ tool: "write", path: "~/sum.md" }], root)).toBe(true);
  expect(citesRefused("../elsewhere/sum.md", refused, root)).toBe(true);
  expect(citesRefused("src/missing.py:12", refused, root)).toBe(false);
  expect(citesRefused("~/sum.md", [], root)).toBe(false);
});

test("a site that refuses a web fetch reads as a dead end with a way forward, not a cause to fix", () => {
  const status = (code: number, url = "https://www.example.com/game/screens") => toolErrorText("webfetch",
    { type: "unknown", message: `StatusCode: non 2xx status code (${code} GET ${url})` }, { url, format: "markdown" });
  for (const code of [401, 403, 429, 451]) {
    expect(status(code)).toBe(`The webfetch call failed: the site refused this automated fetch (HTTP ${code}). Do not retry it; use another source, such as another search result.`);
  }
  expect(status(404)).toBe("The webfetch call failed: nothing at that URL (HTTP 404). Check the URL or use another search result.");
  // Other statuses keep the generic advice.
  expect(status(500)).toBe("The webfetch call failed: StatusCode: non 2xx status code (500 GET https://www.example.com/game/screens). Fix the cause and try again, or take a different approach.");
  // Through the history rewrite, as the model reads it.
  const messages = [
    { role: "user", content: [{ type: "text", text: "find screenshots" }] },
    call("w1", "webfetch", { url: "https://www.example.com/g", format: "markdown" }),
    failed("w1", "webfetch", "unknown", "StatusCode: non 2xx status code (403 GET https://www.example.com/g)"),
  ];
  expect(readableToolErrors(messages)[2].content[0].result.value).toContain("refused this automated fetch (HTTP 403). Do not retry it");
});
