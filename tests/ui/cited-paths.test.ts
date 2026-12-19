import { expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Plugin, { missingCitations } from "../../src/localcode/ui/plugin/localcode";

function project() {
  const dir = mkdtempSync(join(tmpdir(), "cites-"));
  mkdirSync(join(dir, "src"));
  writeFileSync(join(dir, "src", "ports.py"), "a\nb\nc\nd\ne\n");
  return dir;
}

test("citations that are not there are found; real ones, prose and web addresses are not", async () => {
  const dir = project();
  try {
    expect(await missingCitations(dir, "src/ports.py:2-4\nsrc/ports.py")).toEqual([]);
    expect(await missingCitations(dir, "/proc/pid/status:176-190\n.localcode-agent/rules.toml:1-200")).toEqual(["/proc/pid/status", ".localcode-agent/rules.toml"]);
    expect(await missingCitations(dir, "see src/ports.py:40-42")).toEqual(["src/ports.py:40 (the file has 6 lines)"]);
    expect(await missingCitations(dir, "~/.nope-folder/x.toml:3", "/nonexistent-home")).toEqual(["~/.nope-folder/x.toml"]);
    expect(await missingCitations(dir, "At 10:30 we ran v1.2:3, e.g. see https://example.com/a/b.js:12 and ratio 3.5:1")).toEqual([]);
    expect(await missingCitations(dir, "I created src/new_file.py for you")).toEqual(["src/new_file.py"]);
    expect(await missingCitations(dir, "./src:1-1")).toEqual(["./src:1 (a folder, not a file)"]);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test("an answer citing missing files is sent back once per turn; the user's own words are never checked", async () => {
  const directory = project();
  const prompts: any[] = [];
  try {
    const hooks = await (Plugin as any)({ directory, client: { session: { prompt: async (p: any) => { prompts.push(p); } }, tui: { showToast: async () => {} } } });
    const part = (p: any) => hooks.event({ event: { type: "message.part.updated", properties: { part: { sessionID: "s", ...p } } } });
    const idle = () => hooks.event({ event: { type: "session.idle", properties: { sessionID: "s" } } });
    await hooks["chat.message"]({ sessionID: "s", agent: "build" }, { parts: [{ type: "text", text: "Where is the port set?" }] });
    await part({ type: "text", text: "src/ports.py:2-3" }); await idle();
    expect(prompts).toHaveLength(0);
    await hooks["chat.message"]({ sessionID: "s", agent: "build" }, { parts: [{ type: "text", text: "Where is the port set?" }] });
    await part({ type: "text", text: "/proc/pid/status:176-190" }); await idle();
    expect(prompts).toHaveLength(1);
    expect(prompts[0].body.parts[0].text).toContain("/proc/pid/status");
    await part({ type: "text", text: "/proc/pid/status:176-190" }); await idle();
    expect(prompts).toHaveLength(1);
    await hooks["chat.message"]({ sessionID: "s", agent: "build" }, { parts: [{ type: "text", text: "Please create src/brand_new.py" }] });
    await part({ type: "text", text: "Please create src/brand_new.py" }); await idle();
    expect(prompts).toHaveLength(1);
  } finally { rmSync(directory, { recursive: true, force: true }); }
});

test("a big checkout: a file the bounded walk never reached is not reported as made up", async () => {
  // Seen 2026-12-17: an agent built snake-full/ inside a large repo, answered with
  // `src/game.rs` (under snake-full/backend/), and was told the file did not exist.
  const dir = mkdtempSync(join(tmpdir(), "cites-big-"));
  try {
    mkdirSync(join(dir, "snake-full", "backend", "src"), { recursive: true });
    writeFileSync(join(dir, "snake-full", "backend", "src", "game.rs"), "fn main() {}\n");
    mkdirSync(join(dir, "zz-vendor"));
    for (let i = 0; i < 20100; i++) writeFileSync(join(dir, "zz-vendor", `f${i}.c`), "");
    expect(await missingCitations(dir, "Backend: `src/game.rs` holds the engine.")).toEqual([]);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}, 60000);

test("a short file name that fits several files is wrong only when no file fits the line", async () => {
  // Seen 2026-12-19: runtime.py:1339 was right, but another runtime.py with 136 lines was found first.
  const dir = project();
  try {
    for (const [folder, lines] of [["aa", 3], ["zz", 50], ["mm", 5]] as const) {
      mkdirSync(join(dir, folder));
      writeFileSync(join(dir, folder, "runtime.py"), "x\n".repeat(lines));
    }
    expect(await missingCitations(dir, "see runtime.py:40")).toEqual([]);
    writeFileSync(join(dir, "runtime.py"), "x\n"); // one at the top of the project does not hide the others
    expect(await missingCitations(dir, "see runtime.py:40")).toEqual([]);
    expect(await missingCitations(dir, "see runtime.py:400")).toHaveLength(1);
    expect(await missingCitations(dir, "see aa/runtime.py:40")).toEqual(["aa/runtime.py:40 (the file has 4 lines)"]);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test("an answer is never sent back over a location once the model has looked at files in the session", async () => {
  const directory = project();
  const prompts: any[] = [];
  try {
    const hooks = await (Plugin as any)({ directory, client: { session: { prompt: async (p: any) => { prompts.push(p); } }, tui: { showToast: async () => {} } } });
    const part = (p: any) => hooks.event({ event: { type: "message.part.updated", properties: { part: { sessionID: "s", ...p } } } });
    const idle = () => hooks.event({ event: { type: "session.idle", properties: { sessionID: "s" } } });
    const ask = (text: string) => hooks["chat.message"]({ sessionID: "s", agent: "build" }, { parts: [{ type: "text", text }] });
    await ask("Where is the port set?");
    await hooks["tool.execute.before"]({ sessionID: "s", tool: "grep", callID: "c1" }, { args: { pattern: "port" } });
    await hooks["tool.execute.after"]({ sessionID: "s", tool: "grep", callID: "c1", args: { pattern: "port" } }, { title: "", output: "/other/app/runtime.py:1339: port", metadata: {} });
    await part({ type: "text", text: "It is set in runtime.py:1339" }); await idle();
    expect(prompts).toHaveLength(0);
    // A follow-up answered from what it read before, with no tool in this turn.
    await ask("And where is that file?");
    await part({ type: "text", text: "runtime.py:1339, in src/app/runtime.py" }); await idle();
    expect(prompts).toHaveLength(0);
  } finally { rmSync(directory, { recursive: true, force: true }); }
});
