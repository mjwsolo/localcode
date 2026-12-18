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
