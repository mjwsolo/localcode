import { afterEach, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setupOutsideControl, showLoadFailure } from "../../src/localcode/ui/plugin/tui";

const before = { ...process.env };
afterEach(() => { for (const k of ["LOCALCODE_CONTROL_URL", "OPENCODE_CONFIG_DIR"]) if (before[k] === undefined) delete process.env[k]; else process.env[k] = before[k]; });

/** The LocalCode service as the window sees it: requests from other apps, handed out one at a time. */
function service(requests: any[]) {
  const answers: Record<string, any> = {};
  const windows = new Set<string | null>();
  const ended = new Set<string>();
  const server = Bun.serve({ port: 0, async fetch(req) {
    const url = new URL(req.url);
    if (url.pathname === "/control/next") { windows.add(url.searchParams.get("window")); const next = requests.shift(); if (!next) await Bun.sleep(50); return Response.json(next ?? {}); }
    if (url.pathname === "/control/models") return Response.json({ current: null, models: [] });
    if (url.pathname === "/status") return Response.json({ state: "idle" });
    const body: any = await req.json().catch(() => ({}));
    if (url.pathname === "/control/pending") return Response.json({ pending: !ended.has(body.id) });
    if (url.pathname === "/control/result") answers[body.id] = body;
    return Response.json({ ok: true });
  } });
  process.env.LOCALCODE_CONTROL_URL = `http://127.0.0.1:${server.port}`;
  return { answers, windows, ended, stop: () => server.stop(true) };
}
const until = async (ready: () => boolean) => { for (let i = 0; i < 200 && !ready(); i++) await Bun.sleep(20); expect(ready()).toBe(true); };

test("an open question does not hold up other apps, and questions come one at a time", async () => {
  const dir = mkdtempSync(join(tmpdir(), "outside-"));
  process.env.OPENCODE_CONFIG_DIR = dir;
  const s = service([
    { id: "a", request: { action: "permissions", name: "auto" } },
    { id: "b", request: { action: "mcp_add", name: "mail", value: "mail-server" } },
    { id: "gone", request: { action: "mcp_add", name: "old", value: "old-server" } },
    { id: "c", request: { action: "status" } },
  ]);
  s.ended.add("gone");   // its app stopped waiting while other questions were open
  const asked: { message: string; answer: (yes: boolean) => void }[] = [];
  const stop = setupOutsideControl({
    client: { mcp: { list: async () => ({ data: [] }) } },
    keymap: { commands: () => [], dispatch: () => {} },
    data: { session: { status: () => "idle" } },
    ui: { router: { current: () => ({ type: "home" }) }, toast: { show: () => {} }, model: { current: () => undefined, variant: { list: () => [], set: () => true } },
      dialog: { confirm: ({ message }: any) => new Promise<boolean>((answer) => asked.push({ message, answer })) } },
  } as any);
  try {
    await until(() => "c" in s.answers);
    expect(s.answers.c.ok).toBe(true);
    expect(asked).toHaveLength(1);
    expect(Object.keys(s.answers)).toEqual(["c"]);
    asked[0].answer(false);
    await until(() => asked.length === 2);
    expect(s.answers.a.message).toContain("said no");
    expect(asked[1].message).toContain("mail");
    asked[1].answer(false);
    await until(() => "gone" in s.answers);
    expect(asked).toHaveLength(2);   // nobody is asked for an app that left
    expect([...s.windows]).toEqual([String(process.pid)]);
  } finally { stop(); s.stop(); rmSync(dir, { recursive: true, force: true }); }
});

test("a window says why its model did not load, also when the service still names the last one", async () => {
  const server = Bun.serve({ port: 0, fetch: () => Response.json({ state: "error", current: "old", server_running: false, detail: "Not enough memory." }) });
  process.env.LOCALCODE_CONTROL_URL = `http://127.0.0.1:${server.port}`;
  const toasts: any[] = [];
  await showLoadFailure({ ui: { toast: { show: (t: any) => toasts.push(t) } } } as any);
  server.stop(true);
  expect(toasts.map((t) => t.message)).toEqual(["Not enough memory."]);
});

test("another app's status has the size of the chat on screen", async () => {
  const dir = mkdtempSync(join(tmpdir(), "outside-"));
  process.env.OPENCODE_CONFIG_DIR = dir;
  const s = service([{ id: "a", request: { action: "status" } }]);
  const listed: any[] = [];
  const stop = setupOutsideControl({
    client: {
      mcp: { list: async () => ({ data: [] }) },
      message: { list: async (input: any) => { listed.push(input.sessionID); return { data: [{ type: "assistant", tokens: { input: 7, output: 3 } }] }; } },
    },
    keymap: { commands: () => [], dispatch: () => {} },
    data: { session: { status: () => "idle" } },
    ui: { router: { current: () => ({ type: "session", sessionID: "ses_1" }) }, toast: { show: () => {} }, model: { current: () => undefined, variant: { list: () => [], set: () => true } } },
  } as any);
  try {
    await until(() => "a" in s.answers);
    expect(s.answers.a.message).toContain("uses: 10 tokens");
    expect(listed).toEqual(["ses_1"]);
  } finally { stop(); s.stop(); rmSync(dir, { recursive: true, force: true }); }
});
