import { afterEach, expect, test } from "bun:test";
import { showLoadFailure } from "../../src/localcode/ui/plugin/tui";

const before = process.env.LOCALCODE_CONTROL_URL;
afterEach(() => { if (before === undefined) delete process.env.LOCALCODE_CONTROL_URL; else process.env.LOCALCODE_CONTROL_URL = before; });

async function shown(status: unknown) {
  const server = Bun.serve({ port: 0, fetch: () => Response.json(status) });
  process.env.LOCALCODE_CONTROL_URL = `http://127.0.0.1:${server.port}`;
  const toasts: any[] = [];
  await showLoadFailure({ ui: { toast: { show: (t: any) => toasts.push(t) } } } as any);
  server.stop(true);
  return toasts;
}

test("a window that opened because its model did not load says why", async () => {
  const toasts = await shown({ state: "error", current: null, detail: "Not enough memory." });
  expect(toasts).toHaveLength(1);
  expect(toasts[0]).toMatchObject({ variant: "error", message: "Not enough memory." });
});

test("nothing is said when a model is loaded or none was asked for", async () => {
  expect(await shown({ state: "ready", current: "m" })).toHaveLength(0);
  expect(await shown({ state: "idle", current: null, detail: "" })).toHaveLength(0);
});
