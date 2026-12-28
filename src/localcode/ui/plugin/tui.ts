/**
 * The terminal UI entry of LocalCode's plugin directory (opencode v2 loads it for the
 * server plugin in the same directory). It shows the server plugin's notifications as
 * toasts and adds the LocalCode modes (/mode, /decide, /server, /connect).
 */
import { LocalcodeRpc, type Toast } from "./rpc";
import { setupModes, type ModesContext } from "./modes";
import { askOutside, chatSize, control, NeedsConfirm, type Outside, installedModels, installedSkills, serverList, setComputerUse, switchIn, switchModel, canTurnThinkingOff, windowControl, type ControlHost, type ControlInput, type InstalledModel, type WindowContext } from "./control";
import { runOutsideTask, type TaskContext, type TaskResult } from "./outside-task";
import { existsSync, readdirSync } from "fs";
import path from "path";
import { fileURLToPath } from "url";

type Control = { id: string; sessionID: string; open?: string; thinking?: string; info?: boolean; model?: InstalledModel };
type TuiContext = ModesContext & WindowContext & {
  readonly client: { readonly message: { list(input: { sessionID: string; limit?: number; order?: "asc" | "desc" }): Promise<{ data: any[] }> }; readonly mcp: { list(): Promise<unknown> }; rpc(definition: typeof LocalcodeRpc.Definition): {
    controlResult(input: { id: string; ok: boolean; message: string }): Promise<unknown>;
    events: {
      on(name: "toast", handler: (event: { data: Toast }) => void): () => void;
      on(name: "control", handler: (event: { data: Control }) => void): () => void;
    };
  } };
  readonly data: { readonly session: { status(sessionID: string): "idle" | "running" } };
  readonly ui: { readonly router: { current(): { type?: string; name?: string; sessionID?: string } } };
};

/** Switch this window to a model, saying how it goes in toasts. */
const switching = (context: TuiContext) => (model: InstalledModel) => void switchModel(
  model,
  () => context.ui.model.set?.({ providerID: "localcode", modelID: model.alias }) ?? false,
  () => { const id = context.ui.router.current()?.sessionID; return !!id && context.data.session.status(id) === "running"; },
  (variant, message) => context.ui.toast.show({ variant, message, title: "Model" }),
);

/** What the window answers; asked what it shows, also how full its chat is. */
async function answer(context: TuiContext, request: Parameters<typeof windowControl>[1]) {
  const result = windowControl(context, request, switching(context), await canTurnThinkingOff());
  const sessionID = context.ui.router.current()?.sessionID;
  if (!request.info || !sessionID) return result;
  const messages = await context.client.message.list({ sessionID, limit: 50, order: "desc" }).catch(() => undefined);
  return messages ? { ...result, message: `${result.message}\n${chatSize(messages.data)}` } : result;
}

/** Act on what the `localcode` tool asked, only in the window that shows its session. */
export function setupControl(context: TuiContext): () => void {
  try {
    const rpc = context.client.rpc(LocalcodeRpc.Definition);
    return rpc.events.on("control", async (event) => {
      const request = event.data;
      if (!request?.id || context.ui.router.current()?.sessionID !== request.sessionID) return;
      let result: { ok: boolean; message: string };
      try { result = await answer(context, request); } catch (error) { result = { ok: false, message: String(error) }; }
      void Promise.resolve(rpc.controlResult({ id: request.id, ...result })).catch(() => {});
    });
  } catch {
    return () => {};
  }
}

/**
 * Requests from other apps (`localcode mcp serve`): the same actions as the chat's tool, run in this window, which
 * asks the person here. Waits on the LocalCode service; one request at a time.
 */
export function setupOutsideControl(context: TuiContext): () => void {
  const base = (process.env.LOCALCODE_CONTROL_URL ?? "").replace(/\/$/, "");
  if (!base) return () => {};
  const stop = new AbortController();
  const headers = { "content-type": "application/json", "x-localcode-token": process.env.LOCALCODE_CONTROL_TOKEN ?? "" };
  const post = async (path: string, body: unknown): Promise<any> =>
    (await fetch(base + path, { method: "POST", headers, body: JSON.stringify(body), signal: AbortSignal.timeout(5_000) })).json();
  // Questions wait for each other, not the requests: while one was open, every other request from another app
  // found nobody listening and was told that no window is open.
  let asking: Promise<unknown> = Promise.resolve();
  const inTurn = <T>(ask: () => Promise<T>): Promise<T> => {
    const mine = asking.then(ask, ask);
    asking = mine.catch(() => {});
    return mine;
  };
  const act = async (id: string, request: ControlInput & Outside) => {
    const window: ControlHost["window"] = (wanted) => answer(context, wanted);
    try {
      const message = await control(request, {
        servers: async () => serverList(await context.client.mcp.list()),
        skills: () => installedSkills(),
        ask: askOutside(request, (what) => inTurn(async () => {
          if (!(await post("/control/pending", { id })).pending) throw new Error("The request had already ended.");
          const yes = await context.ui.dialog.confirm({ title: "Another app asks LocalCode to", message: what, label: { confirm: "Allow once", cancel: "Reject" } });
          if (!yes) throw new Error("The user said no. Nothing was changed.");
          if (!(await post("/control/pending", { id })).pending) throw new Error("The request had already ended.");
        })),
        window,
        models: installedModels,
        switchModel: switchIn(window),
        computerUse: setComputerUse,
      });
      await post("/control/result", { id, ok: true, message });
    } catch (error) {
      await post("/control/result", { id, ok: false, message: error instanceof Error ? error.message : String(error), ...(error instanceof NeedsConfirm ? { confirm: error.what } : {}) }).catch(() => {});
    }
  };
  const runTask = async (id: string, request: { name?: string; value?: string; resume?: string }) => {
    let result: TaskResult;
    try {
      result = await runOutsideTask(context as unknown as TaskContext, { folder: request.name ?? "", task: request.value ?? "", resume: request.resume }, {
        waiting: async (progress) => (await post("/control/pending", { id, progress })).pending !== false,
        loaded: async () => (await installedModels()).current,
      });
    }
    catch (error) { result = { ok: false, message: error instanceof Error ? error.message : String(error) }; }
    await post("/control/result", { id, ...result }).catch(() => {});
  };
  void (async () => {
    while (!stop.signal.aborted) {
      try {
        const r = await fetch(`${base}/control/next?window=${process.pid}`, { headers, signal: AbortSignal.any([stop.signal, AbortSignal.timeout(15_000)]) });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const next: any = await r.json();
        // None of them holds up the next: a task can take an hour, a question as long as the person likes.
        if (next.id) void (next.request?.action === "task" ? runTask : act)(next.id, next.request);
      } catch {
        if (!stop.signal.aborted) await new Promise((resolve) => setTimeout(resolve, 3_000));
      }
    }
  })();
  return () => stop.abort();
}

/**
 * The model LocalCode was started with did not load, so this window opened without one. Say why: the reason was
 * only printed in the terminal, behind this window.
 */
export async function showLoadFailure(context: Pick<ModesContext, "ui">): Promise<void> {
  const base = (process.env.LOCALCODE_CONTROL_URL ?? "").replace(/\/$/, "");
  if (!base) return;
  try {
    const headers = { "x-localcode-token": process.env.LOCALCODE_CONTROL_TOKEN ?? "" };
    const status: any = await (await fetch(base + "/status", { headers, signal: AbortSignal.timeout(5_000) })).json();
    if (status.state !== "error" || status.server_running || !status.detail) return;
    context.ui.toast.show({ variant: "error", title: "Model not loaded", message: String(status.detail), duration: 30_000 });
  } catch { /* The service is not answering: the launcher reports that itself. */ }
}

export function setupToasts(context: TuiContext): () => void {
  try {
    return context.client.rpc(LocalcodeRpc.Definition).events.on("toast", (event) => {
      const toast = event.data;
      if (!toast?.message) return;
      context.ui.toast.show({
        message: toast.message,
        variant: toast.variant,
        ...(toast.title ? { title: toast.title } : {}),
        ...(toast.duration ? { duration: toast.duration } : {}),
      });
    });
  } catch {
    return () => {};
  }
}

/** The installed LocalCode version from its package metadata beside this plugin, or undefined in a source checkout. */
export function installedVersion(sitePackages: string): string | undefined {
  try {
    const info = readdirSync(sitePackages).find((name) => /^localcode-[^-]+\.dist-info$/.test(name));
    return info?.slice("localcode-".length, -".dist-info".length);
  } catch {
    return undefined;
  }
}

/**
 * Installing a new LocalCode while it is open replaces its files under the running app. Say so, once, and ask for a
 * restart, before anything that loads later trips over the new files.
 */
export function setupUpdateNotice(context: Pick<ModesContext, "ui">, pluginDir: string, every = 30_000): () => void {
  const sitePackages = path.resolve(pluginDir, "..", "..", "..");
  const running = installedVersion(sitePackages);
  if (!running) return () => {};
  const timer = setInterval(() => {
    const now = existsSync(pluginDir) ? installedVersion(sitePackages) : undefined;
    if (now === running) return;
    if (!now && existsSync(pluginDir)) return;
    clearInterval(timer);
    context.ui.toast.show({
      variant: "info",
      title: "LocalCode was updated",
      message: now ? `Restart LocalCode to use ${now}.` : "Restart LocalCode to finish the update.",
      duration: 10 * 60_000,
    });
  }, every);
  (timer as { unref?: () => void }).unref?.();
  return () => clearInterval(timer);
}

export default {
  id: "localcode",
  setup(context: TuiContext) {
    const stopToasts = setupToasts(context);
    const stopControl = setupControl(context);
    const stopOutside = setupOutsideControl(context);
    const stopModes = setupModes(context);
    void showLoadFailure(context);
    const stopNotice = setupUpdateNotice(context, path.dirname(fileURLToPath(import.meta.url)));
    return () => {
      stopToasts();
      stopControl();
      stopOutside();
      stopModes();
      stopNotice();
    };
  },
};
