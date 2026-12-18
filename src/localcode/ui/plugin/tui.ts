/**
 * The terminal UI entry of LocalCode's plugin directory (opencode v2 loads it for the
 * server plugin in the same directory). It shows the server plugin's notifications as
 * toasts and adds the LocalCode modes (/mode, /decide, /server, /connect).
 */
import { LocalcodeRpc, type Toast } from "./rpc";
import { setupModes, type ModesContext } from "./modes";
import { existsSync, readdirSync } from "fs";
import path from "path";
import { fileURLToPath } from "url";

type TuiContext = ModesContext & {
  readonly client: { rpc(definition: typeof LocalcodeRpc.Definition): { events: { on(name: "toast", handler: (event: { data: Toast }) => void): () => void } } };
};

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
    const stopModes = setupModes(context);
    const stopNotice = setupUpdateNotice(context, path.dirname(fileURLToPath(import.meta.url)));
    return () => {
      stopToasts();
      stopModes();
      stopNotice();
    };
  },
};
