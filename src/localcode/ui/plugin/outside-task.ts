/**
 * A task another app sends (`localcode mcp serve`, tool localcode_task) while LocalCode is open runs as a chat in
 * this window: the person sees it work, answers its permission questions and can stop it. It used to run in a
 * process of its own, which the window knew nothing about.
 */
import { realpathSync } from "node:fs";

type Message = { type: string; content?: { type: string; text?: string }[]; error?: { type?: string; message?: string }; outcome?: string };
export type TaskContext = {
  readonly client: {
    readonly session: {
      create(input: { location: { directory: string }; model?: { id: string; providerID: string; variant?: string } }): Promise<{ id: string }>;
      interrupt(input: { sessionID: string }): Promise<unknown>;
      prompt(input: { sessionID: string; text: string; delivery: "steer" }): Promise<unknown>;
    };
    readonly experimental: { readonly session: { wait(input: { sessionID: string }): Promise<unknown> } };
    readonly message: { list(input: { sessionID: string; limit: number; order: "desc" }): Promise<{ data: readonly Message[] }> };
  };
  readonly data: { readonly session: { status(sessionID: string): "idle" | "running" } };
  readonly ui: {
    readonly router: { current(): { type?: string; sessionID?: string }; navigate(to: { type: "session"; sessionID: string }): void };
    readonly toast: { show(options: { title?: string; message: string; variant?: "info"; duration?: number }): void };
    readonly model: { current(): { providerID?: string; modelID: string; variant?: string } | undefined };
  };
};

/** Show the task's chat, unless a reply is running in the chat on screen: then say where it is. */
function show(context: TaskContext, sessionID: string) {
  const here = context.ui.router.current()?.sessionID;
  if (here && context.data.session.status(here) === "running") {
    context.ui.toast.show({ variant: "info", title: "Task from another app", message: "It runs in a new chat. Open it with /resume.", duration: 10_000 });
    return;
  }
  context.ui.router.navigate({ type: "session", sessionID });
}

/** The answer of a finished chat, or an error when it was stopped or failed. Messages are newest first. */
export function taskAnswer(messages: readonly Message[]): string {
  const idle = messages.find((m) => m.type === "idle");
  if (idle?.outcome === "interrupted") throw new Error("The task was stopped in LocalCode.");
  if (idle?.error?.message) throw new Error(`The task failed: ${idle.error.message}`);
  for (const m of messages) {
    if (m.type === "user") break;
    // Esc on a permission question ends the step, not the execution, which still reports success.
    if (m.error) throw new Error(m.error.type === "aborted" ? "The task was stopped in LocalCode." : `The task failed: ${m.error.message ?? m.error.type}`);
    const text = (m.content ?? []).filter((p) => p.type === "text").map((p) => p.text ?? "").join("\n").trim();
    if (text) return text;
  }
  return "(the agent finished without a written answer)";
}

/** Run `task` in `folder` in this window and wait for its answer. `settle`: LocalCode's own
 *  follow-ups start a moment after a reply ends. `wanted`: whether the app that asked still waits; when not, the chat stops. */
export async function runOutsideTask(context: TaskContext, folder: string, task: string, settle = 3_000, wanted: () => Promise<boolean> = async () => true, every = 2_000,
    loaded: () => Promise<string | undefined> = async () => undefined): Promise<string> {
  // The service knows what is loaded; right after a switch this window's own selection can still be the model before.
  const shown = context.ui.model.current();
  const current = await loaded().catch(() => undefined);
  const model = current && shown?.modelID !== current ? { modelID: current, providerID: "localcode", variant: undefined } : shown;
  const session = await context.client.session.create({
    location: { directory: realpathSync(folder) },
    ...(model ? { model: { id: model.modelID, providerID: model.providerID ?? "localcode", ...(model.variant ? { variant: model.variant } : {}) } } : {}),
  });
  const sessionID = session.id;
  show(context, sessionID);
  await context.client.session.prompt({ sessionID, text: task, delivery: "steer" });
  let checking = false;
  const watch = setInterval(async () => {
    if (checking) return;
    checking = true;
    if (!(await wanted().catch(() => true))) { clearInterval(watch); await context.client.session.interrupt({ sessionID }).catch(() => {}); }
    checking = false;
  }, every);
  try {
    do {
      await context.client.experimental.session.wait({ sessionID });
      await new Promise((resolve) => setTimeout(resolve, settle));
    } while (context.data.session.status(sessionID) === "running");
  } finally { clearInterval(watch); }
  return taskAnswer((await context.client.message.list({ sessionID, limit: 50, order: "desc" })).data);
}
