/**
 * A task another app sends (`localcode mcp serve`, tool localcode_task) while LocalCode is open runs as a chat in
 * this window: the person sees it work, answers its permission questions and can stop it. It used to run in a
 * process of its own, which the window knew nothing about.
 */
import { realpathSync } from "node:fs";

type Tool = { type: string; name?: string; text?: string; state?: { status?: string; input?: any; error?: { message?: string } | string; metadata?: any }; time?: { completed?: number } };
type Message = { type: string; content?: Tool[]; error?: { type?: string; message?: string }; outcome?: string; tokens?: { input?: number; cache?: { read?: number } } };
/** What the app that sent the task gets back: the words, and the facts LocalCode has about the work. */
export type TaskResult = { ok: boolean; message: string; task?: string; details?: string };
export type TaskContext = {
  readonly client: {
    readonly session: {
      create(input: { location: { directory: string }; model?: { id: string; providerID: string; variant?: string } }): Promise<{ id: string }>;
      interrupt(input: { sessionID: string }): Promise<unknown>;
      prompt(input: { sessionID: string; text: string; delivery: "steer" }): Promise<unknown>;
    };
    readonly experimental: { readonly session: { wait(input: { sessionID: string }): Promise<unknown> } };
    readonly permission?: { list(input: { sessionID: string }): Promise<readonly unknown[] | { data: readonly unknown[] }> };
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

// The UI's own text for a chat that is full, and what fits a task instead (packages/util/src/localcode-context-full.ts).
const CHAT_FULL = "This chat no longer fits the model's context. Run /compact to summarize it and go on, or start a new chat with /new.";
const TASK_FULL = "The task no longer fits the model's context. Give a smaller task or, if automatic summaries are off, turn them on with /compact auto in LocalCode.";
const reason = (message: string | undefined) => message === CHAT_FULL ? TASK_FULL : message;

/** The answer of a finished chat, or an error when it was stopped or failed. Messages are newest first. */
export function taskAnswer(messages: readonly Message[]): string {
  const idle = messages.find((m) => m.type === "idle");
  if (idle?.outcome === "interrupted") throw new Error("The task was stopped in LocalCode.");
  if (idle?.error?.message) throw new Error(`The task failed: ${reason(idle.error.message)}`);
  for (const m of messages) {
    if (m.type === "user") break;
    // Esc on a permission question ends the step, not the execution, which still reports success.
    if (m.error) throw new Error(m.error.type === "aborted" ? "The task was stopped in LocalCode." : `The task failed: ${reason(m.error.message) ?? m.error.type}`);
    const text = (m.content ?? []).filter((p) => p.type === "text").map((p) => p.text ?? "").join("\n").trim();
    if (text) return text;
  }
  return "(the agent finished without a written answer)";
}

/** The task's own messages, oldest first: everything after the last thing that was asked. Messages come newest first. */
const ofTask = (messages: readonly Message[]) => { const end = messages.findIndex((m) => m.type === "user"); return messages.slice(0, end < 0 ? undefined : end).toReversed(); };
const toolsOf = (messages: readonly Message[]) => ofTask(messages).flatMap((m) => (m.content ?? []).filter((p) => p.type === "tool"));
const failure = (tool: Tool) => typeof tool.state?.error === "string" ? tool.state.error : tool.state?.error?.message ?? "";
const firstLine = (text: unknown) => String(text ?? "").split("\n")[0];

/** What the work did, from what the tools recorded: nothing here is the model's own account. */
export function taskDetails(messages: readonly Message[]): string {
  const tools = toolsOf(messages), done = tools.filter((t) => t.state?.status === "completed");
  const unique = (values: unknown[]) => [...new Set(values.filter((v): v is string => typeof v === "string" && v !== ""))];
  const files = unique(done.flatMap((t) => Array.isArray(t.state?.metadata?.files) ? t.state!.metadata.files.map((f: any) => f?.file ?? f?.path) : ["write", "edit"].includes(t.name ?? "") ? [t.state?.input?.path] : []));
  const commands = tools.filter((t) => t.name === "shell").map((t) => `${firstLine(t.state?.input?.command)}${t.state?.metadata?.exit ? ` (exit ${t.state.metadata.exit})` : ""}`);
  const pages = unique(done.filter((t) => t.name === "webfetch").map((t) => t.state?.input?.url));
  const errors = tools.filter((t) => t.state?.status === "error").map((t) => `${t.name}: ${firstLine(failure(t))}`);
  const list = (title: string, items: string[]) => items.length ? `${title}:\n${items.map((item) => `- ${item}`).join("\n")}` : "";
  return [list("Files changed", files), list("Commands run", commands), list("Pages opened", pages), list("Failed steps", errors)].filter(Boolean).join("\n");
}

/** What the task wrote before it ended without an answer. */
const partial = (messages: readonly Message[]) => ofTask(messages).flatMap((m) => (m.content ?? []).filter((p) => p.type === "text").map((p) => p.text?.trim() ?? "")).filter(Boolean).join("\n\n");

/** One line on what is happening now. */
export async function taskProgress(context: TaskContext, sessionID: string): Promise<{ text: string; tokens: number }> {
  const asked = await context.client.permission?.list({ sessionID }).catch(() => []) ?? [];
  const messages = (await context.client.message.list({ sessionID, limit: 50, order: "desc" })).data;
  const tools = toolsOf(messages), last = tools.at(-1), input = last?.state?.input ?? {};
  const used = messages.find((m) => m.tokens)?.tokens;
  const doing = ("data" in asked ? asked.data : asked).length ? "waiting for your approval in LocalCode"
    : last && !["completed", "error"].includes(last.state?.status ?? "") ? `${last.name} ${firstLine(input.query ?? input.url ?? input.command ?? input.path ?? input.pattern)}`.trim()
    : "thinking";
  return { text: `${tools.length ? `step ${tools.length}: ` : ""}${doing}`, tokens: (used?.input ?? 0) + (used?.cache?.read ?? 0) };
}

/**
 * Run a task in this window and wait for its answer: a new chat in `folder`, or the chat `resume` to go on with.
 * `settle`: LocalCode's own follow-ups start a moment after a reply ends. `waiting` is told what is happening and says
 * whether the app that asked still waits; when not, the chat stops. `loaded`: the model the service has loaded.
 */
export async function runOutsideTask(context: TaskContext, request: { folder: string; task: string; resume?: string }, options: {
  settle?: number; every?: number; waiting?: (progress: { text: string; tokens: number } | undefined) => Promise<boolean>; loaded?: () => Promise<string | undefined>;
} = {}): Promise<TaskResult> {
  const { settle = 3_000, every = 2_000, waiting = async () => true, loaded = async () => undefined } = options;
  let sessionID = request.resume;
  if (!sessionID) {
    // The service knows what is loaded; right after a switch this window's own selection can still be the model before.
    const shown = context.ui.model.current();
    const current = await loaded().catch(() => undefined);
    const model = current && shown?.modelID !== current ? { modelID: current, providerID: "localcode", variant: undefined } : shown;
    sessionID = (await context.client.session.create({
      location: { directory: realpathSync(request.folder) },
      // A question goes back as the answer: the app that sent the task is the one that can reply, with `continue`.
      permissions: [{ action: "question", resource: "*", effect: "deny" }],
      ...(model ? { model: { id: model.modelID, providerID: model.providerID ?? "localcode", ...(model.variant ? { variant: model.variant } : {}) } } : {}),
    })).id;
  } else if (context.data.session.status(sessionID) === "running") return { ok: false, message: "That task is still running.", task: sessionID };
  const task = sessionID;
  show(context, task);
  try { await context.client.session.prompt({ sessionID: task, text: request.task, delivery: "steer" }); }
  catch (error) { if (!request.resume) throw error; return { ok: false, message: `Could not go on with task ${task}: ${error instanceof Error ? error.message : error}` }; }
  let checking = false;
  const watch = setInterval(async () => {
    if (checking) return;
    checking = true;
    const progress = await taskProgress(context, task).catch(() => undefined);
    if (!(await waiting(progress).catch(() => true))) { clearInterval(watch); await context.client.session.interrupt({ sessionID: task }).catch(() => {}); }
    checking = false;
  }, every);
  try {
    do {
      await context.client.experimental.session.wait({ sessionID: task });
      await new Promise((resolve) => setTimeout(resolve, settle));
    } while (context.data.session.status(task) === "running");
  } finally { clearInterval(watch); }
  const messages: Message[] = [];
  for (let limit = 200; ; limit *= 2) {   // the whole task, however long it was
    const page = (await context.client.message.list({ sessionID: task, limit, order: "desc" })).data;
    messages.splice(0, messages.length, ...page);
    if (page.length < limit || page.some((m) => m.type === "user")) break;
  }
  const details = taskDetails(messages);
  try { return { ok: true, message: taskAnswer(messages), task, details }; }
  catch (error) {
    const found = partial(messages);
    return { ok: false, message: `${error instanceof Error ? error.message : error}${found ? `\n\nWhat it wrote before that:\n${found}` : ""}`, task, details };
  }
}
