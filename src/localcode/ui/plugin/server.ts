/**
 * The opencode v2 server entry of LocalCode's plugin directory. It wires the
 * completion-discipline engine (`localcode.ts`) to the runtime:
 *
 *   engine handler                          v2 runtime
 *   ─────────────────────────────────────   ─────────────────────────────────────────────
 *   experimental.chat.system.transform  ->  session.hook("context" | "compaction" | "generate"): event.system
 *   experimental.chat.messages.transform ->  session.hook("context"): event.messages
 *   (v1 runtime) old tool output pruning ->  session.hook("context"): see pruneCandidates
 *   tool.definition                     ->  session.hook("context"): event.tools[name].description
 *   experimental.session.compacting     ->  session.hook("compaction"): appended to the summary request
 *   chat.message                        ->  session.hook("prompt"); added parts ride in the user
 *                                            message's metadata and are added back to that message
 *                                            in every request (constant prefix, survives restarts)
 *   tool.execute.before / after         ->  tool.hook("execute.before" | "execute.after")
 *   event                               ->  event.subscribe(): step ended, execution ended/failed/
 *                                            interrupted, retry scheduled
 *   client.session.prompt (nudge)       ->  session.synthetic (steer delivery, wakes the session)
 *   client.session.abort                ->  session.interrupt
 *   client.tui.showToast                ->  an RPC event the terminal UI entry (`tui.ts`) shows
 *   todowrite (v1 built-in)             ->  a plugin tool with the same name
 */
import { CONTROL_DESCRIPTION, ControlSchema, SLOW_WINDOW, control, installedModels, installedSkills, serverList, setComputerUse, switchIn, type ControlHost, type ControlInput } from "./control";
import { resolve } from "node:path";
import LocalcodePlugin, { emptySuiteHint, pythonImportHint, pythonTestHint } from "./localcode";
import { applyPruned, leanMessages, pruneCandidates, pruneLimits, readableToolErrors, turnRefusals, turnStartIndices, turnStarts } from "./context";
import { LocalcodeRpc } from "./rpc";
import { forgetUserRecord, recordReplies, recordUserText, startsFromCheckpoint, sweepUserRecords, userRecordLimit, withUserRecord } from "./session-state";

// Check only the supplied write body. Never import project code, open the target
// path, or resolve an interpreter from the workspace. A diagnostic is advisory
// because a project may target a different Python version.
const CHECK_PYTHON = `
import sys
try:
    compile(sys.stdin.buffer.read().decode("utf-8"), "<write>", "exec")
except SyntaxError as error:
    print(f"Python {sys.version_info.major}.{sys.version_info.minor} {type(error).__name__} on line {error.lineno}: {error.msg[:180]}")
`;

export async function pythonWriteHint(tool: string, args: any, python = process.env.LOCALCODE_DIAGNOSTIC_PYTHON): Promise<string | undefined> {
  if (tool !== "write" || !python?.startsWith("/")) return;
  const path = args?.path ?? args?.filePath ?? args?.file_path;
  if (typeof path !== "string" || !path.endsWith(".py")) return;
  const body = args.content;
  if (typeof body !== "string" || !body.length || body.length > 256 * 1024) return;
  try {
    const proc = Bun.spawn([python, "-I", "-S", "-B", "-c", CHECK_PYTHON], {
      cwd: "/", env: { LANG: "C" }, stdin: new Blob([body]), stdout: "pipe", stderr: "ignore",
    });
    const timer = setTimeout(() => proc.kill("SIGKILL"), 1500);
    try {
      const [exit, output] = await Promise.all([proc.exited, new Response(proc.stdout).text()]);
      if (exit === 0 && output.trim()) return "LocalCode: " + output.trim() + ". Check the affected block with edit before running tests.";
    } finally {
      clearTimeout(timer);
    }
  } catch { /* A missing interpreter must never turn a successful write into a failure. */ }
}

/** Tool names the engine was written against (opencode v1) for the v2 tools that replaced them. */
const ENGINE_TOOL: Record<string, string> = { shell: "bash", patch: "apply_patch", todoprogress: "todowrite" };
export const engineTool = (name: string) => ENGINE_TOOL[name] ?? name;

/** Key under which turn context (workspace snapshot, change report, open todos) is stored on a user message. */
export const CONTEXT_KEY = "localcode";

export type Todo = { content: string; status: "pending" | "in_progress" | "completed" | "cancelled"; priority?: string; id?: string };

const STATUSES = ["pending", "in_progress", "completed", "cancelled"] as const;

/** Checklist replacements and one-based progress updates. Older lists may also carry IDs and priorities. */
export const TodoInput = {
  type: "object",
  properties: {
    done: { type: "integer", minimum: 1, description: "Number of the item just verified" },
    start: { type: "integer", minimum: 1, description: "Number of the pending item to start" },
    todos: {
      type: "array",
      description: "Full list only for initial planning or changes to tasks. Omit for progress.",
      items: {
        type: "object",
        properties: {
          content: { type: "string", description: "Brief description of the task" },
          status: { type: "string", enum: [...STATUSES] },
        },
        required: ["content", "status"],
      },
    },
  },
} as const;

/** Validate the model's checklist; a malformed call fails with a message the model can act on. */
export function parseTodos(input: unknown, current: readonly Todo[] = []): Todo[] {
  const { done, start } = (input ?? {}) as { done?: number; start?: number };
  if (done !== undefined || start !== undefined) {
    // Some models fill unused array fields with []. It must never clear the plan here.
    const supplied = (input as { todos?: unknown }).todos;
    const updated = current.map(item => ({ ...item }));
    const active = updated.findIndex(t => t.status === "in_progress") + 1;
    // A retry can repeat a committed half-step. Never complete a different task
    // to reconcile an out-of-order update, or reopen completed/cancelled work.
    if (done !== undefined) {
      const status = updated[done - 1]?.status;
      if (!Number.isSafeInteger(done) || !(status === "completed" || status === "in_progress" ||
          (status === "pending" && !active))) {
        throw new Error(active
          ? `Item ${active} is active. Only mark it done after verification.\n${renderChecklist(current)}`
          : `Choose an open item by number.\n${renderChecklist(current)}`);
      }
      updated[done - 1].status = "completed";
    }
    if (start !== undefined) {
      const status = updated[start - 1]?.status;
      if (!Number.isSafeInteger(start) || !(status === "in_progress" ||
          (status === "pending" && !updated.some(t => t.status === "in_progress")))) {
        throw new Error(`No change. Start a pending item when none is active.\n${renderChecklist(current)}`);
      }
      updated[start - 1].status = "in_progress";
    }
    // Accept a redundant list only if it describes exactly this transition.
    if (supplied !== undefined && !(Array.isArray(supplied) && supplied.length === 0)) {
      const echo = parseTodos({ todos: supplied });
      const matches = (t: Todo, expected: Todo) =>
        t.content === expected.content && t.status === expected.status &&
        (t.id === undefined || t.id === expected.id) &&
        (t.priority === undefined || t.priority === expected.priority);
      const positions = [done, start].filter((n): n is number => n !== undefined);
      const full = echo.length === updated.length && echo.every((t, i) => matches(t, updated[i]));
      // A model can echo just the changed items. Never treat this as a replacement.
      const changed = echo.length === positions.length && echo.every((t, i) => matches(t, updated[positions[i] - 1]));
      if (!full && !changed) {
        throw new Error("Conflicting checklist changes. Send either the full list or item numbers alone.");
      }
    }
    return updated;
  }
  const todos = (input as { todos?: unknown } | null)?.todos;
  if (!Array.isArray(todos)) throw new Error("todowrite needs a todos array: [{content, status}]");
  return todos.map((item, index) => {
    const todo = item as Partial<Todo> | null;
    if (!todo || typeof todo.content !== "string" || !todo.content.trim()) throw new Error(`todos[${index}].content must be a non-empty string`);
    if (!STATUSES.includes(todo.status as Todo["status"])) throw new Error(`todos[${index}].status must be one of ${STATUSES.join(", ")}`);
    return {
      content: todo.content,
      status: todo.status as Todo["status"],
      ...(typeof todo.priority === "string" ? { priority: todo.priority } : {}),
      ...(typeof todo.id === "string" ? { id: todo.id } : {}),
    };
  });
}

// Status names are already in the schema. Keep the shared prompt small.
export const TODO_DESCRIPTION = [
  "Plan once for 3+ steps or multiple tasks. Include each deliverable and keep user commands verbatim.",
  "Start one item at a time. Use todoprogress by number after each verified step, alongside independent work.",
  "Keep blocked work in_progress and add a follow-up explaining why.",
].join(" ");

export function renderChecklist(todos: readonly Todo[]): string {
  if (!todos.length) return "The todo list is empty.";
  const mark = (status: string) => status === "completed" ? "[x]" : status === "in_progress" ? "[>]" : status === "cancelled" ? "[-]" : "[ ]";
  return todos.map((todo, i) => `${i + 1}. ${mark(todo.status)} ${todo.content}`).join("\n");
}

// Shorten only the runtime's heading after a successful read. Keep tool
// arguments, recorded paths, permission decisions and the file body intact.
function projectReadHeader(root: string, path: unknown, text: unknown): string | undefined {
  if (typeof path !== "string" || typeof text !== "string" || !path.startsWith("/") || root === "/") return;
  if (/[\r\n]/.test(path) || path.split("/").includes("..")) return;
  // macOS resolves the workspace but tools can still spell /tmp or /var.
  const target = process.platform === "darwin" && /^\/(tmp|var)\//.test(path) && root.startsWith("/private/")
    ? "/private" + path : path;
  const relative = target === root ? "." : target.startsWith(root + "/") ? target.slice(root.length + 1) : "";
  if (!relative || relative.startsWith("/")) return;
  for (const prefix of ["Read file ", "Read directory "]) {
    if (text.startsWith(prefix + path + ", ")) return prefix + relative + text.slice(prefix.length + path.length);
  }
}

/** Text of a tool result the way the engine saw v1 output. */
export function resultText(result: any): string {
  if (!result) return "";
  const content = result.content;
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const text = content.filter((item: any) => item?.type === "text").map((item: any) => item.text).join("\n");
    if (text) return text;
  }
  if (result.output === undefined) return "";
  return typeof result.output === "string" ? result.output : JSON.stringify(result.output);
}

/** Turn context stored on user messages, added back as text parts the model reads with that message. */
export function withTurnContext(messages: any[]): any[] {
  return messages.map((message) => {
    const extra: unknown = message?.metadata?.[CONTEXT_KEY]?.context;
    if (message?.role !== "user" || !Array.isArray(extra) || !extra.length) return message;
    const parts = extra.filter((text): text is string => typeof text === "string")
      .map((text) => ({ type: "text", text, metadata: { localcode: true } }));
    const content = typeof message.content === "string" ? [{ type: "text", text: message.content }] : [...(message.content ?? [])];
    return Object.assign(Object.create(Object.getPrototypeOf(message)), message, { content: [...content, ...parts] });
  });
}

/** Instructions that differ between sessions: the date and the working directory. */
const SESSION_INSTRUCTIONS = new Set(["core/date", "core/environment"]);

/**
 * The runtime's system parts without the per-session instructions, and those instructions' text.
 * Left in the system message, the date and the working directory came before LocalCode's rules and
 * the tool list, so two chats in different folders (or on different days) shared only the first part
 * of the prompt: the server read the rules and every tool schema again for each new chat. They ride
 * on the conversation's first user message instead (see withSessionContext), where they are just as
 * fixed for the session.
 */
export function splitSessionInstructions(system: any[], minimal = false): { system: any[]; session: string } {
  const session: string[] = [];
  const kept = system.flatMap((part) => {
    const items = part?.metadata?.experimental?.instructions;
    if (typeof part !== "object" || !Array.isArray(items) || !items.some((item: any) => SESSION_INSTRUCTIONS.has(item?.key))) return [part];
    const rest = items.filter((item: any) => !SESSION_INSTRUCTIONS.has(item?.key));
    for (const item of items) {
      if (!SESSION_INSTRUCTIONS.has(item?.key) || typeof item.text !== "string") continue;
      // Keep the real path available for questions about location. Give tools
      // the short spelling when both directories are exactly the same.
      const text = minimal && item.key === "core/environment"
        ? item.text.replace(/^  Working directory: (\/[^\r\n]*)\n  Workspace root folder: \1$/m,
          "  Working directory: . (workspace root)\n  Absolute path: $1")
        : item.text;
      session.push(text);
    }
    // Same joining as the runtime's own (Instructions.join).
    const text = rest.map((item: any) => String(item?.text ?? "")).join("\n\n");
    return text ? [{ ...part, text, metadata: { ...part.metadata, experimental: { ...part.metadata.experimental, instructions: rest } } }] : [];
  });
  return { system: kept, session: session.join("\n\n") };
}

/** The per-session instructions as the first part of the conversation's first user message. */
export function withSessionContext(messages: any[], text: string): any[] {
  if (!text) return messages;
  const index = messages.findIndex((message) => message?.role === "user");
  if (index < 0) return messages;
  const message = messages[index];
  const content = typeof message.content === "string" ? [{ type: "text", text: message.content }] : [...(message.content ?? [])];
  const copy = Object.assign(Object.create(Object.getPrototypeOf(message)), message, {
    // Text parts can reach the model joined with nothing between them.
    content: [{ type: "text", text: `${text}\n\n`, metadata: { localcode: "session" } }, ...content],
  });
  return messages.map((item, i) => (i === index ? copy : item));
}

/**
 * The tool list in a fixed order for the session. The runtime sorts tools by name, so tools that
 * arrive later (an MCP server that connects after the first message, computer use switched on)
 * landed among the first ones and changed the prompt from the tool list on. Known tools keep the
 * session's first order; new ones are added at the end; `order` is updated in place.
 */
export function stableTools(tools: Record<string, any>, order: string[]): Record<string, any> {
  const names = Object.keys(tools);
  for (const name of names) if (!order.includes(name)) order.push(name);
  return Object.fromEntries(order.filter((name) => name in tools).map((name) => [name, tools[name]]));
}

/** Apply the engine's system rules to the runtime's system parts: one merged system message. */
export async function transformSystem(hooks: any, agent: string | undefined, system: any[], sessionID?: string): Promise<any[]> {
  const output = { system: system.map((part) => typeof part === "string" ? part : part?.text ?? "") };
  await hooks["experimental.chat.system.transform"]({ agent, sessionID }, output);
  const first = system.find((part) => typeof part === "object" && part) ?? { type: "text" };
  return output.system.map((text: string) => ({ ...first, type: "text", text }));
}

type Ctx = any;

/** First and longest wait before the runtime's event stream is opened again after it fails or ends. */
// What models start a tool call with. One that is a single token in the loaded model can be forbidden.
const CALL_OPENERS = ["<tool_call>", "<|tool_call>", "<|tool_call_start|>", "[TOOL_CALLS]"];

/**
 * The loaded model's own tool-call tokens. tool_choice "none" only stops calls being parsed: after a long run of
 * calls a model writes the next one anyway, and the person saw its raw markup as the final answer (2026-12-19).
 * Empty when the server cannot say; the request then goes out with tool_choice "none" alone.
 */
export async function toolCallTokens(request: Request): Promise<number[]> {
  const headers = new Headers(request.headers);
  headers.delete("content-length");
  const url = request.url.replace(/\/(?:v1\/)?chat\/completions.*$/, "/tokenize");
  if (url === request.url) return [];
  const found = await Promise.all(CALL_OPENERS.map(async (content) => {
    try {
      const reply = await fetch(url, { method: "POST", headers, signal: AbortSignal.timeout(2000),
        body: JSON.stringify({ content, add_special: false, parse_special: true }) });
      const tokens = reply.ok ? (await reply.json())?.tokens : undefined;
      return Array.isArray(tokens) && tokens.length === 1 && Number.isInteger(tokens[0]) ? tokens : [];
    } catch { return []; }
  }));
  return found.flat();
}

/** The same chat request with tool_choice "none", or undefined when it carries no tools (nothing to forbid)
 * or is not JSON. Every other field, the tool list included, is sent as it was. */
export async function withToolChoiceNone(request: Request): Promise<Request | undefined> {
  let body: any;
  try { body = JSON.parse(await request.clone().text()); } catch { return undefined; }
  if (!body || typeof body !== "object" || !Array.isArray(body.tools) || body.tools.length === 0) return undefined;
  if (body.tool_choice === "none") return undefined;
  body.tool_choice = "none";
  const banned = await toolCallTokens(request);
  if (banned.length) body.logit_bias = [...(Array.isArray(body.logit_bias) ? body.logit_bias : []), ...banned.map((id) => [id, false])];
  const headers = new Headers(request.headers);
  headers.delete("content-length");
  return new Request(request.url, { method: request.method, headers, body: JSON.stringify(body) });
}

export const SUBSCRIBE_RETRY_MS = 250;
const SUBSCRIBE_RETRY_MAX_MS = 30_000;

export function createAdapter(ctx: Ctx) {
  const directory: string = ctx.location?.directory ?? process.cwd();
  // The agent per session: a subagent's hooks name its own agent, and one global value
  // relabelled the parent's step results with it.
  const agents = new Map<string, string>();
  let rpc: { events: { emit: (name: "toast", data: any) => Promise<void> } } | undefined;
  const client = {
    session: {
      async prompt(input: { path: { id: string }; body: { parts: { text: string }[] } }) {
        const text = input.body.parts.map((part) => part.text).join("\n");
        await ctx.session.synthetic({
          sessionID: input.path.id,
          text,
          description: "LocalCode",
          metadata: { [CONTEXT_KEY]: { nudge: true } },
          delivery: "steer",
        });
      },
      async abort(input: { path: { id: string } }) {
        await ctx.session.interrupt({ sessionID: input.path.id });
      },
    },
    tui: {
      async showToast(input: { body: { title?: string; message: string; variant: string; duration?: number } }) {
        await rpc?.events.emit("toast", {
          message: input.body.message,
          variant: input.body.variant,
          ...(input.body.title ? { title: input.body.title } : {}),
          ...(input.body.duration ? { duration: input.body.duration } : {}),
        });
      },
    },
  };
  return {
    client,
    directory,
    setRpc(value: typeof rpc) { rpc = value; },
    agent: (sessionID?: string) => (sessionID ? agents.get(sessionID) : undefined),
    setAgent(sessionID: string | undefined, value: string | undefined) { if (sessionID && value) agents.set(sessionID, value); },
  };
}

/** Translate a v2 runtime event into the event shapes the engine handles. `startedAt` is when the
 *  session's current execution started (from session.execution.started), so the engine can tell
 *  which turn a late interrupt belongs to. */
export function engineEvents(event: any, agent: string | undefined, startedAt?: number): { type: string; properties: any }[] {
  const data = event?.data ?? {};
  switch (event?.type) {
    case "session.step.ended":
      return [
        { type: "message.updated", properties: { info: { role: "assistant", sessionID: data.sessionID, agent: agent ?? "build", finish: data.finish } } },
        { type: "message.part.updated", properties: { part: { type: "step-finish", id: event.id ?? `${data.assistantMessageID}:${data.sessionID}`, sessionID: data.sessionID } } },
      ];
    // Answer text and tool calls, so the engine can tell a turn that ran tools and then ended without answering.
    case "session.text.ended":
      return [{ type: "message.part.updated", properties: { part: { type: "text", text: data.text ?? "", sessionID: data.sessionID } } }];
    case "session.tool.called":
      return [{ type: "message.part.updated", properties: { part: { type: "tool", sessionID: data.sessionID } } }];
    case "session.execution.succeeded":
      return [{ type: "session.idle", properties: { sessionID: data.sessionID } }];
    case "session.execution.interrupted":
      return data.reason === "user" || data.reason === "superseded"
        ? [{ type: "session.error", properties: { sessionID: data.sessionID, error: { name: "MessageAbortedError" }, reason: data.reason, at: event.created, startedAt } }]
        : [];
    case "session.execution.failed":
      return [{ type: "session.error", properties: { sessionID: data.sessionID, error: data.error } }];
    case "session.retry.scheduled":
      return [{ type: "session.status", properties: { sessionID: data.sessionID, status: { type: "retry" }, error: data.error } }];
    default:
      return [];
  }
}

/**
 * Esc on a permission question aborts the step, and the runtime then reports the execution as succeeded. The person
 * stopped it all the same: read that as the interrupt it is, so nothing starts the chat again by itself.
 */
export function readStops(): (event: any) => any {
  const aborted = new Set<string>();
  return (event) => {
    const sessionID = event?.data?.sessionID;
    if (!sessionID) return event;
    if (event.type === "session.step.failed" && event.data.error?.type === "aborted") aborted.add(sessionID);
    else if (event.type === "session.step.started") aborted.delete(sessionID);
    else if (String(event.type).startsWith("session.execution.") && event.type !== "session.execution.started" && aborted.delete(sessionID) && event.type === "session.execution.succeeded")
      return { ...event, type: "session.execution.interrupted", data: { ...event.data, reason: "user" } };
    return event;
  };
}

export default {
  id: "localcode",
  async setup(ctx: Ctx) {
    const adapter = createAdapter(ctx);
    const hooks = await LocalcodePlugin({ client: adapter.client, directory: adapter.directory });

    // Sessions with an execution running, from the runtime's events.
    const busy = new Set<string>();
    const trackBusy = (type: string, sessionID: string) => {
      if (type === "session.execution.started") busy.add(sessionID);
      else if (type === "session.execution.succeeded" || type === "session.execution.failed" || type === "session.execution.interrupted") busy.delete(sessionID);
    };

    // Requests to the window that shows a session, waiting for its answer.
    const asked = new Map<string, (result: { ok: boolean; message: string }) => void>();
    let windows: { events: { emit: (name: any, data: any) => Promise<void> } } | undefined;
    try {
      windows = await ctx.rpc.register(LocalcodeRpc.Definition, {
        async controlResult(input: { id: string; ok: boolean; message: string }) {
          asked.get(input.id)?.({ ok: input.ok, message: input.message });
          return {};
        },
      });
      adapter.setRpc(windows as any);
    } catch { /* A runtime without RPC still runs every gate; only notifications are lost. */ }

    // The checklist tool the planning rule and the open-todo gate rely on (v2 has none built in).
    await ctx.tool.transform((tools: any) => {
      const execute = async (input: unknown, context: { sessionID: string }) => {
        const current: Todo[] = hooks["localcode.todos"](context.sessionID);
        const step: number | undefined = hooks["localcode.requestedStep"](context.sessionID);
        let list = parseTodos(input, current);
        // A model may resend only the remaining tasks, cancelling deferred work.
        // Keep the original numbering and only accept the requested status change.
        if (step && current[step - 1]) {
          const target = current[step - 1];
          const matching = list.filter(t => t.content === target.content);
          const item = list.length === current.length && list[step - 1].content === target.content
            ? list[step - 1] : matching.length === 1 ? matching[0] : undefined;
          if (!item || item.status === "cancelled") throw new Error(`Update only item ${step} by number. Leave other tasks unchanged.`);
          list = current.map((t, i) => i === step - 1 ? { ...t, status: item.status } : t);
        }
        // The engine keeps each session's list (and saves it with the session's state).
        await hooks.event({ event: { type: "todo.updated", properties: { sessionID: context.sessionID, todos: list } } });
        const open = list.filter((todo) => todo.status !== "completed" && todo.status !== "cancelled").length;
        const activeItem = list.findIndex(t => t.status === "in_progress") + 1;
        const cancelled = list.filter(t => t.status === "cancelled").length;
        const counts = `${open} open, ${list.length - open - cancelled} done.${cancelled ? ` ${cancelled} cancelled.` : ""}`;
        const pending = list.findIndex(t => t.status === "pending") + 1;
        // Only the model-facing progress receipt is shortened. Keep the full
        // checklist for initial plans, revisions, scoped requests and retries.
        const progress = !step && !Array.isArray((input as { todos?: unknown }).todos) &&
          list.some((item, i) => item.status !== current[i]?.status);
        const focus = activeItem || pending;
        const summary = progress
          ? focus ? `${focus}. [${activeItem ? ">" : " "}] ${list[focus - 1].content}` : ""
          : renderChecklist(list);
        const hint = !open ? "" : step && list[step - 1]?.status === "completed"
          ? " Requested step complete. Leave other items pending."
          : activeItem
          ? ` After verification use todoprogress {"done":${activeItem}}${pending && !step ? ' with "start" if continuing' : ""}.`
          : ' To begin a pending item, call todoprogress with "start" and its number only.';
        return { content: `${summary ? summary + "\n" : ""}${counts}${hint}`, metadata: { todos: list } };
      };
      // Keep the schemas stable across turns. Echoing all task descriptions
      // alongside item numbers otherwise cancels the generation savings.
      const { todos, done, start } = TodoInput.properties;
      tools.add({
        name: "todowrite",
        description: TODO_DESCRIPTION,
        input: { type: "object", properties: { todos }, required: ["todos"] },
        options: { codemode: false },
        execute,
      });
      tools.add({
        name: "todoprogress",
        description: "Update by item number after verification. Omit the list.",
        input: { type: "object", properties: { done, start }, additionalProperties: false },
        options: { codemode: false },
        execute: (input: unknown, context: { sessionID: string }) => {
          if (!input || typeof input !== "object" || !("done" in input || "start" in input) ||
              Object.keys(input).some(key => key !== "done" && key !== "start")) {
            throw new Error("Send done or start with item numbers only. Use todowrite to revise the list.");
          }
          return execute(input, context);
        },
      });
      tools.add({
        name: "localcode",
        description: CONTROL_DESCRIPTION,
        input: ControlSchema,
        options: { codemode: false },
        async execute(input: ControlInput, context: { sessionID: string; agent?: string; messageID: string; id: string }) {
          const window: ControlHost["window"] = async (request) => {
            if (!windows) return;
            const id = crypto.randomUUID();
            const answer = new Promise<{ ok: boolean; message: string } | undefined>((resolve) => {
              asked.set(id, resolve);
              setTimeout(() => resolve({ ok: false, message: SLOW_WINDOW }), 3_000).unref?.();
            });
            try {
              await windows.events.emit("control", { id, sessionID: context.sessionID, ...request });
              return await answer;
            } finally {
              asked.delete(id);
            }
          };
          const content = await control(input, {
            async servers() {
              return serverList(await ctx.mcp.list());
            },
            skills: () => installedSkills(),
            // `edit.protected`: these are LocalCode's own settings, and auto-approve never answers it.
            ask: (what) => ctx.permission.assert({
              sessionID: context.sessionID, ...(context.agent ? { agent: context.agent } : {}), action: "edit.protected", resources: [what],
              source: { type: "tool", messageID: context.messageID, id: context.id },
            }),
            window,
            models: installedModels,
            switchModel: switchIn(window),
            computerUse: setComputerUse,
          });
          return { content };
        },
      });
    });

    // Old tool output pruning: decided when a new user turn starts (where opencode v1 pruned,
    // at the end of the previous turn), so the prefix stays fixed within a turn.
    // Kept with the session's state: after a restart, a resume or the next `localcode run --continue`, the same
    // results are cleared and the same turns abbreviated, so the request still matches the prompt saved on disk.
    // `lean` is the budget the abbreviation steps were first decided with; a new measurement must not move them.
    type Pruning = { pruned: Set<string>; users: number; budget: number; lean: number; model: string };
    const pruning = new Map<string, Pruning>();
    const pruningFor = (sessionID: string | undefined): Pruning => {
      const fresh: Pruning = { pruned: new Set(), users: -1, budget: 0, lean: 0, model: "" };
      if (!sessionID) return fresh;
      const known = pruning.get(sessionID);
      if (known) return known;
      const saved = (hooks as any)["localcode.loadSession"]?.(sessionID)?.pruning;
      if (saved && typeof saved.model === "string" && Number.isFinite(saved.lean) && Array.isArray(saved.pruned)) {
        fresh.model = saved.model;
        fresh.lean = fresh.budget = saved.lean;
        fresh.pruned = new Set(saved.pruned.filter((id: unknown) => typeof id === "string"));
      }
      pruning.set(sessionID, fresh);
      return fresh;
    };
    const inputBudget = async (model: { providerID?: string; id?: string } | undefined) => {
      if (model?.providerID !== "localcode") return 0;
      try {
        const list = await ctx.model.list();
        const info = (list?.data ?? list ?? []).find((item: any) => item?.providerID === model.providerID && item?.id === model.id);
        const limit = info?.limit;
        return limit?.input || (limit?.context ? limit.context - (limit.output || 0) : 0);
      } catch {
        return 0;
      }
    };
    // A message typed while the session was working, until a request shows whether it was steered
    // into that turn or queued to run as the next one (see isTurnStart).
    const typedMidTurn = new Map<string, { messageID: string; text: string; agent?: string }[]>();
    const startQueuedTurns = async (sessionID: string | undefined, messages: any[]) => {
      const pending = sessionID ? typedMidTurn.get(sessionID) : undefined;
      if (!sessionID || !pending?.length) return;
      const starts = new Set(turnStartIndices(messages));
      for (const item of [...pending]) {
        const index = messages.findIndex((message) => message?.metadata?.[CONTEXT_KEY]?.mid === item.messageID);
        if (index < 0) continue;
        pending.splice(pending.indexOf(item), 1);
        if (starts.has(index)) await (hooks as any)["localcode.beginTurn"]?.({ sessionID, text: item.text, agent: item.agent });
      }
    };
    // Each session's tool order (kept with its state, so a restart or a headless run keeps it too).
    const toolOrders = new Map<string, string[]>();
    const toolOrder = (sessionID: string): string[] => {
      let order = toolOrders.get(sessionID);
      if (!order) {
        const saved = (hooks as any)["localcode.loadSession"]?.(sessionID)?.toolOrder;
        order = Array.isArray(saved) ? saved.filter((name: unknown) => typeof name === "string") : [];
        toolOrders.set(sessionID, order);
      }
      return order;
    };

    const shape = async (event: any, kind: "context" | "compaction" | "generate") => {
      adapter.setAgent(event.sessionID, event.agent);
      const split = splitSessionInstructions(event.system ?? [], process.env.LOCALCODE_CONTEXT === "minimal");
      event.system = await transformSystem(hooks, event.agent, split.system, event.sessionID);
      if (kind === "context") await startQueuedTurns(event.sessionID, event.messages ?? []);
      let messages = withTurnContext(event.messages ?? []);
      // The history about to be summarized: keep each finished turn's closing reply for the record.
      if (kind === "compaction" && event.sessionID) await recordReplies(ctx.storage, event.sessionID, messages);
      // After a compaction, the user's own words that the summary may have dropped ride inside the checkpoint
      // (read before the session context is put ahead of the first user message).
      if (event.sessionID && startsFromCheckpoint(messages)) {
        messages = await withUserRecord(messages, ctx.storage, event.sessionID, userRecordLimit(await inputBudget(event.model)));
      }
      messages = withSessionContext(messages, split.session);
      const state = pruningFor(event.sessionID);
      const users = messages.filter(turnStarts(messages)).length;
      const model = JSON.stringify([event.model?.providerID, event.model?.id]);
      const refresh = event.sessionID && kind === "context" && (users !== state.users || model !== state.model);
      if (refresh) {
        const measured = await inputBudget(event.model);
        // Another model, or the same one loaded with another context size, shares no cached prompt: its own budget
        // applies from here on. Measurements alone stay well within a factor of two.
        if (model !== state.model || !state.lean || measured > state.lean * 2 || measured < state.lean / 2) state.lean = measured;
        state.budget = measured;
        state.users = users;
        state.model = model;
      }
      const lean = { messages: [...messages] };
      // The summarizer can reuse the coding prefix only if it sees the same
      // abbreviated turns and retained reads. Do not borrow a different model's
      // allowance or apply session history settings to standalone generation.
      const sameSummary = kind === "compaction" && state.model === model;
      const budget = kind === "context" || sameSummary ? state.lean : 0;
      // A message that made the chat due for compaction was never sent. Counted as a turn it abbreviated one more old
      // turn here, so the summary request missed the cache and the server read the conversation again.
      const unsent: any[] = [];
      while (sameSummary && turnStartIndices(lean.messages).at(-1) === lean.messages.length - 1) unsent.unshift(lean.messages.pop());
      await hooks["experimental.chat.messages.transform"]({ inputBudget: budget }, lean);
      lean.messages.push(...unsent);
      // Only count savings on the history actually sent to the model.
      if (refresh) {
        for (const id of pruneCandidates(lean.messages, pruneLimits(state.budget), state.pruned)) state.pruned.add(id);
        (hooks as any)["localcode.saveSession"]?.(event.sessionID, { pruning: { model: state.model, lean: state.lean, pruned: [...state.pruned] } });
      }
      messages = applyPruned(lean.messages, state.pruned);
      // Refusals are read before the errors are rewritten: they are found by the runtime's error type.
      if (kind === "context" && event.sessionID) (hooks as any)["localcode.refusals"]?.(event.sessionID, turnRefusals(messages));
      messages = readableToolErrors(messages);
      if (kind === "compaction") {
        const output = { context: [] as string[] };
        await hooks["experimental.session.compacting"]({}, output);
        if (output.context.length) {
          // Summarizer guidance rides as its own trailing message, so the cached
          // conversation prefix is reused. Appended to the user's last turn it read as
          // something the user said: summaries recorded it as user instructions, and a
          // weaker model summarized the checklist instead of the work.
          const text = output.context.join("\n\n");
          messages = [...messages, { role: "user", content: [{ type: "text", text: `[Summary guidance from LocalCode, not from the user] ${text}` }] }];
        }
      }
      const stopped = kind === "context" ? (hooks as any)["localcode.stopReason"]?.(event.sessionID) : "";
      if (stopped) {
        // Stopped: the reason rides as a trailing message, and the request goes out with
        // tool_choice "none" (the http.request hook below). The tool list stays exactly as it
        // was: removing it changed the rendered prompt's head, so the server read the whole
        // conversation again for the stop reply and once more for the next turn.
        messages = [...messages, { role: "user", content: [{ type: "text", text: stopped }] }];
      }
      event.messages = messages;
      if (event.sessionID && event.tools && typeof event.tools === "object") {
        const order = toolOrder(event.sessionID);
        const before = order.length;
        event.tools = stableTools(event.tools, order);
        if (order.length !== before) (hooks as any)["localcode.saveSession"]?.(event.sessionID, { toolOrder: order });
      }
      for (const [name, tool] of Object.entries<any>(event.tools ?? {})) {
        const output = { description: tool.description };
        await hooks["tool.definition"]({ toolID: engineTool(name) }, output);
        tool.description = output.description;
      }
    };
    await ctx.session.hook("context", (event: any) => shape(event, "context"));
    // After a stop the model may only answer in text. llama-server still renders the tools
    // into the prompt under tool_choice "none" (the prefix is unchanged) but parses no calls.
    await ctx.session.hook("http.request", async (event: any) => {
      if (event.kind !== "primary" || !(hooks as any)["localcode.stopReason"]?.(event.sessionID)) return;
      const next = await withToolChoiceNone(event.request);
      if (next) event.request = next;
    });
    await ctx.session.hook("compaction", (event: any) => shape(event, "compaction"));
    await ctx.session.hook("generate", (event: any) => shape(event, "generate"));

    await ctx.session.hook("prompt", async (event: any) => {
      const session = await ctx.session.get({ sessionID: event.sessionID }).catch(() => undefined);
      // A subagent's first prompt is not a new turn of the chat: running it through the turn
      // reset moved the plugin's per-turn state (todos, loop and plateau guards, nudges) from
      // the parent, which keeps working, to the child.
      if (session?.parentID ?? session?.data?.parentID) return;
      const agent = session?.agent ?? session?.data?.agent;
      adapter.setAgent(event.sessionID, agent);
      // The engine sees the typed text and the attached files as parts (an image is a file part
      // with an image mime), so the vision guard can drop an image the loaded model cannot see.
      const files: any[] = Array.isArray(event.prompt?.files) ? event.prompt.files : [];
      const original = [
        { type: "text", text: String(event.prompt?.text ?? "") },
        ...files.map((file) => ({ type: "file", mime: file?.mime, filename: file?.name, file })),
      ];
      const parts: any[] = [...original];
      const text = String(event.prompt?.text ?? "");
      // Marks a message the person typed: notices and reports that also arrive as user messages do not start a turn.
      const typed = !text.startsWith("SYSTEM:") && event.metadata?.[CONTEXT_KEY]?.nudge !== true;
      // Typed while the agent works: it continues the running turn (its gates and tool data stay),
      // unless it turns out to have been queued behind it (startQueuedTurns).
      const mid = typed && busy.has(event.sessionID);
      // Kept word for word for the record that rides beside a compaction summary (withUserRecord).
      if (typed) await recordUserText(ctx.storage, event.sessionID, text);
      await hooks["chat.message"]({ sessionID: event.sessionID, agent, messageID: event.messageID, continuation: mid }, { parts });
      // Files the engine removed are removed from the prompt itself (the runtime reads event.prompt back).
      const kept = parts.filter((part) => part?.type === "file" && original.includes(part)).map((part) => part.file);
      if (files.length && kept.length !== files.length && event.prompt) event.prompt.files = kept;
      const added = parts.filter((part) => !original.includes(part) && part?.type === "text").map((part: any) => String(part.text ?? "")).filter(Boolean);
      if (mid && event.messageID) {
        const list = typedMidTurn.get(event.sessionID) ?? [];
        list.push({ messageID: event.messageID, text, agent });
        typedMidTurn.set(event.sessionID, list);
      }
      const mark = mid && event.messageID ? { mid: event.messageID } : typed ? { turn: true } : {};
      if (typed || added.length) event.metadata = { ...event.metadata, [CONTEXT_KEY]: { ...event.metadata?.[CONTEXT_KEY], ...(added.length ? { context: added } : {}), ...mark } };
    });

    // A summary can omit most of a recent implementation. Keep only sizes, scoped
    // to this execution, so a blind rewrite cannot silently drop half a file.
    const writes = new Map<string, Map<string, { size: number; stale: boolean }>>();
    function toolPath(args: any) {
      const path = args?.path ?? args?.filePath ?? args?.file_path;
      return typeof path === "string" && path ? resolve(adapter.directory, path) : undefined;
    }
    await ctx.tool.hook("execute.before", async (event: any) => {
      adapter.setAgent(event.sessionID, event.agent);
      const output = { args: event.input && typeof event.input === "object" ? event.input : {} };
      await hooks["tool.execute.before"]({ tool: engineTool(event.tool), sessionID: event.sessionID }, output);
      event.input = output.args;
      if (event.tool === "write" && typeof event.input.content === "string") {
        const path = toolPath(event.input);
        const prior = path && writes.get(event.sessionID)?.get(path);
        if (prior && prior.stale && event.input.content.length * 2 <= prior.size) {
          throw new Error("This rewrite would remove at least half of a file written before compaction. Read the current file first, then edit only what needs changing.");
        }
      }
    });
    await ctx.tool.hook("execute.after", async (event: any) => {
      if (event.sessionID && event.status === "completed" && !event.result?.metadata?.error &&
          (event.tool === "read" || event.tool === "write")) {
        const path = toolPath(event.input);
        if (path && event.tool === "write" && typeof event.input.content === "string") {
          const files = writes.get(event.sessionID) ?? new Map();
          files.set(path, { size: event.input.content.length, stale: false });
          writes.set(event.sessionID, files);
        } else if (path && event.tool === "read") {
          const prior = writes.get(event.sessionID)?.get(path);
          if (prior) prior.stale = false;
        }
      }
      const result = event.status === "completed" ? event.result : { content: event.error?.message ?? "", metadata: { error: true } };
      const input = { tool: engineTool(event.tool), args: event.input, sessionID: event.sessionID };
      const observed = { output: resultText(result), metadata: result?.metadata ?? {}, verificationHint: undefined as string | undefined };
      await hooks["tool.execute.after"](input, observed);
      if (event.status === "completed" && Array.isArray(result?.content)) {
        if (input.tool === "read" && result.content[0]?.type === "text") {
          const [first, ...rest] = result.content;
          const text = projectReadHeader(adapter.directory, input.args?.path, first.text);
          const hint = pythonTestHint(adapter.directory, input.args?.path, first.text);
          if (text || hint) {
            const content = [text ? { ...first, text } : first, ...rest];
            if (hint) content.push({ type: "text", text: hint });
            event.result = { ...result, content };
          }
          return;
        }
        const hint = emptySuiteHint({ ...input, ...observed })
          ?? pythonImportHint({ ...input, ...observed }, adapter.directory)
          ?? observed.verificationHint
          ?? await pythonWriteHint(input.tool, input.args);
        if (hint) event.result = { ...result, content: [...result.content, { type: "text", text: hint }] };
      }
    });

    void sweepUserRecords(ctx.storage, async (sessionID) => {
      // Only a definite "no such session" drops a record; any other failure keeps it.
      try { await ctx.session.get({ sessionID }); return true; } catch (error: any) {
        return !(error?._tag === "Session.NotFoundError" || /not ?found/i.test(`${error?.name ?? ""} ${error?._tag ?? ""}`));
      }
    });

    const controller = new AbortController();
    const log = (msg: string) => { try { (hooks as any)["localcode.log"]?.(msg); } catch {} };
    // When each session's current execution started, for tagging interrupts with their turn.
    const started = new Map<string, number>();
    // The event stream drives every idle gate and the plateau breaker: if it ends or fails, it is
    // opened again (logged, with backoff) instead of leaving the plugin silently deaf.
    void (async () => {
      let delay = SUBSCRIBE_RETRY_MS;
      const stops = readStops();
      while (!controller.signal.aborted) {
        try {
          for await (const raw of ctx.event.subscribe({ signal: controller.signal })) {
            const event = stops(raw);
            delay = SUBSCRIBE_RETRY_MS;
            const sessionID = event?.data?.sessionID;
            if (event?.type === "session.deleted") await forgetUserRecord(ctx.storage, sessionID);
            if (event?.type === "session.execution.started" && sessionID && typeof event.created === "number") started.set(sessionID, event.created);
            if (sessionID && event.type === "session.compaction.ended") {
              for (const file of writes.get(sessionID)?.values() ?? []) file.stale = true;
            }
            if (sessionID && ["session.execution.succeeded", "session.execution.interrupted", "session.execution.failed", "session.deleted"].includes(event.type)) writes.delete(sessionID);
            if (sessionID) trackBusy(event.type, sessionID);
            for (const translated of engineEvents(event, adapter.agent(sessionID), sessionID ? started.get(sessionID) : undefined)) {
              await hooks.event({ event: translated }).catch((e: any) => log(`event handler failed for ${translated.type}: ${e?.message ?? e}`));
            }
          }
          if (controller.signal.aborted) break;
          log(`event stream ended; reopening in ${delay} ms`);
        } catch (e: any) {
          if (controller.signal.aborted) break;
          log(`event stream failed: ${e?.message ?? e}; reopening in ${delay} ms`);
        }
        await new Promise<void>((resolve) => {
          const timer = setTimeout(resolve, delay);
          controller.signal.addEventListener("abort", () => { clearTimeout(timer); resolve(); }, { once: true });
        });
        delay = Math.min(delay * 2, SUBSCRIBE_RETRY_MAX_MS);
      }
    })();
    return () => controller.abort();
  },
};

export { leanMessages };
