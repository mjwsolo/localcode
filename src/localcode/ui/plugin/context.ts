/**
 * The history LocalCode sends the model. It goes out whole and only grows at its end, so the server's
 * prompt cache holds; only the runtime's compaction shortens it. What changes here is which messages
 * start a turn and how a failed tool call reads.
 *
 * Works on the runtime's model-request messages (opencode v2 `session.hook("context")`):
 * `{ role, content: [...] }` with `text`, `reasoning`, `tool-call` and `tool-result` parts,
 * tool results arriving in `role: "tool"` messages. Nothing here mutates its input.
 */

/** Copy a message with new content, keeping its class (the runtime re-validates messages). */
function withContent(message: any, content: any[]): any {
  return Object.assign(Object.create(Object.getPrototypeOf(message)), message, { content });
}

/** A message LocalCode sent to keep the model going (a nudge). It is part of the turn it was sent in. */
export const isNudge = (message: any) => message?.role === "user" && message?.metadata?.localcode?.nudge === true;

/**
 * Index of the message that started the current turn: the latest user message that is not a
 * LocalCode nudge (-1 when there is none).
 */
export function turnStart(messages: any[]): number {
  const starts = turnStartIndices(messages);
  return starts.length ? starts[starts.length - 1] : -1;
}

/**
 * A message the person typed. LocalCode's nudges, background-command notices and subagent reports
 * all travel as user messages too, but they continue the same turn. The prompt hook marks each
 * typed message (metadata.localcode.turn); in chats saved before that mark, every user message
 * without the nudge mark starts one.
 *
 * A message typed while the agent was working (metadata.localcode.mid) is a turn start only when
 * the previous turn had ended before it was admitted: steered into the running turn, it follows a
 * tool result and continues that turn; queued, it follows the final answer and starts a new one.
 */
export function isTurnStart(message: any, marked = false, previous?: any): boolean {
  if (message?.role !== "user") return false;
  const mark = message?.metadata?.localcode;
  if (mark?.mid) return previous !== undefined && previous?.role !== "tool";
  if (marked) return mark?.turn === true;
  return mark?.nudge !== true;
}

/** Indices of the messages that start a turn, for one conversation: by the mark when any message carries it. */
export function turnStartIndices(messages: any[]): number[] {
  const marked = messages.some((message) => message?.role === "user" && (message?.metadata?.localcode?.turn === true || message?.metadata?.localcode?.mid));
  const out: number[] = [];
  messages.forEach((message, index) => { if (isTurnStart(message, marked, index ? messages[index - 1] : undefined)) out.push(index); });
  return out;
}

// ---------------------------------------------------------------------------
// Tool errors the model can read.
// ---------------------------------------------------------------------------

/** Tools that change files; a refusal of one of these must not be routed around. */
const WRITING_TOOLS = new Set(["write", "edit", "patch", "apply_patch", "multiedit", "shell", "bash"]);
// A message that already tells the model what to do next gets no generic hint.
const ADVICE = /\b(retry|rerun|try|use|run|continue|do not|don't|must|never|keep|tell|check|fix|call|pass|set|reply|read|reread|stop|wait|ask)\b/i;

function errorOf(part: any): { type: string; message: string; content: any[] } | undefined {
  const result = part?.result;
  if (part?.type !== "tool-result" || !result || typeof result !== "object") return undefined;
  if (result.type !== "error" || !result.value || typeof result.value !== "object") return undefined;
  const error = result.value.error;
  if (!error || typeof error !== "object" || typeof error.message !== "string") return undefined;
  return { type: String(error.type ?? ""), message: error.message, content: Array.isArray(result.value.content) ? result.value.content : [] };
}

function callInputs(messages: any[]): Map<string, { name: string; input: any }> {
  const calls = new Map<string, { name: string; input: any }>();
  for (const message of messages) {
    if (!Array.isArray(message?.content)) continue;
    for (const part of message.content) {
      if (part?.type === "tool-call" && typeof part.id === "string") calls.set(part.id, { name: String(part.name ?? ""), input: part.input });
    }
  }
  return calls;
}

function inputObject(input: any): Record<string, any> {
  if (input && typeof input === "object") return input;
  if (typeof input === "string") { try { const parsed = JSON.parse(input); if (parsed && typeof parsed === "object") return parsed; } catch {} }
  return {};
}

/** What a call was aimed at, for the message: its path, or its command. */
function callTarget(input: any): string | undefined {
  const args = inputObject(input);
  for (const key of ["path", "filePath", "file_path"]) if (typeof args[key] === "string" && args[key]) return args[key];
  if (typeof args.command === "string" && args.command) return args.command.length > 120 ? `${args.command.slice(0, 117)}...` : args.command;
  return undefined;
}

/** The runtime's HTTP status failure: "StatusCode: non 2xx status code (403 GET https://...)". */
const WEB_STATUS = /\bnon 2xx status code \((\d{3}) [A-Z]+ /;

const sentence = (text: string) => { const t = text.trim(); return !t || /[.!?:]$/.test(t) ? t : `${t}.`; };

/** A failed tool call, written for the model: which tool, what failed, what to do now. */
export function toolErrorText(tool: string, error: { type: string; message: string; content?: any[] }, input?: any): string {
  const target = callTarget(input);
  const output = (error.content ?? []).filter((item: any) => item?.type === "text" && typeof item.text === "string" && item.text.trim())
    .map((item: any) => item.text.trim()).join("\n");
  const withOutput = (text: string) => (output ? `${text}\n\nOutput before it failed:\n${output}` : text);
  const message = sentence(error.message);
  if (error.type === "permission.rejected") {
    const what = target ? ` (${target})` : "";
    const lines = [`The ${tool} call${what} was refused: ${message}`];
    if (WRITING_TOOLS.has(tool)) {
      lines.push("Do not try to get the same result another way: do not write it to another folder, a temporary or scratch folder, another file name, or through a shell or script command. Carry on with the rest of the task inside the project, and tell the user plainly what was refused and not done.");
    }
    return withOutput(lines.join(" "));
  }
  if (error.type.startsWith("tool.input")) {
    return withOutput(`The ${tool} call failed because its arguments were invalid: ${message} Fix the arguments and call ${tool} again.`);
  }
  // A web request the site refused or that found nothing: the generic "fix the cause and try again" sent the
  // model back to the same URL or made it drop the research. Say it is a dead end and point to other sources.
  const status = Number(WEB_STATUS.exec(error.message)?.[1] ?? 0);
  if ([401, 403, 429, 451].includes(status)) {
    return withOutput(`The ${tool} call failed: the site refused this automated fetch (HTTP ${status}). Do not retry it; use another source, such as another search result.`);
  }
  if (status === 404 || status === 410) {
    return withOutput(`The ${tool} call failed: nothing at that URL (HTTP ${status}). Check the URL or use another search result.`);
  }
  const hint = ADVICE.test(error.message) ? ""
    : /\b(not found|no such file|does not exist|ENOENT)\b/i.test(error.message)
      ? " Check the path (glob, or read the folder) and try again, or continue without it."
      : " Fix the cause and try again, or take a different approach.";
  // LocalCode's own refusals (a write routed around an earlier refusal) read as refusals, not failures.
  if (/^(?:Error:\s*)?Refused:\s*/.test(message)) return withOutput(`The ${tool} call was refused: ${message.replace(/^(?:Error:\s*)?Refused:\s*/, "")}`);
  return withOutput(`The ${tool} call failed: ${message}${hint}`);
}

/**
 * Failed tool results reach the model as the runtime's error object (`{"error":{"type":...,"message":...},"content":[]}`),
 * JSON a small model has to pick apart. Each becomes one short sentence or two (see toolErrorText). Deterministic for
 * a given history, so the cached prefix is unchanged from one request to the next.
 */
export function readableToolErrors(messages: any[]): any[] {
  let calls: Map<string, { name: string; input: any }> | undefined;
  return messages.map((message) => {
    if (message?.role !== "tool" || !Array.isArray(message.content) || !message.content.some(errorOf)) return message;
    calls ??= callInputs(messages);
    return withContent(message, message.content.map((part: any) => {
      const error = errorOf(part);
      if (!error) return part;
      const tool = String(part.name ?? calls!.get(part.id)?.name ?? "tool");
      return { ...part, result: { type: "error", value: toolErrorText(tool, error, calls!.get(part.id)?.input) } };
    }));
  });
}

export type Refusal = { tool: string; path?: string; content?: string; command?: string };

/**
 * Writes refused in the current turn (since the last message the user sent; LocalCode's own nudges do not start a
 * turn), with what they would have written, so a retry of the same write elsewhere can be recognised.
 */
export function turnRefusals(messages: any[]): Refusal[] {
  const start = turnStart(messages);
  const turn = messages.slice(Math.max(0, start));
  const calls = callInputs(turn);
  const out: Refusal[] = [];
  for (const message of turn) {
    if (message?.role !== "tool" || !Array.isArray(message.content)) continue;
    for (const part of message.content) {
      const error = errorOf(part);
      if (error?.type !== "permission.rejected") continue;
      const call = calls.get(part.id);
      const tool = String(part.name ?? call?.name ?? "");
      if (!WRITING_TOOLS.has(tool)) continue;
      const args = inputObject(call?.input);
      const path = [args.path, args.filePath, args.file_path].find((value) => typeof value === "string" && value);
      const content = [args.content, args.newString, args.patchText, args.patch].find((value) => typeof value === "string" && value);
      out.push({ tool, ...(path ? { path } : {}), ...(content ? { content } : {}), ...(typeof args.command === "string" ? { command: args.command } : {}) });
    }
  }
  return out;
}
