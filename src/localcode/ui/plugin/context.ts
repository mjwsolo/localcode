/**
 * Shorten the wire history, preserving the complete saved conversation.
 *
 * Works on the runtime's model-request messages (opencode v2 `session.hook("context")`):
 * `{ role, content: [...] }` with `text`, `reasoning`, `tool-call` and `tool-result` parts,
 * tool results arriving in `role: "tool"` messages. Nothing here mutates its input.
 */
const NOTE = "[Earlier tool data abbreviated; reread the relevant file if needed.]";
const KEEP_TOOLS = new Set(["skill", "question"]);
const WORKSPACE_BLOCK = /^WORKSPACE (SNAPSHOT AT SESSION START|CHANGED SINCE YOUR LAST TURN)/;

function brief(value: any, limit: number): any {
  if (typeof value === "string") {
    if (value.length <= limit) return value;
    return value.slice(0, limit - 150) + "\n" + NOTE + "\n" + value.slice(-80);
  }
  if (Array.isArray(value)) return value.map((item) => brief(item, limit));
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key,
      ["filePath", "file_path", "path", "workdir"].includes(key) ? item : brief(item, limit),
    ]));
  }
  return value;
}

/**
 * An earlier tool call's arguments, shortened without rewriting them: a long value is replaced
 * whole by a note of its size. A note spliced into the middle of a command or file body read as
 * the model's own text: models re-ran the broken command, or decided their files were written
 * abbreviated and checked them again.
 */
function briefInput(value: any, limit: number): any {
  if (typeof value === "string") return value.length <= limit ? value : `[${value.length.toLocaleString("en-US")} characters, sent in full at the time; omitted here]`;
  if (Array.isArray(value)) return value.map((item) => briefInput(item, limit));
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key,
      ["filePath", "file_path", "path", "workdir"].includes(key) ? item : briefInput(item, limit),
    ]));
  }
  return value;
}

/** Text parts of a tool result keep their text (bounded); media is dropped from older turns. */
function briefContent(items: any[], limit: number): any[] {
  return items.flatMap((item) => {
    if (item?.type === "text" && typeof item.text === "string") return [{ ...item, text: brief(item.text, limit) }];
    if (item?.type === "media" || item?.type === "file" || item?.type === "image") return [];
    return [item];
  });
}

function briefResult(part: any, reads: { remaining: number }): any {
  const result = part.result;
  if (!result || typeof result !== "object") return part;
  if (part.resultType === "error" || "error" in result) {
    return { ...part, result: {
      ...result,
      ...(typeof result.value === "string" ? { value: brief(result.value, 800) } : {}),
      ...(result.type === "content" && Array.isArray(result.value) ? { value: briefContent(result.value, 800) } : {}),
      ...(typeof result.error === "string" ? { error: brief(result.error, 400) } : {}),
      ...(result.error && typeof result.error === "object" && typeof result.error.message === "string"
        ? { error: { ...result.error, message: brief(result.error.message, 400) } } : {}),
      ...(Array.isArray(result.content) ? { content: briefContent(result.content, 800) } : {}),
    } };
  }
  if (reads.remaining && part.name === "read") {
    const text = result.type === "text" ? result.value :
      result.type === "content" && Array.isArray(result.value) && result.value.length === 1 &&
      result.value[0]?.type === "text" ? result.value[0].text : undefined;
    if (typeof text === "string" && text.length > 800 && text.length <= reads.remaining + 800) {
      const extra = Buffer.byteLength(text) - 800;
      if (extra <= reads.remaining) {
        reads.remaining -= extra;
        return part;
      }
    }
  }
  if (result.type === "text" && typeof result.value === "string") return { ...part, result: { ...result, value: brief(result.value, 800) } };
  if (result.type === "content" && Array.isArray(result.value)) return { ...part, result: { ...result, value: briefContent(result.value, 800) } };
  if (result.type === "json") return { ...part, result: { ...result, value: brief(result.value, 800) } };
  return part;
}

/** Copy a message with new content, keeping its class (the runtime re-validates messages). */
function withContent(message: any, content: any[]): any {
  return Object.assign(Object.create(Object.getPrototypeOf(message)), message, { content });
}

/** A message LocalCode sent to keep the model going (a nudge). It is part of the turn it was sent in. */
export const isNudge = (message: any) => message?.role === "user" && message?.metadata?.localcode?.nudge === true;

/**
 * Index of the message that started the current turn: the latest user message that is not a
 * LocalCode nudge (-1 when there is none). Nudges arrive mid-turn; treating one as a new turn moved
 * the abbreviation boundary and pruning window, rewrote earlier turns and threw away the cached prefix.
 */
export function turnStart(messages: any[]): number {
  const starts = turnStartIndices(messages);
  return starts.length ? starts[starts.length - 1] : -1;
}

/**
 * A message the person typed. LocalCode's nudges, background-command notices and subagent reports
 * all travel as user messages too, but they continue the same turn: treating them as a new turn
 * cut the current turn's tool results and changed the cached prefix. The prompt hook marks each
 * typed message (metadata.localcode.turn); chats saved before that mark fall back to the text.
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
  if (mark?.nudge === true) return false;
  const content = message.content;
  const first = typeof content === "string" ? content : Array.isArray(content) ? content.find((part: any) => part?.type === "text")?.text : "";
  return !(typeof first === "string" && first.trimStart().startsWith("SYSTEM:"));
}

/** Indices of the messages that start a turn, for one conversation: by the mark when any message carries it. */
export function turnStartIndices(messages: any[]): number[] {
  const marked = messages.some((message) => message?.role === "user" && (message?.metadata?.localcode?.turn === true || message?.metadata?.localcode?.mid));
  const out: number[] = [];
  messages.forEach((message, index) => { if (isTurnStart(message, marked, index ? messages[index - 1] : undefined)) out.push(index); });
  return out;
}

/** Turn-start test for one conversation, by position (see isTurnStart). */
export function turnStarts(messages: any[]): (message: any, index: number) => boolean {
  const starts = new Set(turnStartIndices(messages));
  return (_message: any, index: number) => starts.has(index);
}

/** One message in its abbreviated form: older tool data shortened, reasoning dropped. */
function leanMessage(message: any, reads: { remaining: number }): any {
  if (!Array.isArray(message?.content)) return message;
  if (message.role === "assistant") {
    return withContent(message, message.content.flatMap((part: any) => {
      if (part?.type === "reasoning") return [];
      // Explicitly loaded workflows and user decisions remain authoritative.
      if (part?.type !== "tool-call" || KEEP_TOOLS.has(part.name)) return [part];
      return [{ ...part, input: briefInput(part.input, 600) }];
    }));
  }
  if (message.role === "tool") {
    return withContent(message, message.content.map((part: any) =>
      part?.type !== "tool-result" || KEEP_TOOLS.has(part.name) ? part : briefResult(part, reads)));
  }
  return message;
}

/** Turns kept whole: the current one and the one before it (a follow-up usually needs its data). */
export const LEAN_KEEP_TURNS = 2;

/**
 * The smallest saving (characters) worth one abbreviation step. Every step changes history the
 * server has cached, so it re-reads everything after the first changed message: a small saving is
 * not worth that. Scaled to the input budget (a quarter, at least 2K tokens), rounded down to a power
 * of two so a re-measured budget does not move the steps. At an eighth, capped at 8K, a 128K chat
 * re-read 25K tokens every second message to save 8K (evals/checks/cache_sim.py: a third more read).
 */
export function leanMinimum(inputBudget: number): number {
  const tokens = !Number.isFinite(inputBudget) || inputBudget <= 0 ? 8192
    : Math.max(2048, 2 ** Math.floor(Math.log2(inputBudget / 4)));
  return tokens * 4;
}

/**
 * Where the abbreviated history ends (a message index; 0 = nothing abbreviated).
 *
 * Older turns are abbreviated in steps: walking forward from the start, a step is taken once the
 * turns since the last step would save at least `minimum` characters, and never into the last
 * `keep` turns. Each step depends only on the turns before it, and history only grows at the end,
 * so a step once taken never moves: the abbreviated prefix stays byte-identical, and the cache
 * breaks once per step instead of at every new message.
 */
export function leanBoundary(messages: any[], options: { minimum?: number; keep?: number; inputBudget?: number } = {}): number {
  const reads = readAllowance(options.inputBudget);
  const minimum = options.minimum ?? leanMinimum(0);
  const keep = Math.max(1, options.keep ?? LEAN_KEEP_TURNS);
  const starts = turnStartIndices(messages);
  if (!starts.length) return 0;
  // Segments: anything before the first typed message (a compaction summary), then each turn.
  const edges = [...(starts[0] > 0 ? [0] : []), ...starts];
  if (edges.length <= keep) return 0;
  const eligible = edges.length - keep;
  let boundary = 0;
  let saving = 0;
  for (let k = 0; k < eligible; k++) {
    for (let i = edges[k]; i < edges[k + 1]; i++) {
      const message = messages[i];
      if (message?.role !== "assistant" && message?.role !== "tool") continue;
      // Measured in approximate prompt tokens (characters / 4, each image at MEDIA_TOKENS): an image's
      // base64 text is not what the model reads, so it must not look like a large saving.
      saving += 4 * (approxTokens(message.content ?? "") - approxTokens(leanMessage(message, reads).content ?? ""));
    }
    if (saving >= minimum) { boundary = edges[k + 1]; saving = 0; }
  }
  return boundary;
}

// Rounded down to a power of two like leanMinimum: an unrounded share changed which old reads stayed whole
// each time the budget was measured again, and the server read the conversation from that point again.
function readAllowance(budget = 0) {
  return { remaining: Number.isFinite(budget) && budget >= 16384 ? Math.min(16384, 2 ** Math.floor(Math.log2(budget / 8))) : 0 };
}

export function leanMessages(messages: any[], workspaceContext = false, options: { minimum?: number; keep?: number; inputBudget?: number } = {}): any[] {
  const reads = readAllowance(options.inputBudget);
  const boundary = leanBoundary(messages, options);
  return messages.map((message, index) => {
    if (!Array.isArray(message?.content)) return message;
    if (message.role === "user") {
      if (workspaceContext) return message;
      // Automatic workspace context is only ever added by LocalCode, as its own text part.
      const content = message.content.filter((part: any) =>
        !(part?.type === "text" && part.metadata?.localcode === true && WORKSPACE_BLOCK.test(part.text)));
      return content.length === message.content.length ? message : withContent(message, content);
    }
    // Recent turns keep all their data, including tools needed to finish the task.
    return index < boundary ? leanMessage(message, reads) : message;
  });
}

/**
 * What one image costs the model, in tokens. The server encodes an image into a fixed-size block of
 * embeddings (a few hundred tokens for Gemma, up to about a thousand for a Qwen screenshot), not
 * into its base64 text: counting the base64 made every screenshot look like tens of thousands of
 * tokens to reclaim, so any turn with one moved the boundary and the whole prefix was re-read.
 */
export const MEDIA_TOKENS = 1024;

function isMedia(value: any): boolean {
  if (!value || typeof value !== "object" || !["media", "file", "image"].includes(value.type)) return false;
  const mime = value.mediaType ?? value.mime ?? value.mimeType;
  return typeof mime !== "string" || !mime.startsWith("text/");
}

/** Approximate prompt tokens of request content: text at 4 characters a token, media at MEDIA_TOKENS each. */
export function approxTokens(value: any): number {
  let chars = 0;
  let media = 0;
  const walk = (item: any): void => {
    if (typeof item === "string") { chars += item.length; return; }
    if (Array.isArray(item)) { for (const entry of item) walk(entry); return; }
    if (item && typeof item === "object") {
      if (isMedia(item)) { media++; return; }
      for (const [key, entry] of Object.entries(item)) { chars += key.length; walk(entry); }
      return;
    }
    if (item !== undefined && item !== null) chars += String(item).length;
  };
  walk(value);
  return Math.ceil(chars / 4) + media * MEDIA_TOKENS;
}

/**
 * Old tool output pruning (opencode v1's prune pass, with LocalCode's budget-aware limits).
 * Completed tool results older than the last two user turns (nudges do not count) are replaced by a short note once
 * they fall outside a protected window of recent output. A minimum reclaim keeps the cached
 * prefix from changing for small wins; outputs pruned once stay pruned.
 */
export const PRUNED_OUTPUT = "[Old tool result content cleared]";
const PRUNE_PROTECT = 40_000;
const PRUNE_MINIMUM = 20_000;

/** Keep a meaningful recent tool window on small local context budgets too. */
export function pruneLimits(inputBudget: number) {
  if (!Number.isFinite(inputBudget) || inputBudget <= 0) return { protect: PRUNE_PROTECT, minimum: PRUNE_MINIMUM };
  return {
    protect: Math.min(PRUNE_PROTECT, Math.max(1024, Math.floor(inputBudget * 0.25))),
    minimum: Math.min(PRUNE_MINIMUM, Math.max(512, Math.floor(inputBudget * 0.125))),
  };
}

function resultText(result: any): string {
  if (!result || typeof result !== "object") return "";
  if (typeof result.value === "string") return result.value;
  if (Array.isArray(result.value)) return result.value.map((item: any) => (item?.type === "text" ? item.text : "")).join("");
  return result.value === undefined ? "" : JSON.stringify(result.value);
}

const estimate = (text: string) => Math.ceil(text.length / 4);

/** Tool results to prune now (ids), given the ones already pruned. Empty when the reclaim is too small. */
export function pruneCandidates(messages: any[], limits: { protect: number; minimum: number }, pruned: ReadonlySet<string>): string[] {
  let turns = 0;
  let total = 0;
  let reclaim = 0;
  const found: string[] = [];
  const isTurn = turnStarts(messages);
  loop: for (let index = messages.length - 1; index >= 0; index--) {
    const message = messages[index];
    if (isTurn(message, index)) turns++;
    if (turns < 2 || !Array.isArray(message?.content)) continue;
    for (let part = message.content.length - 1; part >= 0; part--) {
      const item = message.content[part];
      if (item?.type !== "tool-result" || item.resultType === "error" || "error" in (item.result ?? {})) continue;
      if (KEEP_TOOLS.has(item.name) || !item.id) continue;
      if (pruned.has(item.id)) break loop;
      const size = estimate(resultText(item.result));
      total += size;
      if (total <= limits.protect) continue;
      // Replacing a short result with a longer note both loses evidence and
      // invalidates the cached prompt. Count only estimated net savings.
      const saved = size - estimate(PRUNED_OUTPUT);
      if (saved <= 0) continue;
      reclaim += saved;
      found.push(item.id);
    }
  }
  return reclaim > limits.minimum ? found : [];
}

/** Replace pruned tool results; nothing else changes. */
export function applyPruned(messages: any[], pruned: ReadonlySet<string>): any[] {
  if (!pruned.size) return messages;
  return messages.map((message) => {
    if (!Array.isArray(message?.content) || !message.content.some((item: any) => item?.type === "tool-result" && pruned.has(item.id))) return message;
    return withContent(message, message.content.map((item: any) =>
      item?.type === "tool-result" && pruned.has(item.id) ? { ...item, result: { type: "text", value: PRUNED_OUTPUT } } : item));
  });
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
