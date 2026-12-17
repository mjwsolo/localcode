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

/** Text parts of a tool result keep their text (bounded); media is dropped from older turns. */
function briefContent(items: any[], limit: number): any[] {
  return items.flatMap((item) => {
    if (item?.type === "text" && typeof item.text === "string") return [{ ...item, text: brief(item.text, limit) }];
    if (item?.type === "media" || item?.type === "file" || item?.type === "image") return [];
    return [item];
  });
}

function briefResult(part: any): any {
  const result = part.result;
  if (!result || typeof result !== "object") return part;
  if (part.resultType === "error" || "error" in result) {
    return { ...part, result: {
      ...result,
      ...(typeof result.error === "string" ? { error: brief(result.error, 400) } : {}),
      ...(result.error && typeof result.error === "object" && typeof result.error.message === "string"
        ? { error: { ...result.error, message: brief(result.error.message, 400) } } : {}),
      ...(Array.isArray(result.content) ? { content: briefContent(result.content, 800) } : {}),
    } };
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

/**
 * `before`: messages at or after this index are sent unchanged. Defaults to the latest user
 * turn. The v2 host passes a boundary that only moves when abbreviating would reclaim enough
 * (see leanBoundary), so earlier turns are not rewritten on every new user message: each
 * rewrite changes text the server already cached and forces it to re-read everything after it.
 */
export function leanMessages(messages: any[], workspaceContext = false, before?: number): any[] {
  const lastUser = messages.findLastIndex((message) => message?.role === "user");
  const keepFrom = before === undefined ? lastUser : Math.min(before, lastUser);
  return messages.map((message, index) => {
    if (!Array.isArray(message?.content)) return message;
    if (message.role === "user") {
      if (workspaceContext) return message;
      // Automatic workspace context is only ever added by LocalCode, as its own text part.
      const content = message.content.filter((part: any) =>
        !(part?.type === "text" && part.metadata?.localcode === true && WORKSPACE_BLOCK.test(part.text)));
      return content.length === message.content.length ? message : withContent(message, content);
    }
    // Keep all current-turn data, including tools needed to finish the task.
    if (index >= keepFrom) return message;
    if (message.role === "assistant") {
      return withContent(message, message.content.flatMap((part: any) => {
        if (part?.type === "reasoning") return [];
        // Explicitly loaded workflows and user decisions remain authoritative.
        if (part?.type !== "tool-call" || KEEP_TOOLS.has(part.name)) return [part];
        return [{ ...part, input: brief(part.input, 600) }];
      }));
    }
    if (message.role === "tool") {
      return withContent(message, message.content.map((part: any) =>
        part?.type !== "tool-result" || KEEP_TOOLS.has(part.name) ? part : briefResult(part)));
    }
    return message;
  });
}

const size = (value: any) => JSON.stringify(value ?? "").length;

/**
 * Where abbreviation should stop for this request. The boundary moves to the latest user
 * turn only when abbreviating the turns since the previous boundary would reclaim more than
 * `minimum` tokens; otherwise those turns stay as they were sent, so the cached prefix holds.
 */
export function leanBoundary(messages: any[], previous: number, minimum: number, workspaceContext = false): number {
  const lastUser = messages.findLastIndex((message) => message?.role === "user");
  if (lastUser <= previous) return Math.max(0, Math.min(previous, lastUser));
  const span = messages.slice(previous, lastUser);
  const closed = [...span, { role: "user", content: [] }];
  const asSent = leanMessages(closed, workspaceContext, 0);
  const abbreviated = leanMessages(closed, workspaceContext);
  const reclaim = Math.ceil((size(asSent) - size(abbreviated)) / 4);
  return reclaim > minimum ? lastUser : previous;
}

/**
 * Old tool output pruning (opencode v1's prune pass, with LocalCode's budget-aware limits).
 * Completed tool results older than the last two user turns are replaced by a short note once
 * they fall outside a protected window of recent output. A minimum reclaim keeps the cached
 * prefix from changing for small wins; outputs pruned once stay pruned.
 */
export const PRUNED_OUTPUT = "[Old tool result content cleared]";
const PRUNE_PROTECT = 40_000;
const PRUNE_MINIMUM = 20_000;
const PRUNE_PROTECTED_TOOLS = new Set(["skill"]);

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
  loop: for (let index = messages.length - 1; index >= 0; index--) {
    const message = messages[index];
    if (message?.role === "user") turns++;
    if (turns < 2 || !Array.isArray(message?.content)) continue;
    for (let part = message.content.length - 1; part >= 0; part--) {
      const item = message.content[part];
      if (item?.type !== "tool-result" || item.resultType === "error" || "error" in (item.result ?? {})) continue;
      if (PRUNE_PROTECTED_TOOLS.has(item.name)) continue;
      if (pruned.has(item.id)) break loop;
      const size = estimate(resultText(item.result));
      total += size;
      if (total <= limits.protect) continue;
      reclaim += size;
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
