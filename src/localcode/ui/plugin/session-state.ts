/**
 * Per-session state the plugin keeps on disk, beside the workspace state in the project's
 * `.localcode-agent` folder. A headless `run` is one process per turn and a user may close
 * and reopen the UI mid-session, so anything that must outlive a turn (open todos, the date
 * the session started) lives here rather than in memory.
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export type SessionTodo = { content: string; status: string; priority?: string; id?: string };
export type SessionState = { todos?: SessionTodo[]; date?: string };

export const stateDir = (directory: string) => join(directory, ".localcode-agent");
const statePath = (directory: string, sessionID: string) =>
  join(stateDir(directory), `session-${sessionID.replace(/[^A-Za-z0-9_-]/g, "_")}.json`);

export function loadSession(directory: string, sessionID: string): SessionState {
  try {
    const value = JSON.parse(readFileSync(statePath(directory, sessionID), "utf8"));
    return value && typeof value === "object" ? value : {};
  } catch {
    return {};
  }
}

/** Merge `patch` into the session's saved state. Failures are silent: state is an aid, never a gate. */
export function saveSession(directory: string, sessionID: string, patch: SessionState): void {
  try {
    mkdirSync(stateDir(directory), { recursive: true });
    writeFileSync(statePath(directory, sessionID), JSON.stringify({ ...loadSession(directory, sessionID), ...patch }));
  } catch {}
}

/** The date line the runtime puts in the system prompt. It changes every day, so it is moved out of the cached prefix. */
export const DATE_LINE = /^Today's date: [^\n]*\n?\n?/m;

/** "Thu Dec 17 2026", the runtime's own format (Date.toDateString). */
export const today = () => new Date().toDateString();

/** The date a session started, recorded the first time it is asked for and fixed after that. */
export function sessionDate(directory: string, sessionID: string): string {
  const saved = loadSession(directory, sessionID).date;
  if (saved) return saved;
  const date = today();
  saveSession(directory, sessionID, { date });
  return date;
}

/**
 * The runtime's own key-value store for plugins (`ctx.storage`). It lives with the sessions in the
 * user's data folder, not in the project, so what the user typed is never written into their repository.
 */
export type KeyValue = { get(key: string): Promise<unknown>; set(key: string, value: unknown): Promise<void> };

const saidKey = (sessionID: string) => `said:${sessionID}`;
const keptKey = (sessionID: string) => `said-kept:${sessionID}`;

export type KeyStore = KeyValue & {
  remove(key: string): Promise<void>;
  scan(options: { prefix: string; after?: string; limit?: number }): Promise<{ entries: { key: string }[]; next?: string }>;
};

/** Drop a session's record: the user deleted the session, so what they typed there goes too. */
export async function forgetUserRecord(store: KeyStore | undefined, sessionID: string): Promise<void> {
  if (!store || !sessionID) return;
  try { await store.remove(saidKey(sessionID)); await store.remove(keptKey(sessionID)); } catch {}
}

/** Records of sessions deleted while no LocalCode process was running. */
export async function sweepUserRecords(store: KeyStore | undefined, exists: (sessionID: string) => Promise<boolean>): Promise<void> {
  if (!store) return;
  try {
    let after: string | undefined;
    do {
      const page = await store.scan({ prefix: "said:", after, limit: 100 });
      for (const entry of page.entries) {
        const sessionID = entry.key.slice("said:".length);
        if (!(await exists(sessionID))) await forgetUserRecord(store, sessionID);
      }
      after = page.next;
    } while (after !== undefined);
  } catch {}
}

/** Messages kept per session; the record shows at most a share of the context anyway. */
const SAID_MAX = 200;

/** Keep what the user typed, word for word. LocalCode's own nudges are not recorded. Failures are silent. */
export async function recordUserText(store: KeyValue | undefined, sessionID: string, text: string): Promise<void> {
  const said = text.trim();
  if (!store || !sessionID || !said) return;
  try {
    const saved = await store.get(saidKey(sessionID));
    const list = Array.isArray(saved) ? saved.filter((item): item is string => typeof item === "string") : [];
    if (list.at(-1) === said) return;
    // The first message usually sets the task up; it stays when old ones are dropped.
    const next = [...list, said];
    await store.set(saidKey(sessionID), next.length > SAID_MAX ? [next[0], ...next.slice(-(SAID_MAX - 1))] : next);
  } catch {}
}

const CHECKPOINT = "<conversation-checkpoint>";

/** Characters the record may take: a tenth of the model's input budget (tokens, about 4 characters each). */
export function userRecordLimit(inputBudget: number): number {
  // Unknown budget (a provider that reports none): the share of a 32K-token window.
  const tokens = Number.isFinite(inputBudget) && inputBudget > 0 ? inputBudget : 32_768;
  return Math.floor(tokens * 0.1) * 4;
}

const textOf = (message: any): string =>
  typeof message?.content === "string" ? message.content
    : Array.isArray(message?.content) ? message.content.map((part: any) => (part?.type === "text" && typeof part.text === "string" ? part.text : "")).join("\n")
    : "";

// Placed before the checkpoint, so the checkpoint's own latest exchange stays the last thing the model reads. An
// earlier wording ("They are not new requests") after the checkpoint made Gemma 4 treat the request it was in the
// middle of as finished ("What would you like me to do?") after a compaction mid-turn.
const RECORD_HEAD = "Earlier messages from the user in this session, word for word, oldest first, kept because the summary below " +
  "can leave details out. Facts, values and rules in them still apply unless the user changed them later. " +
  "For what to do now, follow the summary and the most recent request.";

/** Shorten one message to `limit` characters, keeping its start and end. */
function clip(text: string, limit: number): string {
  if (text.length <= limit) return text;
  const head = Math.ceil(limit * 0.7);
  return `${text.slice(0, head)} [... ${text.length - limit} characters left out ...] ${text.slice(text.length - (limit - head))}`;
}

/**
 * The record text for messages the request no longer carries, within `maxChars`. Each message is
 * capped at a quarter of the room; past the room the first message and the newest ones are kept.
 */
export function renderUserRecord(said: readonly string[], maxChars: number): string {
  if (!said.length || maxChars <= RECORD_HEAD.length) return "";
  const room = maxChars - RECORD_HEAD.length;
  const items = said.map((text) => clip(text, Math.max(200, Math.floor(room / 4))));
  const line = (text: string, i: number) => `[${i + 1}] ${text}`;
  const size = (lines: string[]) => lines.reduce((n, l) => n + l.length + 1, 0);
  let kept = items.map(line);
  if (size(kept) > room) {
    const first = line(items[0], 0);
    const newest: string[] = [];
    for (let i = items.length - 1; i > 0; i--) {
      const next = line(items[i], i);
      if (size([first, ...newest, next]) + 60 > room) break;
      newest.unshift(next);
    }
    const left = items.length - 1 - newest.length;
    kept = [first, ...(left ? [`[${left} message(s) left out here]`] : []), ...newest];
  }
  return `${RECORD_HEAD}\n${kept.join("\n")}`;
}

/** Whether the request starts from a compaction checkpoint. */
export const startsFromCheckpoint = (messages: any[]): boolean =>
  textOf(messages.find((message) => message?.role === "user")).startsWith(CHECKPOINT);

/**
 * After a compaction the conversation starts with a model-written summary, and a summary can drop
 * what the user said: weaker models left out a port or a rule the user had asked them to remember.
 * The user's own messages that the request no longer carries ride, word for word, at the start of
 * the checkpoint message (the first user message), ahead of the summary and its latest exchange. The text is fixed the first time a checkpoint is sent
 * and stored with the session, so every later request, and the next summary request, sends the
 * same bytes and the cached prefix holds; a new checkpoint gets a new record.
 */
export async function withUserRecord(messages: any[], store: KeyValue | undefined, sessionID: string, maxChars: number): Promise<any[]> {
  const first = messages.findIndex((message) => message?.role === "user");
  if (!store || first < 0) return messages;
  const checkpoint = messages[first];
  const text = textOf(checkpoint);
  if (!text.startsWith(CHECKPOINT)) return messages;
  const id = String(checkpoint.id ?? text.slice(0, 4000));
  let record: string;
  try {
    const kept = (await store.get(keptKey(sessionID))) as { id?: unknown; text?: unknown } | undefined;
    if (kept && kept.id === id && typeof kept.text === "string") record = kept.text;
    else {
      const saved = await store.get(saidKey(sessionID));
      const said = Array.isArray(saved) ? saved.filter((item): item is string => typeof item === "string") : [];
      const carried = messages.map(textOf).join("\n");
      record = renderUserRecord(said.filter((item) => !carried.includes(item)), maxChars);
      await store.set(keptKey(sessionID), { id, text: record });
    }
  } catch {
    return messages;
  }
  if (!record) return messages;
  const content = typeof checkpoint.content === "string" ? [{ type: "text", text: checkpoint.content }] : [...(checkpoint.content ?? [])];
  const copy = Object.assign(Object.create(Object.getPrototypeOf(checkpoint)), checkpoint,
    { content: [{ type: "text", text: `${record}\n\n`, metadata: { localcode: true } }, ...content] });
  return messages.map((item, index) => (index === first ? copy : item));
}
