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
