/**
 * Files the model has read or written, and which of them changed on disk since.
 *
 * Claude Code's approach: remember the files the session looked at, and when one of them changes
 * outside the session (the user edits it between messages), tell the model at its next message,
 * with the file's current lines. Only those files are checked, one stat each, so the cost does not
 * grow with the size of the folder. Codex and opencode leave it to the model to read again.
 */
import { readFileSync, statSync } from "node:fs";
import { relative, resolve } from "node:path";

/** Absolute path -> modification time (ms) when the session last saw it. */
export type Seen = Record<string, number>;

const mtime = (path: string): number | undefined => {
  try { return statSync(path).mtimeMs; } catch { return undefined; }
};

/** The file a read or edit tool call names, absolute, or undefined. */
export function toolPath(args: any, directory: string): string | undefined {
  const path = [args?.path, args?.filePath, args?.file_path].find((v) => typeof v === "string" && v);
  return path ? resolve(directory, path) : undefined;
}

/** After the session's own step: remember `path` (when given) and take every remembered file's
 *  current time, so what the session's own tools changed is not reported back to it. */
export function refresh(seen: Seen, path?: string): Seen {
  const next: Seen = {};
  for (const file of path ? [...Object.keys(seen), path] : Object.keys(seen)) {
    const t = mtime(file);
    if (t !== undefined) next[file] = t;
  }
  return next;
}

/** Remembered files whose modification time moved since the session saw them. */
export function changedFiles(seen: Seen): string[] {
  return Object.entries(seen).filter(([file, t]) => { const now = mtime(file); return now !== undefined && now !== t; }).map(([file]) => file).sort();
}

export const CHANGED_HEADER = "FILES CHANGED ON DISK SINCE YOU LAST SAW THEM";

/** The note for the model: each changed file's current lines, numbered, while they fit in `maxTokens`
 *  (about four characters a token); a file that does not fit is named, to be read again. */
export function renderChanged(files: string[], directory: string, maxTokens: number): string {
  if (!files.length) return "";
  let room = Math.max(0, maxTokens) * 4;
  const parts: string[] = [];
  for (const file of files) {
    const name = relative(directory, file) || file;
    let text: string | undefined;
    try { text = readFileSync(file, "utf8"); } catch {}
    const body = text?.replace(/\n$/, "").split("\n").map((line, i) => `${i + 1}\t${line}`).join("\n");
    if (body !== undefined && body.length <= room) { room -= body.length; parts.push(`${name} (current):\n${body}`); }
    else parts.push(`${name} (too long to show here; read it again before relying on earlier output)`);
  }
  return `${CHANGED_HEADER} (edited outside this chat since you read or wrote them; where earlier messages differ, this is current):\n\n${parts.join("\n\n")}`;
}

/** Share of the session's context budget the note may use (the supervisor's measured budget, else the window). */
const BUDGET_SHARE = 16;
export function changedTokens(budget: number | undefined, ctx: number | undefined): number {
  const basis = budget && budget > 0 ? budget : ctx && ctx > 0 ? ctx : 0;
  return Math.floor(basis / BUDGET_SHARE);
}
