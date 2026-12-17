/**
 * Source retrieval for a reopened session.
 *
 * When a session with earlier turns is picked up by a new UI process (`--continue`, picking an old
 * session, every turn of a headless `run --session`), the model has the conversation but not the
 * files as they are now. Asked about the code, it tends to answer from what the history said, which
 * may be stale or partial, instead of rereading. A study of exactly this (#272) found that putting
 * the matching source lines next to the reopened question took exact answers from 3/12 to 11/12 on
 * Qwen 3.6 and from 2/12 to 12/12 on Gemma 4 12B.
 *
 * The retrieval is lexical and cheap: the question's words (identifiers split at camelCase and
 * snake_case) are matched with BM25 against 12-line windows (8-line stride) of the project's text
 * files, the file path counting as part of each window, as in the study. No model, no index on
 * disk. It is bounded by a share of the session's context budget, and it is skipped when the
 * question names nothing the project contains.
 *
 * The result rides on the reopened user message (see chat.message in localcode.ts), stored with
 * it and sent identically in every later request, so the cached prefix never changes.
 */
import { spawnSync } from "node:child_process";
import { closeSync, openSync, readSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, sep } from "node:path";

const STOP = new Set((
  "a an and are as at be been by can could did do does doing for from had has have how i if in into is it its me my " +
  "no not now of on or our please should so than that the their them then there these they this those to too us " +
  "was we were what when where which while who whom why will with would you your yes also just about after before " +
  "again here tell show give explain answer reply single exact exactly only alone one any all some each per " +
  "file files code line lines project repo repository function method class value number integer"
).split(" "));

/** Directories that hold dependencies, builds or state, never the project's own source. */
const SKIP_DIRS = new Set([
  "node_modules", ".git", "dist", "build", "target", ".venv", "venv", "__pycache__", ".opencode", ".localcode-agent",
  ".next", ".nuxt", ".svelte-kit", "coverage", ".cache", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
  "vendor", "Pods", "DerivedData", ".gradle", ".idea", ".vscode",
]);
const BINARY = /\.(png|jpe?g|gif|webp|bmp|ico|icns|tiff?|pdf|zip|gz|tgz|bz2|xz|zst|7z|rar|jar|war|class|o|a|so|dylib|dll|exe|bin|wasm|woff2?|ttf|otf|eot|mp[34]|m4a|wav|flac|ogg|mov|avi|mkv|webm|sqlite3?|db|gguf|safetensors|pt|pth|onnx|npy|npz|pkl|parquet|arrow|lock|min\.js|min\.css|map|svg|pyc)$/i;
const LOCKFILES = new Set(["package-lock.json", "yarn.lock", "pnpm-lock.yaml", "bun.lockb", "bun.lock", "Cargo.lock", "poetry.lock", "uv.lock", "Gemfile.lock", "composer.lock", "go.sum"]);

/** Limits on the scan, so a huge checkout costs a bounded, predictable amount of time. */
const MAX_FILES = 20_000;
const MAX_FILE_BYTES = 512 * 1024;
const MAX_SCAN_BYTES = 32 * 1024 * 1024;
const MAX_LINE_CHARS = 240;

const WINDOW = 12;
const STRIDE = 8;
/** The study's top five windows; overlapping ones in a file are merged. */
const TOP_WINDOWS = 5;
/** Share of the session's context budget the excerpts may use. */
export const BUDGET_SHARE = 16;

export type Excerpt = { path: string; lo: number; hi: number; lines: string[] };

/** Words and identifiers, lower-cased; `padEnd` gives `pad`, `end` and `padend`, `max_width` gives `max`, `width`, `max_width`. */
export function tokens(text: string): string[] {
  const out: string[] = [];
  for (const raw of text.match(/[A-Za-z0-9_]+/g) ?? []) {
    const whole = raw.toLowerCase();
    const parts = raw.replace(/([a-z0-9])([A-Z])/g, "$1 $2").replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2").split(/[\s_]+/)
      .map((part) => part.toLowerCase()).filter(Boolean);
    out.push(...parts);
    if (parts.length > 1) out.push(whole.replace(/^_+|_+$/g, ""));
  }
  return out;
}

/** The question's search terms: distinct, not stop words, at least two characters, not bare numbers. */
export function queryTerms(question: string): string[] {
  return [...new Set(tokens(question))].filter((term) => term.length >= 2 && !STOP.has(term) && !/^\d+$/.test(term)).sort();
}

function listFiles(root: string): string[] {
  const git = spawnSync("git", ["-C", root, "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
    { encoding: "utf8", timeout: 5_000, maxBuffer: 64 * 1024 * 1024 });
  let files: string[];
  if (git.status === 0 && typeof git.stdout === "string") {
    files = git.stdout.split("\0").filter(Boolean);
  } else {
    files = [];
    const stack = [""];
    while (stack.length && files.length < MAX_FILES) {
      const dir = stack.pop()!;
      let entries: { name: string; isDirectory(): boolean; isFile(): boolean }[] = [];
      try { entries = readdirSync(join(root, dir), { withFileTypes: true }); } catch { continue; }
      for (const entry of entries) {
        const rel = dir ? `${dir}/${entry.name}` : entry.name;
        if (entry.isDirectory()) { if (!SKIP_DIRS.has(entry.name)) stack.push(rel); }
        else if (entry.isFile()) files.push(rel);
      }
    }
  }
  return files
    .map((file) => file.split(sep).join("/"))
    .filter((file) => !file.split("/").some((part) => SKIP_DIRS.has(part)) && !BINARY.test(file) && !LOCKFILES.has(file.split("/").pop()!))
    .sort()
    .slice(0, MAX_FILES);
}

function readText(path: string): string | undefined {
  let size = 0;
  try { const st = statSync(path); if (!st.isFile()) return undefined; size = st.size; } catch { return undefined; }
  if (!size || size > MAX_FILE_BYTES) return undefined;
  try {
    const fd = openSync(path, "r");
    const head = Buffer.alloc(Math.min(size, 8192));
    try { readSync(fd, head, 0, head.length, 0); } finally { closeSync(fd); }
    if (head.includes(0)) return undefined;
    return readFileSync(path, "utf8");
  } catch {
    return undefined;
  }
}

type Window = { path: string; lo: number; hi: number; tf: Map<string, number>; len: number };

/**
 * The windows of the project's current source that best match `question`, merged per file, in rank
 * order, within `maxTokens` (estimated at four characters a token). Empty when nothing matches well
 * enough: the best window has to contain at least two of the question's terms (one, for a question
 * with a single term).
 */
export function retrieve(root: string, question: string, maxTokens: number): Excerpt[] {
  const terms = queryTerms(question);
  if (!terms.length || !(maxTokens > 0)) return [];
  const termSet = new Set(terms);
  const windows: Window[] = [];
  const sources = new Map<string, string[]>();
  let total = 0;      // every window scanned, matching or not (BM25's N)
  let chars = 0, counted = 0;   // window lengths, in characters, for BM25's average
  let scanned = 0;
  for (const file of listFiles(root)) {
    const text = readText(join(root, file));
    if (text === undefined) continue;
    scanned += text.length;
    if (scanned > MAX_SCAN_BYTES) break;
    const lines = text.split("\n");
    if (lines.length > 1 && lines[lines.length - 1] === "") lines.pop();
    const count = Math.max(1, Math.ceil(Math.max(0, lines.length - WINDOW) / STRIDE) + 1);
    total += count;
    const lowerText = text.toLowerCase();
    const pathTf = new Map<string, number>();
    // The path counts as part of each window, without the file's extension (".md" would match every Markdown file).
    for (const word of tokens(file.replace(/\.[A-Za-z0-9]+$/, ""))) if (termSet.has(word)) pathTf.set(word, (pathTf.get(word) ?? 0) + 1);
    if (!pathTf.size && !terms.some((term) => lowerText.includes(term))) {
      // No match: the file still counts toward the average window length (in characters).
      chars += text.length + Math.min(WINDOW, lines.length) * file.length;
      counted += count;
      continue;
    }
    sources.set(file, lines);
    // Per line: its matching terms (only lines that contain a term are tokenized).
    const lower = lowerText.split("\n");
    const lineTf: (Map<string, number> | undefined)[] = lower.map((line, n) => {
      if (!terms.some((term) => line.includes(term))) return undefined;
      const tf = new Map<string, number>();
      for (const word of tokens(lines[n])) if (termSet.has(word)) tf.set(word, (tf.get(word) ?? 0) + 1);
      return tf.size ? tf : undefined;
    });
    for (let start = 0; start < lines.length; start += STRIDE) {
      const end = Math.min(lines.length, start + WINDOW);
      const tf = new Map(pathTf);
      let len = file.length;
      for (let n = start; n < end; n++) {
        len += lines[n].length + 1;
        const own = lineTf[n];
        if (own) for (const [term, freq] of own) tf.set(term, (tf.get(term) ?? 0) + freq);
      }
      chars += len;
      counted += 1;
      if (tf.size) windows.push({ path: file, lo: start + 1, hi: end, tf, len });
      if (end >= lines.length) break;
    }
  }
  const matched = windows;
  if (!matched.length) return [];
  const df = new Map<string, number>();
  for (const window of matched) for (const term of window.tf.keys()) df.set(term, (df.get(term) ?? 0) + 1);
  const avg = chars / Math.max(1, counted) || 1;
  const k1 = 1.2, b = 0.75;
  const scored = matched.map((window) => {
    let score = 0;
    for (const [term, freq] of window.tf) {
      const n = df.get(term)!;
      const idf = Math.log(1 + (total - n + 0.5) / (n + 0.5));
      score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * window.len / avg));
    }
    return { window, score };
  }).sort((x, y) => y.score - x.score || x.window.path.localeCompare(y.window.path) || x.window.lo - y.window.lo);
  if (scored[0].window.tf.size < Math.min(2, terms.length)) return [];

  // Merge the top windows that overlap or touch within a file; keep rank order of first appearance.
  const merged: { path: string; lo: number; hi: number }[] = [];
  // Windows that score far below the best one matched a passing word, not the question.
  const kept = scored.slice(0, TOP_WINDOWS).filter(({ score }) => score >= scored[0].score / 3);
  for (const { window } of kept) {
    const near = merged.find((item) => item.path === window.path && window.lo <= item.hi + 1 && window.hi >= item.lo - 1);
    if (near) { near.lo = Math.min(near.lo, window.lo); near.hi = Math.max(near.hi, window.hi); }
    else merged.push({ path: window.path, lo: window.lo, hi: window.hi });
  }
  // A second pass: merging can make two kept ranges touch.
  for (let i = 0; i < merged.length; i++) {
    for (let j = merged.length - 1; j > i; j--) {
      const a = merged[i], c = merged[j];
      if (a.path === c.path && c.lo <= a.hi + 1 && c.hi >= a.lo - 1) { a.lo = Math.min(a.lo, c.lo); a.hi = Math.max(a.hi, c.hi); merged.splice(j, 1); }
    }
  }

  const out: Excerpt[] = [];
  let used = 0;
  for (const range of merged) {
    const source = sources.get(range.path)!;
    const lines: string[] = [];
    let cost = Math.ceil((range.path.length + 24) / 4);
    for (let n = range.lo; n <= range.hi; n++) {
      const raw = source[n - 1] ?? "";
      const line = `${n}: ${raw.length > MAX_LINE_CHARS ? raw.slice(0, MAX_LINE_CHARS) + " ..." : raw}`;
      const lineCost = Math.ceil((line.length + 1) / 4);
      if (used + cost + lineCost > maxTokens) break;
      lines.push(line);
      cost += lineCost;
    }
    if (!lines.length) break;
    out.push({ path: range.path, lo: range.lo, hi: range.lo + lines.length - 1, lines });
    used += cost;
    if (lines.length < range.hi - range.lo + 1) break;
  }
  return out;
}

export const EXCERPTS_HEADER = "CURRENT PROJECT SOURCE FOR THIS QUESTION";

/** The excerpts as one text part for the user message. Empty when there are none. */
export function renderExcerpts(excerpts: Excerpt[]): string {
  if (!excerpts.length) return "";
  const body = excerpts.map((excerpt) => `${excerpt.path} (lines ${excerpt.lo}-${excerpt.hi}):\n${excerpt.lines.join("\n")}`).join("\n\n");
  return `${EXCERPTS_HEADER} (this session was reopened, so LocalCode read these lines from disk just now, matched to the question's words. Earlier messages may describe an older version of these files; where they differ, these lines are current. Other relevant code may not be shown):\n\n${body}`;
}

/** Tokens the excerpts may use: a share of the session's context budget (the supervisor's measured budget, else the window). */
export function retrievalTokens(budget: number | undefined, ctx: number | undefined): number {
  const basis = budget && budget > 0 ? budget : ctx && ctx > 0 ? ctx : 0;
  return Math.floor(basis / BUDGET_SHARE);
}
