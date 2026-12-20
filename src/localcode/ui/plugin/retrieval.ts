/**
 * Source retrieval for a question whose code changed since the session last worked on it.
 *
 * When the project's files change between two turns of a session (edited while it was closed, or beside
 * an open window), the model has the conversation but not the files as they are now, and answers from
 * the conversation. On held-out tasks (#272) with a file changed between the turns, the matching source
 * lines next to the question took correct answers from 0/18 to 17/18 on Qwen 3.6 and 0/9 to 8/9 on
 * Gemma 4 12B. With nothing changed they did harm: Qwen answered from the few lines shown instead of
 * reading the files (23/24 down to 12/24), and every turn of a headless `run --continue` read them
 * anew. So they are given only when a file they come from changed after the session's last step.
 *
 * The retrieval is lexical and cheap: the question's words (identifiers split at camelCase and
 * snake_case) are matched with BM25 against 12-line windows (8-line stride) of the project's text
 * files, the file path counting as part of each window, as in the study. In a git checkout the files
 * are first ranked with one `git grep` per word, so a large checkout is read best files first. Names
 * the chosen lines use but do not define (an imported constant) get their definition, from the files
 * read or the files beside the excerpts. No model, no index on disk. It is bounded by a share of the
 * session's context budget, and it is skipped when the question names nothing the project contains.
 *
 * The result rides on that user message (see chat.message in localcode.ts), stored with
 * it and sent identically in every later request, so the cached prefix never changes.
 */
import { execFile, spawnSync } from "node:child_process";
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
/** Files read in a git checkout, best ranked first (see rankedFiles). */
const MAX_CANDIDATES = 400;
const MAX_FILE_BYTES = 512 * 1024;
const MAX_SCAN_BYTES = 32 * 1024 * 1024;
const MAX_LINE_CHARS = 240;

const WINDOW = 12;
const STRIDE = 8;
/** The study's top five windows; overlapping ones in a file are merged. */
const TOP_WINDOWS = 5;
/** Definitions added for names the excerpts use but do not define. */
const MAX_NAMES = 40;
const DEFINITION_LINES = 8;
const MAX_NEIGHBOURS = 200;
/** The name a line defines: a declaration keyword and a name, or an assignment at the start of the line. */
const DECLARATION = /^\s*(?:export\s+)?(?:default\s+)?(?:pub(?:\([a-z]+\))?\s+)?(?:async\s+)?(?:const|let|var|def|function|func|class|type|interface|enum|struct|val|fn)\s+([A-Za-z_][A-Za-z0-9_]*)/;
const ASSIGNMENT = /^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]*)?=(?![=>])/;
const defName = (line: string): string | undefined => (DECLARATION.exec(line) ?? ASSIGNMENT.exec(line))?.[1];
const KEYWORDS = new Set(("and as assert async await break case catch class const continue def default del do elif else enum " +
  "except export extends false final finally for from func function go if import in interface is lambda let new nil none " +
  "not null or pass package private protected public raise return self static struct super switch this throw true try " +
  "type typeof undefined var void while with yield True False None Math JSON Object Array String Number Error console").split(" "));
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

function listFiles(root: string): { files: string[]; git: boolean } {
  const git = spawnSync("git", ["-C", root, "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
    { encoding: "utf8", timeout: 5_000, maxBuffer: 64 * 1024 * 1024 });
  let files: string[];
  const isGit = git.status === 0 && typeof git.stdout === "string";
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
  return {
    git: isGit,
    files: files
      .map((file) => file.split(sep).join("/"))
      .filter((file) => !file.split("/").some((part) => SKIP_DIRS.has(part)) && !BINARY.test(file) && !LOCKFILES.has(file.split("/").pop()!))
      .sort(),
  };
}

/** Search terms used at most, and how many `git grep` run at once: a pasted log has hundreds of words. */
export const MAX_TERMS = 32;
const GREPS_AT_ONCE = 8;

/** The question's terms, at most MAX_TERMS: those it starts and ends with (a question sits before or after
 *  what was pasted), then the longest of the rest, plain names before ones with digits (hashes, addresses). */
export function searchTerms(question: string): string[] {
  const all = queryTerms(question);
  if (all.length <= MAX_TERMS) return all;
  const known = new Set(all);
  const inOrder = [...new Set(tokens(question))].filter((term) => known.has(term));
  const ends = new Set([...inOrder.slice(0, 12), ...inOrder.slice(-12)]);
  const rest = inOrder.filter((term) => !ends.has(term))
    .sort((a, b) => Number(/\d/.test(a)) - Number(/\d/.test(b)) || b.length - a.length);
  return [...ends, ...rest.slice(0, MAX_TERMS - ends.size)].sort();
}

/** `git grep` in the project; resolves to its output, or "" on any failure (no match exits 1). */
function gitGrep(root: string, args: string[]): Promise<string> {
  return new Promise((done) => {
    execFile("git", ["-C", root, "-c", "grep.threads=4", "grep", "-I", "--untracked", "--no-color", ...args],
      { encoding: "utf8", timeout: 5_000, maxBuffer: 32 * 1024 * 1024 }, (error, stdout) => done(error && !stdout ? "" : String(stdout ?? "")));
  });
}

/**
 * In a git checkout, the files to read, best first: one `git grep` per term lists the files that hold
 * it, and a file scores the rarity (inverse file frequency) of each term it holds. Reading the whole
 * of a large checkout in path order could stop before the files that matter.
 */
async function rankedFiles(root: string, files: string[], terms: string[]): Promise<string[]> {
  const allowed = new Set(files);
  const lists: string[] = [];
  for (let i = 0; i < terms.length; i += GREPS_AT_ONCE) {
    lists.push(...await Promise.all(terms.slice(i, i + GREPS_AT_ONCE).map((term) => gitGrep(root, ["-l", "-i", "-F", "-e", term]))));
  }
  const score = new Map<string, number>();
  const pathTokens = files.map((file) => new Set(tokens(file.replace(/\.[A-Za-z0-9]+$/, ""))));
  lists.forEach((list, i) => {
    const hits = list.split("\n").filter((file) => allowed.has(file));
    const pathHits = files.filter((_, n) => pathTokens[n].has(terms[i]));
    const holding = new Set([...hits, ...pathHits]);
    if (!holding.size) return;
    const idf = Math.log(1 + files.length / holding.size);
    for (const file of holding) score.set(file, (score.get(file) ?? 0) + idf);
  });
  return [...score.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, MAX_CANDIDATES).map(([file]) => file);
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
export async function retrieve(root: string, question: string, maxTokens: number): Promise<Excerpt[]> {
  const terms = searchTerms(question);
  if (!terms.length || !(maxTokens > 0)) return [];
  const termSet = new Set(terms);
  const windows: Window[] = [];
  const sources = new Map<string, string[]>();
  const all = new Map<string, string[]>();   // every scanned file, for definitions
  let total = 0;      // every window scanned, matching or not (BM25's N)
  let chars = 0, counted = 0;   // window lengths, in characters, for BM25's average
  let scanned = 0;
  const listed = listFiles(root);
  const scan = listed.git ? await rankedFiles(root, listed.files, terms) : listed.files.slice(0, MAX_FILES);
  for (const file of scan) {
    const text = readText(join(root, file));
    if (text === undefined) continue;
    scanned += text.length;
    if (scanned > MAX_SCAN_BYTES) break;
    const lines = text.split("\n");
    if (lines.length > 1 && lines[lines.length - 1] === "") lines.pop();
    all.set(file, lines);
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

  // Names the excerpts use but do not define (an imported constant, a helper in another file): add
  // their definitions, so the shown code can be followed without guessing what they hold.
  const shown = (path: string, line: number) => merged.some((r) => r.path === path && line >= r.lo && line <= r.hi);
  const defined = new Set<string>();
  const used0: string[] = [];
  for (const range of merged) {
    const source = sources.get(range.path)!;
    for (let n = range.lo; n <= range.hi; n++) {
      const line = source[n - 1] ?? "";
      const def = defName(line);
      if (def) defined.add(def);
      for (const name of line.match(/[A-Za-z_][A-Za-z0-9_]*/g) ?? []) {
        // Identifiers only (camelCase, snake_case, CONSTANTS): a plain word is more often prose than a name.
        if (name.length >= 3 && /[A-Z_0-9]/.test(name.slice(1)) && !KEYWORDS.has(name) && !used0.includes(name)) used0.push(name);
      }
    }
  }
  const wanted = used0.filter((name) => !defined.has(name)).slice(0, MAX_NAMES);
  const definitions: { path: string; lo: number; hi: number }[] = [];
  if (wanted.length) {
    const want = new Set(wanted);
    const found = new Map<string, { path: string; lo: number; hi: number }>();
    // Where to look: the files already read, and the other files in the excerpts' folders (an imported
    // constant usually sits beside the code that uses it). Bounded, so a huge folder costs little.
    const folders = new Set(merged.map((range) => range.path.includes("/") ? range.path.slice(0, range.path.lastIndexOf("/")) : ""));
    const besides = listed.files.filter((file) => folders.has(file.includes("/") ? file.slice(0, file.lastIndexOf("/")) : "") && !all.has(file));
    for (const file of besides.slice(0, MAX_NEIGHBOURS)) {
      const text = readText(join(root, file));
      if (text === undefined) continue;
      const lines = text.split("\n");
      if (lines.length > 1 && lines[lines.length - 1] === "") lines.pop();
      all.set(file, lines);
    }
    const hits: { path: string; line: number; text: string }[] = [];
    const mention = new RegExp(`\\b(?:${wanted.join("|")})\\b`);
    for (const [path, lines] of all) lines.forEach((text, i) => { if (mention.test(text)) hits.push({ path, line: i + 1, text }); });
    hits.sort((a, b) => a.path.localeCompare(b.path) || a.line - b.line);
    for (const hit of hits) {
      const def = defName(hit.text);
      if (!def || !want.has(def) || found.has(def) || shown(hit.path, hit.line)) continue;
      const lines = all.get(hit.path)!;
      // The definition line and what follows it, when it opens a block, up to a blank line or a few lines.
      const i = hit.line - 1;
      let end = i;
      if (/[{(\[,]\s*$/.test(lines[i] ?? "")) while (end + 1 < lines.length && end - i < DEFINITION_LINES - 1 && lines[end + 1].trim()) end++;
      found.set(def, { path: hit.path, lo: i + 1, hi: end + 1 });
    }
    for (const name of wanted) {
      const range = found.get(name);
      if (!range) continue;
      const near = definitions.find((r) => r.path === range.path && range.lo <= r.hi + 2 && range.hi >= r.lo - 2);
      if (near) { near.lo = Math.min(near.lo, range.lo); near.hi = Math.max(near.hi, range.hi); }
      else definitions.push({ ...range });
      if (!sources.has(range.path)) sources.set(range.path, all.get(range.path)!);
    }
  }

  const out: Excerpt[] = [];
  let used = 0;
  for (const range of [...merged, ...definitions]) {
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

/** Whether any file the excerpts come from changed on disk after `at` (ms). The change time, not the
 *  modification time: moving or copying a file into place can keep an old modification time. */
export function changedSince(root: string, excerpts: Excerpt[], at: number): boolean {
  return [...new Set(excerpts.map((excerpt) => excerpt.path))].some((path) => {
    try { return Math.floor(statSync(join(root, path)).ctimeMs) > at; } catch { return false; }
  });
}

export const EXCERPTS_HEADER = "CURRENT PROJECT SOURCE FOR THIS QUESTION";

/** The excerpts as one text part for the user message. Empty when there are none. */
export function renderExcerpts(excerpts: Excerpt[]): string {
  if (!excerpts.length) return "";
  const body = excerpts.map((excerpt) => `${excerpt.path} (lines ${excerpt.lo}-${excerpt.hi}):\n${excerpt.lines.join("\n")}`).join("\n\n");
  return `${EXCERPTS_HEADER} (files changed on disk since your last step, so LocalCode read these lines from disk just now, matched to the question's words. Earlier messages may describe an older version of these files; where they differ, these lines are current. Other relevant code may not be shown):\n\n${body}`;
}

/** Tokens the excerpts may use: a share of the session's context budget (the supervisor's measured budget, else the window). */
export function retrievalTokens(budget: number | undefined, ctx: number | undefined): number {
  const basis = budget && budget > 0 ? budget : ctx && ctx > 0 ? ctx : 0;
  return Math.floor(basis / BUDGET_SHARE);
}
