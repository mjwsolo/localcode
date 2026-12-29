/**
 * The `localcode` tool: LocalCode changed by asking for it. One small tool, because its schema is
 * part of every request. MCP servers and skills are saved where /mcps and /skills save them (the
 * runtime watches those files, so a change applies without a restart). The thinking level and
 * every other menu belong to the window, which is asked over RPC.
 *
 * Text the model reads (a web page, an email) can ask for things too. Whatever adds abilities or
 * removes something, and auto-accepting permissions, asks the person first. The shell sandbox
 * is never changed here, only its menu is opened.
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, writeFileSync } from "fs";
import { homedir } from "os";
import { basename, dirname, join } from "path";

const ACTIONS = ["status", "mcp_on", "mcp_off", "mcp_add", "mcp_remove", "skill_on", "skill_off", "thinking", "model", "permissions", "open"] as const;
type Action = (typeof ACTIONS)[number];
export type ControlInput = { action: Action; name?: string; value?: string };

export const CONTROL_DESCRIPTION =
  "Control LocalCode: MCPs, skills, thinking, model, permissions (ask/auto), menus. status: names, tok/s, context use.";

export const ControlSchema = {
  type: "object",
  properties: {
    action: { type: "string", enum: [...ACTIONS] },
    name: { type: "string" },
    value: { type: "string", description: "mcp_add: command or URL" },
  },
  required: ["action"],
} as const;

type Json = Record<string, any>;
const isObject = (value: unknown): value is Json => !!value && typeof value === "object" && !Array.isArray(value);

export const configDir = () => process.env.OPENCODE_CONFIG_DIR || join(process.env.XDG_CONFIG_HOME || join(homedir(), ".config"), "localcode-agent");
const configFile = (dir: string) => ["localcode.json", "localcode.jsonc"].map((name) => join(dir, name)).find(existsSync) ?? join(dir, "localcode.json");

function readJson(file: string): Json {
  if (!existsSync(file)) return {};
  let data: unknown;
  try { data = Bun.JSONC.parse(readFileSync(file, "utf8")); } catch { data = undefined; }
  if (!isObject(data)) throw new Error(`${basename(file)} is not valid JSON. Nothing was changed.`);
  return data;
}
function writeJson(file: string, data: Json) {
  mkdirSync(dirname(file), { recursive: true });
  const tmp = join(dirname(file), `.${basename(file)}.${process.pid}.tmp`);
  writeFileSync(tmp, JSON.stringify(data, null, 2) + "\n", { mode: 0o600 });
  renameSync(tmp, file);
}

/** The object that holds the servers: `mcp.<name>`, or `mcp.servers.<name>`. */
function holder(config: Json, name: string): Json | undefined {
  if (!isObject(config.mcp)) return;
  if (name !== "servers" && name !== "timeout" && isObject(config.mcp[name])) return config.mcp;
  if (isObject(config.mcp.servers) && isObject(config.mcp.servers[name])) return config.mcp.servers;
}

/** A command line as arguments. Quotes group words; nothing is expanded and no shell runs it. */
export function splitCommand(line: string): string[] {
  const out: string[] = [];
  for (const match of line.matchAll(/(?:"((?:[^"\\]|\\.)*)"|'([^']*)'|((?:[^\s"'\\]|\\.)+))(\s*)/g)) {
    const part = match[1] !== undefined ? match[1].replace(/\\(.)/g, "$1") : match[2] ?? match[3].replace(/\\(.)/g, "$1");
    const joined = out.length && (match as any).index > 0 && !/\s/.test(line[(match as any).index - 1]);
    if (joined) out[out.length - 1] += part;
    else out.push(part);
  }
  return out;
}

export function mcpSpec(value: string): Json {
  const text = value.trim();
  if (/^https?:\/\//i.test(text)) {
    const url = new URL(text);
    if (url.protocol === "http:" && !["localhost", "127.0.0.1", "[::1]"].includes(url.hostname)) throw new Error("Use an https URL.");
    return { type: "remote", url: url.href, enabled: true };
  }
  const command = splitCommand(text);
  if (!command.length) throw new Error("mcp_add needs value: a command or https URL.");
  return { type: "local", command, enabled: true };
}

export type InstalledModel = { alias: string; title: string; group: string; filename: string; memory_gb?: number; fit?: string };
export type InstalledModels = { current?: string; models: InstalledModel[]; ctx?: number | null;
  speed?: { write?: number | null; read?: number | null; last?: number | null; replies?: number } | null };

/** A downloaded model with what it takes on this Mac. */
const modelFacts = (m: InstalledModel, current?: string) => {
  const facts = [m.alias === current ? "loaded" : "", m.fit === "too_big" ? "too big for this Mac" : m.memory_gb ? `${m.memory_gb} GB of memory` : "",
    m.fit === "split" ? "partly on the CPU, slower" : ""].filter(Boolean);
  return m.alias + (facts.length ? ` (${facts.join(", ")})` : "");
};

/** What the service measured of the loaded model's own replies, or plainly that there is nothing yet. */
function speedFacts({ current, speed, ctx }: InstalledModels): string[] {
  if (!current) return ["Speed: nothing measured, because no model is loaded."];
  const middle = [speed?.write ? `writes ${speed.write}` : "", speed?.read ? `reads ${speed.read}` : ""].filter(Boolean).join(", ");
  const based = speed?.write && speed.replies ? ` (writing: middle of ${speed.replies} ${speed.replies === 1 ? "reply" : "replies"} since it loaded)` : "";
  return [
    middle ? `Measured speed of ${current}: ${middle} tokens a second${based}`
      : `Speed of ${current}: ${speed?.last ? "no typical speed yet, its replies were too short" : "not measured yet, it has not finished a reply long enough to time"}.`,
    ...(speed?.last ? [`Last reply: ${speed.last} tokens a second`] : []),
    ...(ctx ? [`Context limit of a chat: ${ctx} tokens`] : []),
  ];
}

type Counted = { type: string; status?: string; tokens?: { input?: number; output?: number; reasoning?: number; cache?: { read?: number; write?: number } } };
/** How full a chat is, from its messages newest first. A summary makes the counts before it old. */
export function chatSize(messages: readonly Counted[]): string {
  const last = messages.find((m) => (m.type === "assistant" && m.tokens) || (m.type === "compaction" && m.status === "completed"));
  const t = last?.type === "assistant" ? last.tokens : undefined;
  const used = t ? (t.input ?? 0) + (t.output ?? 0) + (t.reasoning ?? 0) + (t.cache?.read ?? 0) + (t.cache?.write ?? 0) : 0;
  return used ? `This chat (shown in LocalCode) uses: ${used} tokens` : "This chat (shown in LocalCode): size not measured yet";
}

export type ControlHost = {
  servers(): Promise<{ name: string; status: string; error?: string }[]>;
  skills(): string[];
  /** Rejects when the person says no. */
  ask(what: string): Promise<void>;
  /** Ask the window that shows this session; undefined when no window answers (a headless run). */
  window(request: { open?: string; thinking?: string; info?: boolean; model?: InstalledModel }): Promise<{ ok: boolean; message: string } | undefined>;
  models(facts?: boolean): Promise<InstalledModels>;
  /** Start loading a downloaded model; resolves with what to tell the model that asked. */
  switchModel(model: InstalledModel): Promise<string>;
  computerUse(on: boolean): Promise<void>;
  dir?: string;
};

/** Set by `localcode mcp serve`: its client can ask the person itself, and `confirmed` is the question they said yes to. */
export type Outside = { confirm?: string; confirmed?: string };
/** The question another app has to put to the person before the same request may go through. */
export class NeedsConfirm extends Error { constructor(readonly what: string) { super(`Needs the person's yes: ${what}`); } }
/** Ask in the app the person is already in when it can, else here. A yes counts for exactly the question it answered. */
export const askOutside = (request: Outside, here: ControlHost["ask"]): ControlHost["ask"] => async (what) => {
  if (request.confirmed === what) return;
  if (request.confirm === "client") throw new NeedsConfirm(what);
  return here(what);
};

const LEVELS = ["off", "on", "minimal", "low", "medium", "high", "xhigh", "max"];
const NO_WINDOW = "LocalCode is not open here. Use model to open it.";
/** What the window's side says when it is open but did not answer in time (not the same as not being open). */
export const SLOW_WINDOW = "LocalCode's window did not answer in time. Try again.";

const permissionsNow = (cli: string) => `Permissions: ${readJson(cli).session?.permissions === "autoaccept" ? "auto" : "ask"}`;

export async function control(input: ControlInput, host: ControlHost): Promise<string> {
  const dir = host.dir ?? configDir();
  const file = configFile(dir);
  const cli = join(dir, "cli.json");
  const name = (input.name ?? "").trim();
  const action = input.action;
  if (!ACTIONS.includes(action)) throw new Error(`Unknown action. Use one of: ${ACTIONS.join(", ")}.`);
  // Without a name these three are a question, not a change: say what is set now.
  if (!name && action === "model") {
    const { current, models } = await host.models();
    const loaded = models.find((m) => m.alias === current);
    const source = loaded?.group.startsWith("hf:") ? `, from huggingface.co/${loaded.group.slice(3)}` : "";
    return `Loaded: ${loaded ? `${loaded.title || loaded.alias} (${loaded.alias}${source})` : current ?? "none"}\nDownloaded: ${models.map((m) => m.alias).join(", ") || "none"}`;
  }
  if (!name && action === "thinking") return (await host.window({ info: true }))?.message.split("\n")[0] ?? `Thinking: ${readJson(cli).session?.reasoning ?? "off"}`;
  if (!name && action === "permissions") return permissionsNow(cli);
  if (action !== "status" && !name) throw new Error(`${action} needs a name. Use status to see them.`);

  if (action === "status") {
    const off = new Set<string>(readJson(cli).session?.disabled_skills ?? []);
    const servers = await host.servers();
    const skills = host.skills();
    const [info, loaded] = [await host.window({ info: true }), await host.models(true)];
    const { current, models } = loaded;
    return [
      `MCPs: ${servers.map((s) => `${s.name} (${s.status}${s.error ? ": " + s.error.slice(0, 120) : ""})`).join(", ") || "none"}`,
      `Skills: ${skills.map((s) => `${s} (${off.has(s) ? "off" : "on"})`).join(", ") || "none"}`,
      `Models: ${models.map((m) => modelFacts(m, current)).join(", ") || "none"}`,
      ...speedFacts(loaded),
      ...(info ? [] : [`Thinking: ${readJson(cli).session?.reasoning ?? "off"}`]),
      permissionsNow(cli),
      info?.message ?? NO_WINDOW,
    ].join("\n");
  }

  if (action === "thinking") {
    const result = await host.window({ thinking: name });
    if (result && !result.ok) throw new Error(result.message);
    // Saved as /thinking saves it, so new chats and the next start use it; with no window that is all there is.
    const wanted = /^default$/i.test(name) ? "off" : name.toLowerCase();
    if (!LEVELS.includes(wanted)) throw new Error(`Levels: ${LEVELS.join(", ")}.`);
    const data = readJson(cli);
    writeJson(cli, { ...data, session: { ...(isObject(data.session) ? data.session : {}), reasoning: wanted } });
    return result?.message ?? `Saved Thinking: ${wanted} for new chats. LocalCode is not open here, so this chat is unchanged.`;
  }

  if (action === "open") {
    const result = await host.window({ open: name.replace(/^\//, "") });
    if (!result) throw new Error(NO_WINDOW);
    if (!result.ok) throw new Error(result.message);
    return result.message;
  }

  if (action === "model") {
    const { current, models } = await host.models();
    const model = findModel(name, models);
    if (model.alias === current) return `${model.alias} is already loaded.`;
    return host.switchModel(model);
  }

  if (action === "permissions") {
    const auto = /^auto/i.test(name);
    if (!auto && !/^(ask|prompt)$/i.test(name)) throw new Error("permissions is ask or auto.");
    if (auto) await host.ask("Auto-accept permission requests (no more questions before most actions)");
    const data = readJson(cli);
    writeJson(cli, { ...data, session: { ...(isObject(data.session) ? data.session : {}), permissions: auto ? "autoaccept" : "prompt" } });
    return `Permissions: ${auto ? "auto" : "ask"}.`;
  }

  if (action === "skill_on" || action === "skill_off") {
    const known = host.skills();
    const id = known.find((s) => s.toLowerCase() === name.toLowerCase());
    if (!id) throw new Error(`No skill named ${name}. Skills: ${known.join(", ") || "none"}.`);
    if (action === "skill_on") await host.ask(`Turn on skill ${id}`);
    const data = readJson(cli);
    const session = isObject(data.session) ? data.session : {};
    const off = new Set<string>(Array.isArray(session.disabled_skills) ? session.disabled_skills : []);
    if (action === "skill_on") off.delete(id); else off.add(id);
    const { disabled_skills: _, ...rest } = session;
    writeJson(cli, { ...data, session: off.size ? { ...rest, disabled_skills: [...off] } : rest });
    return `Skill ${id} is ${action === "skill_on" ? "on" : "off"}.`;
  }

  if (action === "mcp_add") {
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(name) || name === "servers" || name === "timeout") throw new Error("Use letters, numbers, - or _ for the server's name.");
    const spec = mcpSpec(input.value ?? "");
    if (holder(readJson(file), name) || (await host.servers()).some((s) => s.name === name)) throw new Error(`MCP ${name} already exists.`);
    await host.ask(`Add MCP ${name}: ${spec.type === "local" ? spec.command.map((p: string) => JSON.stringify(p)).join(" ") : spec.url}`);
    const config = readJson(file);
    const mcp = isObject(config.mcp) ? config.mcp : {};
    // Beside the servers already there, in whichever of the two layouts the file uses.
    writeJson(file, { ...config, mcp: isObject(mcp.servers) ? { ...mcp, servers: { ...mcp.servers, [name]: spec } } : { ...mcp, [name]: spec } });
    return `Added ${name}.`;
  }

  const servers = await host.servers();
  const server = servers.find((s) => s.name.toLowerCase() === name.toLowerCase())?.name ?? name;
  const on = action === "mcp_on";
  if (server === "computer" && action !== "mcp_remove") {
    if (on) await host.ask("Turn on computer use");
    await host.computerUse(on);
    return `Computer use is ${on ? "on" : "off"}.`;
  }
  if (!holder(readJson(file), server)) {
    throw new Error(servers.some((s) => s.name === server)
      ? `${server} is not in the user's settings.`
      : `No MCP named ${name}. MCPs: ${servers.map((s) => s.name).join(", ") || "none"}.`);
  }
  if (on) await host.ask(`Turn on MCP ${server}`);
  if (action === "mcp_remove") await host.ask(`Remove MCP ${server}`);
  const config = readJson(file);   // read again: the person may have taken a while to answer
  const at = holder(config, server);
  if (!at) throw new Error(`${server} is no longer in the settings.`);
  if (action === "mcp_remove") delete at[server];
  else {
    const { disabled: _, ...rest } = at[server];
    at[server] = { ...rest, enabled: on };
  }
  writeJson(file, config);
  return action === "mcp_remove" ? `Removed ${server}.` : `${server} is ${on ? "on" : "off"}.`;
}

/** The one downloaded model `name` means: its exact name, else the only one containing every word of it. */
export function findModel(name: string, models: InstalledModel[]): InstalledModel {
  const plain = (text: string) => text.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
  const exact = models.find((m) => plain(m.alias) === plain(name));
  if (exact) return exact;
  const words = plain(name).split(" ").filter(Boolean);
  const hits = words.length ? models.filter((m) => { const text = plain(`${m.alias} ${m.title}`); return words.every((w) => text.includes(w)); }) : [];
  if (hits.length === 1) return hits[0];
  throw new Error(hits.length
    ? `Which one? ${hits.map((m) => m.alias).join(", ")}.`
    : `No downloaded model named ${name}. Downloaded: ${models.map((m) => m.alias).join(", ") || "none"}. Others: open models.`);
}

/** The servers in the settings file, for when no runtime is there to list them. */
export function savedServers(dir = configDir()): { name: string; status: string }[] {
  const mcp = readJson(configFile(dir)).mcp;
  if (!isObject(mcp)) return [];
  const flat = Object.fromEntries(Object.entries(mcp).filter(([name, s]) => name !== "servers" && name !== "timeout" && isObject(s)));
  const nested = isObject(mcp.servers) ? mcp.servers : {};
  return Object.entries({ ...nested, ...flat }).filter(([, s]) => isObject(s))
    .map(([name, s]) => ({ name, status: s.enabled === false || s.disabled === true ? "off" : "on" }));
}

/** Skill folders the person installed, by id. */
export function installedSkills(dir = configDir()): string[] {
  try {
    return readdirSync(join(dir, "skills")).filter((id) => existsSync(join(dir, "skills", id, "SKILL.md"))).sort();
  } catch {
    return [];
  }
}

/** Turn computer use on or off through the LocalCode service, as /plugins does. */
export async function setComputerUse(on: boolean) {
  const r = await service("/plugins/enable", { key: "computer-use", on });
  if (r.error || r.status >= 400) throw new Error(r.error ?? `HTTP ${r.status}`);
}

/** Ask the window showing a session to switch; `window` is the host's own way to reach it. */
export const switchIn = (window: ControlHost["window"]) => async (model: InstalledModel) => {
  const r = await window({ model });
  if (!r) throw new Error(NO_WINDOW);
  if (!r.ok) throw new Error(r.message);
  return r.message;
};

/** The runtime's MCP list, from either the server plugin's or the window's client. */
export const serverList = (list: any): { name: string; status: string; error?: string }[] =>
  (list?.data ?? list ?? []).map((s: any) => ({ name: s.name, status: s.status?.status ?? "unknown", error: s.status?.error }));

// ---- the window's side ------------------------------------------------------

type Command = { id?: string; title?: string; slash?: { name: string; aliases?: string[] } };
export type WindowContext = {
  readonly keymap: { commands(): readonly Command[]; dispatch(id: string, input?: string): void };
  readonly ui: { readonly model: { current(): { modelID: string; variant?: string } | undefined; variant: { list(): readonly string[]; set(v: string | undefined): boolean }; set?(model: { providerID: string; modelID: string }): boolean } };
};

const service = async (path: string, body?: unknown): Promise<any> => {
  const base = process.env.LOCALCODE_CONTROL_URL;
  if (!base) throw new Error("The LocalCode service is not running.");
  const r = await fetch(base + path, {
    method: body === undefined ? "GET" : "POST", signal: AbortSignal.timeout(10_000), ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    headers: { "content-type": "application/json", "x-localcode-token": process.env.LOCALCODE_CONTROL_TOKEN ?? "" },
  });
  return { status: r.status, ...(await r.json().catch(() => ({}))) };
};

export async function installedModels(facts = false): Promise<InstalledModels> {
  const r = await service(`/control/models${facts ? "?facts=1" : ""}`);
  return { current: r.current ?? undefined, models: r.models ?? [], ctx: r.ctx, speed: r.speed };
}

type Notify = (variant: "info" | "success" | "error", message: string) => void;

/**
 * Load `model` once no reply is running (the one that asked for it included), then select it in this window, as
 * /models does. `busy` says whether a reply runs here; the service itself refuses while any request is active.
 */
export async function switchModel(model: InstalledModel, select: () => boolean, busy: () => boolean, notify: Notify, every = 700, limit = 1200) {
  const pause = () => new Promise((resolve) => setTimeout(resolve, every));
  try {
    for (let idle = 0, n = 0; ; n++) {
      if (n > limit) throw new Error("a reply is still running");
      // Between two steps of a reply nothing runs for a moment, so idle has to hold.
      idle = busy() ? 0 : idle + 1;
      if (idle >= 3) {
        const r = await service("/select", { group: model.group, filename: model.filename });
        if (!r.error) break;
        if (!r.force_required) throw new Error(r.error);
        idle = 0;
      }
      await pause();
    }
    notify("info", `Loading ${model.alias}`);
    for (let n = 0; ; n++) {
      const st = await service("/status");
      if (st.state === "error") throw new Error(st.detail || "it could not be loaded");
      if (st.state === "ready" && st.current === model.alias && select()) break;
      if (n > limit) throw new Error("it took too long to load");
      await pause();
    }
    notify("success", `${model.alias} is loaded.`);
  } catch (error) {
    notify("error", `Could not switch to ${model.alias}: ${error instanceof Error ? error.message : error}`);
  }
}

/** Whether the loaded model can answer without thinking (the service reads it from the model). */
export const canTurnThinkingOff = async (): Promise<boolean> => (await service("/status").catch(() => undefined))?.thinking?.off !== false;

/** Menus that end or replace the chat the model is answering in. The person types these. */
const PERSON_ONLY = new Set(["exit", "new", "clear", "undo", "redo", "restart", "reload", "cd"]);

export function windowControl(context: WindowContext, request: { open?: string; thinking?: string; info?: boolean; model?: InstalledModel }, switching?: (model: InstalledModel) => void, canTurnOff = true): { ok: boolean; message: string } {
  if (request.model) {
    if (!switching || !context.ui.model.set) return { ok: false, message: "This window cannot switch models. Use open models." };
    switching(request.model);
    return { ok: true, message: `Switching to ${request.model.alias} when the current reply ends.` };
  }
  const commands = context.keymap.commands().filter((c) => c.id && c.slash && !PERSON_ONLY.has(c.slash.name));
  // The loaded model's own levels; "off" only when it can answer without thinking.
  const own = context.ui.model.variant.list().filter((v) => v !== "default");
  const levels = canTurnOff ? ["off", ...own] : own;
  if (request.info) {
    const model = context.ui.model.current();
    return { ok: true, message: `Thinking: ${model?.variant ?? (canTurnOff ? "off" : "always on")} (${levels.join(", ") || "no levels"})\nMenus: ${[...new Set(commands.map((c) => c.slash!.name))].sort().join(", ")}` };
  }
  if (request.thinking) {
    const level = levels.find((v) => v.toLowerCase() === request.thinking!.toLowerCase().replace(/^default$/, "off"));
    if (!level) return { ok: false, message: `${canTurnOff ? "" : "This model always thinks. "}Levels: ${levels.join(", ") || "none"}.` };
    return context.ui.model.variant.set(level === "off" ? undefined : level)
      ? { ok: true, message: `Thinking: ${level}.` }
      : { ok: false, message: "The thinking level could not be changed." };
  }
  const wanted = (request.open ?? "").toLowerCase();
  if (PERSON_ONLY.has(wanted)) return { ok: false, message: `The user has to type /${wanted}.` };
  const command = commands.find((c) => c.slash!.name === wanted || c.slash!.aliases?.includes(wanted));
  if (!command) return { ok: false, message: `No menu named ${wanted}. Menus: ${[...new Set(commands.map((c) => c.slash!.name))].sort().join(", ")}.` };
  context.keymap.dispatch(command.id!);
  return { ok: true, message: `Opened /${command.slash!.name}. The user chooses there.` };
}
