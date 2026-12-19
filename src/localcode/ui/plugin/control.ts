/**
 * The `localcode` tool: LocalCode changed by asking for it. One small tool, because its schema is
 * part of every request. MCP servers and skills are saved where /mcps and /skills save them (the
 * runtime watches those files, so a change applies without a restart). The thinking level and
 * every other menu belong to the window, which is asked over RPC.
 *
 * Text the model reads (a web page, an email) can ask for things too. Whatever adds abilities or
 * removes something asks the person first; permission and sandbox settings are never changed
 * here, only their menu is opened.
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, writeFileSync } from "fs";
import { homedir } from "os";
import { basename, dirname, join } from "path";

const ACTIONS = ["status", "mcp_on", "mcp_off", "mcp_add", "mcp_remove", "skill_on", "skill_off", "thinking", "open"] as const;
type Action = (typeof ACTIONS)[number];
export type ControlInput = { action: Action; name?: string; value?: string };

export const CONTROL_DESCRIPTION =
  "Control LocalCode: MCPs, skills, thinking, menus. status lists names.";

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

export type ControlHost = {
  servers(): Promise<{ name: string; status: string; error?: string }[]>;
  skills(): string[];
  /** Rejects when the person says no. */
  ask(what: string): Promise<void>;
  /** Ask the window that shows this session; undefined when no window answers (a headless run). */
  window(request: { open?: string; thinking?: string; info?: boolean }): Promise<{ ok: boolean; message: string } | undefined>;
  computerUse(on: boolean): Promise<void>;
  dir?: string;
};

const NO_WINDOW = "No LocalCode window shows this chat.";

export async function control(input: ControlInput, host: ControlHost): Promise<string> {
  const dir = host.dir ?? configDir();
  const file = configFile(dir);
  const cli = join(dir, "cli.json");
  const name = (input.name ?? "").trim();
  const action = input.action;
  if (!ACTIONS.includes(action)) throw new Error(`Unknown action. Use one of: ${ACTIONS.join(", ")}.`);
  if (action !== "status" && !name) throw new Error(`${action} needs a name. Use status to see them.`);

  if (action === "status") {
    const off = new Set<string>(readJson(cli).session?.disabled_skills ?? []);
    const servers = await host.servers();
    const skills = host.skills();
    const info = await host.window({ info: true });
    return [
      `MCPs: ${servers.map((s) => `${s.name} (${s.status}${s.error ? ": " + s.error.slice(0, 120) : ""})`).join(", ") || "none"}`,
      `Skills: ${skills.map((s) => `${s} (${off.has(s) ? "off" : "on"})`).join(", ") || "none"}`,
      info?.message ?? NO_WINDOW,
    ].join("\n");
  }

  if (action === "thinking" || action === "open") {
    const result = await host.window(action === "open" ? { open: name.replace(/^\//, "") } : { thinking: name });
    if (!result) throw new Error(NO_WINDOW);
    if (!result.ok) throw new Error(result.message);
    return result.message;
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
    return `Added ${name}. Connecting.`;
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
  return action === "mcp_remove" ? `Removed ${server}.` : `${server} is ${on ? "connecting" : "off"}.`;
}

/** Skill folders the person installed, by id. */
export function installedSkills(dir = configDir()): string[] {
  try {
    return readdirSync(join(dir, "skills")).filter((id) => existsSync(join(dir, "skills", id, "SKILL.md"))).sort();
  } catch {
    return [];
  }
}

/** Turn computer use on or off through the LocalCode service, as Settings > Plugins does. */
export async function setComputerUse(on: boolean) {
  const base = process.env.LOCALCODE_CONTROL_URL;
  if (!base) throw new Error("The LocalCode service is not running.");
  const r = await fetch(`${base}/plugins/enable`, {
    method: "POST", signal: AbortSignal.timeout(10_000), body: JSON.stringify({ key: "computer-use", on }),
    headers: { "content-type": "application/json", "x-localcode-token": process.env.LOCALCODE_CONTROL_TOKEN ?? "" },
  });
  const result: any = await r.json().catch(() => ({}));
  if (!r.ok || result.error) throw new Error(result.error ?? `HTTP ${r.status}`);
}

/** The runtime's MCP list, from either the server plugin's or the window's client. */
export const serverList = (list: any): { name: string; status: string; error?: string }[] =>
  (list?.data ?? list ?? []).map((s: any) => ({ name: s.name, status: s.status?.status ?? "unknown", error: s.status?.error }));

// ---- the window's side ------------------------------------------------------

type Command = { id?: string; title?: string; slash?: { name: string; aliases?: string[] } };
export type WindowContext = {
  readonly keymap: { commands(): readonly Command[]; dispatch(id: string, input?: string): void };
  readonly ui: { readonly model: { current(): { modelID: string; variant?: string } | undefined; variant: { list(): readonly string[]; set(v: string | undefined): boolean } } };
};

/** Menus that end or replace the chat the model is answering in. The person types these. */
const PERSON_ONLY = new Set(["exit", "new", "clear", "undo", "redo", "restart", "reload", "cd"]);

export function windowControl(context: WindowContext, request: { open?: string; thinking?: string; info?: boolean }): { ok: boolean; message: string } {
  const commands = context.keymap.commands().filter((c) => c.id && c.slash && !PERSON_ONLY.has(c.slash.name));
  const levels = ["default", ...context.ui.model.variant.list().filter((v) => v !== "default")];
  if (request.info) {
    const model = context.ui.model.current();
    return { ok: true, message: `Model: ${model?.modelID ?? "none"}\nThinking: ${model?.variant ?? "default"} (${levels.join(", ")})\nMenus: ${[...new Set(commands.map((c) => c.slash!.name))].sort().join(", ")}` };
  }
  if (request.thinking) {
    const level = levels.find((v) => v.toLowerCase() === request.thinking!.toLowerCase());
    if (!level) return { ok: false, message: `Levels: ${levels.join(", ")}.` };
    return context.ui.model.variant.set(level === "default" ? undefined : level)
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
