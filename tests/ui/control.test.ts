import { beforeEach, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "fs";
import { tmpdir } from "os";
import { join } from "path";
import { askOutside, chatSize, control, ControlSchema, NeedsConfirm, SLOW_WINDOW, CONTROL_DESCRIPTION, savedServers, switchModel, mcpSpec, splitCommand, windowControl, type ControlHost } from "../../src/localcode/ui/plugin/control";

const MODELS = ["Qwen-3.8-Q4", "Qwen-3.8-Q8", "gemma-4-12b-Q4"].map((alias) => ({ alias, title: alias, group: "g", filename: alias + ".gguf" }));
let dir: string, asked: string[], allow: boolean, computer: boolean[], host: ControlHost;
const config = () => JSON.parse(readFileSync(join(dir, "localcode.json"), "utf8"));
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "lc-control-")); asked = []; allow = true; computer = [];
  mkdirSync(join(dir, "skills"));
  writeFileSync(join(dir, "localcode.json"), JSON.stringify({ keep: 1, mcp: { mail: { type: "local", command: ["mail"], enabled: true } } }));
  writeFileSync(join(dir, "cli.json"), JSON.stringify({ theme: { name: "x" }, session: { tps: true } }));
  host = {
    dir, servers: async () => [{ name: "mail", status: "connected" }, { name: "computer", status: "connected" }, { name: "project", status: "connected" }],
    skills: () => ["tidy"], window: async () => undefined, models: async () => ({ current: "Qwen-3.8-Q4", models: MODELS }), switchModel: async (m) => "to " + m.alias, computerUse: async (on) => { computer.push(on); },
    ask: async (what) => { asked.push(what); if (!allow) throw new Error("denied"); },
  };
});

test("turning an MCP server off is saved without a question; on asks", async () => {
  expect(await control({ action: "mcp_off", name: "Mail" }, host)).toContain("mail is off");
  expect(config()).toEqual({ keep: 1, mcp: { mail: { type: "local", command: ["mail"], enabled: false } } });
  expect(asked).toEqual([]);
  await control({ action: "mcp_on", name: "mail" }, host);
  expect(config().mcp.mail.enabled).toBe(true);
  expect(asked).toHaveLength(1);
});

test("adding a server shows its whole command, and a no changes nothing", async () => {
  allow = false;
  const before = readFileSync(join(dir, "localcode.json"), "utf8");
  await expect(control({ action: "mcp_add", name: "gmail", value: "npx -y some-gmail --token 'a b'" }, host)).rejects.toThrow("denied");
  expect(asked[0]).toContain('"npx" "-y" "some-gmail" "--token" "a b"');
  expect(readFileSync(join(dir, "localcode.json"), "utf8")).toBe(before);
  allow = true;
  await control({ action: "mcp_add", name: "gmail", value: "npx -y some-gmail" }, host);
  expect(config().mcp.gmail).toEqual({ type: "local", command: ["npx", "-y", "some-gmail"], enabled: true });
  expect(config().mcp.mail).toBeDefined();
  await expect(control({ action: "mcp_add", name: "gmail", value: "x" }, host)).rejects.toThrow("already exists");
  await expect(control({ action: "mcp_add", name: "servers", value: "x" }, host)).rejects.toThrow("name");
});

test("removing asks; project servers and unknown names are refused; computer use goes to the service", async () => {
  await control({ action: "mcp_remove", name: "mail" }, host);
  expect(asked).toHaveLength(1);
  expect(config().mcp.mail).toBeUndefined();
  await expect(control({ action: "mcp_off", name: "project" }, host)).rejects.toThrow("not in the user's");
  await expect(control({ action: "mcp_off", name: "nope" }, host)).rejects.toThrow("No MCP named nope");
  await control({ action: "mcp_off", name: "computer" }, host);
  expect(computer).toEqual([false]);
});

test("the nested servers layout is kept", async () => {
  writeFileSync(join(dir, "localcode.json"), JSON.stringify({ mcp: { servers: { a: { type: "local", command: ["a"], disabled: true } } } }));
  host.servers = async () => [{ name: "a", status: "disabled" }];
  await control({ action: "mcp_on", name: "a" }, host);
  await control({ action: "mcp_add", name: "b", value: "https://example.com/mcp" }, host);
  expect(config().mcp.servers).toEqual({ a: { type: "local", command: ["a"], enabled: true }, b: { type: "remote", url: "https://example.com/mcp", enabled: true } });
});

test("a broken settings file is left alone", async () => {
  writeFileSync(join(dir, "localcode.json"), "{ broken");
  await expect(control({ action: "mcp_off", name: "mail" }, host)).rejects.toThrow("not valid JSON");
  expect(readFileSync(join(dir, "localcode.json"), "utf8")).toBe("{ broken");
});

test("skills are saved where /skills saves them", async () => {
  await control({ action: "skill_off", name: "tidy" }, host);
  expect(JSON.parse(readFileSync(join(dir, "cli.json"), "utf8"))).toEqual({ theme: { name: "x" }, session: { tps: true, disabled_skills: ["tidy"] } });
  expect(await control({ action: "status" }, host)).toContain("tidy (off)");
  await control({ action: "skill_on", name: "tidy" }, host);
  expect(JSON.parse(readFileSync(join(dir, "cli.json"), "utf8")).session).toEqual({ tps: true });
});

test("command lines and URLs", () => {
  expect(splitCommand(`a "b c" --x="d e" f\\ g ''`)).toEqual(["a", "b c", "--x=d e", "f g", ""]);
  expect(() => mcpSpec("http://example.com/mcp")).toThrow("https");
  expect(() => mcpSpec("  ")).toThrow("value");
});

test("the window opens menus, sets levels, and leaves chat-ending commands to the person", async () => {
  const ran: string[] = []; let level: string | undefined;
  const context = {
    keymap: { commands: () => [{ id: "model.list", slash: { name: "models" } }, { id: "app.exit", slash: { name: "exit", aliases: ["quit"] } }], dispatch: (id: string) => { ran.push(id); } },
    ui: { model: { current: () => ({ modelID: "m", variant: level }), variant: { list: () => ["low", "high"], set: (v?: string) => { level = v; return true; } } } },
  };
  expect(windowControl(context, { open: "models" }).ok).toBe(true);
  expect(windowControl(context, { open: "exit" }).ok).toBe(false);
  expect(windowControl(context, { open: "quit" }).ok).toBe(false);
  expect(ran).toEqual(["model.list"]);
  expect(windowControl(context, { thinking: "HIGH" }).ok).toBe(true);
  expect(level).toBe("high");
  expect(windowControl(context, { thinking: "max" }).message).toContain("low, high");
  // A model that always thinks has no off.
  const always = windowControl(context, { thinking: "off" }, undefined, false);
  expect(always.ok).toBe(false);
  expect(always.message).toBe("This model always thinks. Levels: low, high.");
  expect(windowControl(context, { info: true }, undefined, false).message).not.toContain("off,");
  await expect(control({ action: "open", name: "models" }, host)).rejects.toThrow("not open");
});

test("the tool stays small: it is part of every request", () => {
  expect(JSON.stringify(ControlSchema).length + CONTROL_DESCRIPTION.length).toBeLessThan(470);
});

test("a model is found by name; an unclear or missing one changes nothing", async () => {
  expect(await control({ action: "model", name: "gemma 12b" }, host)).toBe("to gemma-4-12b-Q4");
  expect(await control({ action: "model", name: "qwen-3.8-q4" }, host)).toContain("already loaded");
  await expect(control({ action: "model", name: "qwen" }, host)).rejects.toThrow("Which one? Qwen-3.8-Q4, Qwen-3.8-Q8");
  await expect(control({ action: "model", name: "llama" }, host)).rejects.toThrow("No downloaded model");
});

test("auto-accepting permissions asks; going back to asking does not", async () => {
  allow = false;
  await expect(control({ action: "permissions", name: "auto" }, host)).rejects.toThrow("denied");
  const saved = () => JSON.parse(readFileSync(join(dir, "cli.json"), "utf8")).session;
  expect(saved()).toEqual({ tps: true });
  allow = true;
  await control({ action: "permissions", name: "auto" }, host);
  expect(saved()).toEqual({ tps: true, permissions: "autoaccept" });
  asked.length = 0;
  await control({ action: "permissions", name: "ask" }, host);
  expect(saved().permissions).toBe("prompt");
  expect(asked).toEqual([]);
  await expect(control({ action: "permissions", name: "off" }, host)).rejects.toThrow("ask or auto");
});

test("a switch waits for the reply to end, loads, then selects", async () => {
  const calls: string[] = [], notes: string[] = []; let replies = 4, refused = 1, loading = 2;
  const server = Bun.serve({ port: 0, fetch(req) {
    const path = new URL(req.url).pathname; calls.push(path);
    if (path === "/select") return refused-- > 0 ? Response.json({ error: "busy", force_required: true }, { status: 409 }) : Response.json({ ok: true });
    return Response.json(loading-- > 0 ? { state: "loading" } : { state: "ready", current: MODELS[1].alias });
  } });
  const before = process.env.LOCALCODE_CONTROL_URL;
  process.env.LOCALCODE_CONTROL_URL = `http://127.0.0.1:${server.port}`;
  try {
    let listed = 0;
    await switchModel(MODELS[1], () => ++listed > 1, () => { if (replies > 0) { expect(calls).toEqual([]); replies--; return true; } return false; }, (v, m) => notes.push(v + " " + m), 1);
  } finally {
    if (before === undefined) delete process.env.LOCALCODE_CONTROL_URL; else process.env.LOCALCODE_CONTROL_URL = before;
    server.stop(true);
  }
  expect(calls.filter((c) => c === "/select")).toHaveLength(2);
  expect(notes).toEqual(["info Loading Qwen-3.8-Q8", "success Qwen-3.8-Q8 is loaded."]);
});

test("with LocalCode closed, servers come from the settings file", () => {
  writeFileSync(join(dir, "localcode.json"), JSON.stringify({ mcp: { timeout: 5, a: { command: ["a"], enabled: false }, servers: { b: { command: ["b"] } } } }));
  expect(savedServers(dir).sort((x, y) => x.name.localeCompare(y.name))).toEqual([{ name: "a", status: "off" }, { name: "b", status: "on" }]);
});

test("the thinking level is saved for new chats, with or without a window", async () => {
  const saved = () => JSON.parse(readFileSync(join(dir, "cli.json"), "utf8")).session;
  expect(await control({ action: "thinking", name: "High" }, host)).toContain("Saved Thinking: high for new chats");
  expect(saved()).toEqual({ tps: true, reasoning: "high" });
  host.window = async (r) => ({ ok: r.thinking === "low", message: "from the window" });
  expect(await control({ action: "thinking", name: "low" }, host)).toBe("from the window");
  expect(saved().reasoning).toBe("low");
  await expect(control({ action: "thinking", name: "high" }, host)).rejects.toThrow("from the window");
  expect(saved().reasoning).toBe("low");
  host.window = async () => undefined;
  await expect(control({ action: "thinking", name: "huge" }, host)).rejects.toThrow("Levels");
});

test("model, thinking and permissions without a name say what is set and change nothing", async () => {
  host.models = async () => ({ current: "pups-Q1", models: [...MODELS, { alias: "pups-Q1", title: "Pups", group: "hf:someone/Pups-GGUF", filename: "pups-Q1.gguf" }] });
  const answer = await control({ action: "model" }, host);
  expect(answer).toContain("Loaded: Pups (pups-Q1, from huggingface.co/someone/Pups-GGUF)");
  expect(answer).toContain("Downloaded: Qwen-3.8-Q4");
  const before = readFileSync(join(dir, "cli.json"), "utf8");
  expect(await control({ action: "thinking" }, host)).toBe("Thinking: off");
  host.window = async () => ({ ok: true, message: "Thinking: low (low, high)\nMenus: models" });
  expect(await control({ action: "thinking", name: " " }, host)).toBe("Thinking: low (low, high)");
  expect(await control({ action: "permissions" }, host)).toBe("Permissions: ask");
  expect(readFileSync(join(dir, "cli.json"), "utf8")).toBe(before);
  expect(asked).toEqual([]);
  await expect(control({ action: "mcp_off" }, host)).rejects.toThrow("needs a name");
});

test("a window that is open but slow is not reported as closed, and changes nothing", async () => {
  const saved = () => JSON.parse(readFileSync(join(dir, "cli.json"), "utf8")).session;
  const before = JSON.stringify(saved());
  host.window = async () => ({ ok: false, message: SLOW_WINDOW });
  await expect(control({ action: "thinking", name: "high" }, host)).rejects.toThrow("did not answer in time");
  expect(JSON.stringify(saved())).toBe(before);
  await expect(control({ action: "open", name: "models" }, host)).rejects.toThrow("did not answer in time");
});

test("a yes given in another app counts only for the question it answered", async () => {
  const here: string[] = [];
  const ask = (request: any) => askOutside(request, async (what) => { here.push(what); });
  await ask({})("A");
  expect(here).toEqual(["A"]);
  await expect(ask({ confirm: "client" })("A")).rejects.toBeInstanceOf(NeedsConfirm);
  await ask({ confirm: "client", confirmed: "A" })("A");
  await expect(ask({ confirm: "client", confirmed: "A" })("B")).rejects.toThrow("B");
  expect(here).toEqual(["A"]);
});

test("status says how fast the loaded model is, from how many replies, or that nothing is measured", async () => {
  const status = async (models: any) => { host.models = async () => ({ models: MODELS, ...models }); return control({ action: "status" }, host); };
  const measured = await status({ current: "Qwen-3.8-Q4", ctx: 131072, speed: { write: 55, read: 2000, last: 48.3, replies: 12 } });
  expect(measured).toContain("Measured speed of Qwen-3.8-Q4: writes 55, reads 2000 tokens a second (writing: middle of 12 replies since it loaded)");
  expect(measured).toContain("Last reply: 48.3 tokens a second");
  expect(measured).toContain("Context limit of a chat: 131072 tokens");
  expect(await status({ current: "Qwen-3.8-Q4", ctx: 131072, speed: null })).toContain("Speed of Qwen-3.8-Q4: not measured yet");
  const short = await status({ current: "Qwen-3.8-Q4", speed: { write: null, read: null, last: 48.3, replies: 0 } });
  expect(short).toContain("no typical speed yet");
  expect(short).toContain("Last reply: 48.3");
  expect(await status({ current: undefined })).toContain("Speed: nothing measured, because no model is loaded.");
});

test("a chat's size is what its latest reply counted, and unknown right after a summary", () => {
  const reply = { type: "assistant", tokens: { input: 1000, output: 20, reasoning: 5, cache: { read: 11000, write: 0 } } };
  const summary = { type: "compaction", status: "completed" };
  expect(chatSize([{ type: "assistant" }, reply, { type: "user" }])).toContain("uses: 12025 tokens");
  expect(chatSize([summary, reply])).toContain("not measured yet");
  expect(chatSize([])).toContain("not measured yet");
});
