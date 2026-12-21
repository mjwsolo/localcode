import { beforeEach, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "fs";
import { tmpdir } from "os";
import { join } from "path";
import { askOutside, control, ControlSchema, NeedsConfirm, SLOW_WINDOW, CONTROL_DESCRIPTION, savedServers, switchModel, mcpSpec, splitCommand, windowControl, type ControlHost } from "../../src/localcode/ui/plugin/control";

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
  // 470 before models could be found and downloaded from the chat; the cached prefix carries it.
  expect(JSON.stringify(ControlSchema).length + CONTROL_DESCRIPTION.length).toBeLessThan(590);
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


// ---- models found, downloaded and loaded from the chat ----------------------

const QUANTS = {
  group: "hf:Org/Model-GGUF", display_name: "Model", ram_gb: 16, quants: [
    { label: "IQ2_XXS", filename: "M-IQ2_XXS.gguf", alias: "M-IQ2_XXS", size_gb: 11.9, fit: "split", recommended: true },
    { label: "Q4_K_M", filename: "M-Q4_K_M.gguf", alias: "M-Q4_K_M", size_gb: 21.5, fit: "too_big", needs_ram_gb: 32 },
    { label: "Q3_K_S", filename: "M-Q3_K_S.gguf", alias: "M-Q3_K_S", size_gb: 15, fit: "fits", downloaded: true },
  ],
};
const withService = (routes: Record<string, any>, calls: string[] = []): ControlHost => ({
  ...host, service: async (path: string, body?: unknown) => { calls.push(path + (body === undefined ? "" : " " + JSON.stringify(body))); return routes[path.split("?")[0]] ?? {}; },
});

test("model_search lists catalog and Hugging Face matches with what blocks a download", async () => {
  const h = withService({
    "/catalog": { groups: [{ key: "qwen4", display_name: "Qwen 4 35B-A3B", hf_repo: "unsloth/Qwen4-35B-A3B-GGUF", maker: "Alibaba", installed_count: 1 }] },
    "/hf/search": { results: [{ key: "hf:AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", repo: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", display_name: "Qwen4-35B-A3B-Uncensored", params: "35B", status: "community" },
      { key: "hf:x/Qwen4-LoRA", repo: "x/Qwen4-LoRA", display_name: "Qwen4-LoRA", status: "blocked", reason: "No GGUF model files found" }] },
  });
  const out = await control({ action: "model_search", name: "qwen4" }, h);
  expect(out).toContain("qwen4: Qwen 4 35B-A3B (verified, downloaded)");
  expect(out).toContain("hf:AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF");
  expect(out).toContain("cannot download: No GGUF model files found");
});

test("model_download lists sizes, refuses what cannot run, and downloads only after a yes", async () => {
  const calls: string[] = [];
  const h = withService({ "/quants": QUANTS }, calls);
  const sizes = await control({ action: "model_download", name: "Org/Model-GGUF" }, h);
  expect(calls[0]).toBe("/quants?group=hf%3AOrg%2FModel-GGUF");
  expect(sizes).toContain("IQ2_XXS: 11.9 GB, recommended, partly on the CPU, slower");
  expect(sizes).toContain("Q4_K_M: 21.5 GB, too big for this Mac");
  expect(asked).toEqual([]);
  await expect(control({ action: "model_download", name: "hf:Org/Model-GGUF", value: "Q4_K_M" }, h)).rejects.toThrow("needs about 32 GB");
  allow = false;
  await expect(control({ action: "model_download", name: "hf:Org/Model-GGUF", value: "iq2_xxs" }, h)).rejects.toThrow("denied");
  expect(asked).toEqual(["Download Model IQ2_XXS (11.9 GB, partly on the CPU, slower) and load it"]);
  allow = true;
  expect(await control({ action: "model_download", name: "hf:Org/Model-GGUF", value: "IQ2_XXS" }, h)).toBe("to M-IQ2_XXS");
  // Already downloaded: it just loads, nothing to agree to.
  asked = [];
  expect(await control({ action: "model_download", name: "hf:Org/Model-GGUF", value: "Q3_K_S" }, h)).toBe("to M-Q3_K_S");
  expect(asked).toEqual([]);
});

test("service actions say LocalCode must be open when it is not", async () => {
  for (const action of ["model_search", "model_download", "model_cancel", "diagnose", "update"] as const)
    await expect(control({ action, name: "x" }, host)).rejects.toThrow("not open");
});

test("update and image support ask first; experimental on asks, off does not", async () => {
  const calls: string[] = [];
  const h = withService({ "/control/update": { ok: true, message: "Updated LocalCode 0.6.0 to 0.6.1." },
    "/status": { current: "M", vision: false, vision_available: true, vision_size_gb: 0.9 }, "/vision/install": { ok: true } }, calls);
  allow = false;
  await expect(control({ action: "update" }, h)).rejects.toThrow("denied");
  expect(calls).toEqual([]);
  allow = true;
  expect(await control({ action: "update" }, h)).toContain("0.6.1");
  expect(await control({ action: "vision", name: "on" }, h)).toContain("Downloading image support");
  expect(asked).toContain("Download image support for M (0.9 GB)");
  asked = [];
  await control({ action: "experimental", name: "off" }, h);
  expect(asked).toEqual([]);
  expect(JSON.parse(readFileSync(join(dir, "cli.json"), "utf8")).experimental).toEqual({ enabled: false });
  await control({ action: "experimental", name: "on" }, h);
  expect(asked).toHaveLength(1);
  expect(JSON.parse(readFileSync(join(dir, "cli.json"), "utf8")).theme).toEqual({ name: "x" });
});


test("a download that fails is reported at once, not after the load wait", async () => {
  const realFetch = globalThis.fetch;
  process.env.LOCALCODE_CONTROL_URL = "http://svc";
  const notes: string[] = [];
  globalThis.fetch = (async (url: string) => new Response(JSON.stringify(String(url).endsWith("/select") ? { ok: true }
    : { state: "ready", current: "gemma", download: { filename: "M-IQ2_XXS.gguf", state: "error", detail: "Not enough disk space" } }))) as any;
  try {
    await switchModel({ alias: "M-IQ2_XXS", title: "M", group: "hf:M", filename: "M-IQ2_XXS.gguf" }, () => true, () => false,
      (_v, m) => notes.push(m), 1, 5);
  } finally { globalThis.fetch = realFetch; delete process.env.LOCALCODE_CONTROL_URL; }
  expect(notes.at(-1)).toBe("Could not switch to M-IQ2_XXS: Not enough disk space");
});


test("model_delete says what it frees, asks, and deletes only after a yes", async () => {
  const calls: string[] = [];
  const h = withService({ "/models/delete": { ok: true, model: "Qwen-3.8-Q8", size_gb: 8.1 } }, calls);
  allow = false;
  await expect(control({ action: "model_delete", name: "qwen 3.8 q8" }, h)).rejects.toThrow("denied");
  expect(asked).toEqual(["Delete Qwen-3.8-Q8 from this Mac (frees 8.1 GB)"]);
  expect(calls).toEqual(['/models/delete {"filename":"Qwen-3.8-Q8.gguf","dry":true}']);
  allow = true;
  expect(await control({ action: "model_delete", name: "qwen 3.8 q8" }, h)).toBe("Deleted Qwen-3.8-Q8; 8.1 GB freed.");
  expect(calls.at(-1)).toBe('/models/delete {"filename":"Qwen-3.8-Q8.gguf"}');
});
