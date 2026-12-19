import { beforeEach, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "fs";
import { tmpdir } from "os";
import { join } from "path";
import { control, ControlSchema, CONTROL_DESCRIPTION, mcpSpec, splitCommand, windowControl, type ControlHost } from "../../src/localcode/ui/plugin/control";

let dir: string, asked: string[], allow: boolean, computer: boolean[], host: ControlHost;
const config = () => JSON.parse(readFileSync(join(dir, "localcode.json"), "utf8"));
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "lc-control-")); asked = []; allow = true; computer = [];
  mkdirSync(join(dir, "skills"));
  writeFileSync(join(dir, "localcode.json"), JSON.stringify({ keep: 1, mcp: { mail: { type: "local", command: ["mail"], enabled: true } } }));
  writeFileSync(join(dir, "cli.json"), JSON.stringify({ theme: { name: "x" }, session: { tps: true } }));
  host = {
    dir, servers: async () => [{ name: "mail", status: "connected" }, { name: "computer", status: "connected" }, { name: "project", status: "connected" }],
    skills: () => ["tidy"], window: async () => undefined, computerUse: async (on) => { computer.push(on); },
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
  await expect(control({ action: "open", name: "models" }, host)).rejects.toThrow("No LocalCode window");
});

test("the tool stays small: it is part of every request", () => {
  expect(JSON.stringify(ControlSchema).length + CONTROL_DESCRIPTION.length).toBeLessThan(420);
});
