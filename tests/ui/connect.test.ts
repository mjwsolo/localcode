import { expect, test } from "bun:test";
import { CONNECT_SECRET, MCP_CONFIG, connectRows, connectText, type ConnectInfo } from "../../src/localcode/ui/plugin/modes";

const s: ConnectInfo = { state: "ready", base_url: "http://127.0.0.1:9234/v1", model: "localcode/Model-Q4", port: 9234, server_ready: true };

test("connect lists the raw endpoint and LocalCode itself", () => {
  const rows = connectRows(s);
  const categories = new Set(rows.map((r) => r.category));
  expect([...categories]).toEqual(["Call the model directly (OpenAI compatible)", "Call LocalCode (the agent)"]);
  expect(rows.find((r) => r.value === "url")?.description).toBe(s.base_url);
  for (const r of rows) expect(`${r.title} ${r.description ?? ""}`).not.toContain("—");
});

test("connect copies working examples", () => {
  const chat = connectText("curl-chat", s, "KEY")!;
  expect(chat).toContain("'http://127.0.0.1:9234/v1/chat/completions'");
  expect(chat).toContain("Bearer KEY");
  expect(chat).toContain('"model":"localcode/Model-Q4"');
  expect(connectText("curl-models", s, "KEY")).toBe("curl 'http://127.0.0.1:9234/v1/models' -H 'Authorization: Bearer KEY'");
  expect(connectText("mcp-claude", s)).toBe("claude mcp add localcode -- localcode mcp serve");
  expect(connectText("mcp-codex", s)).toBe("codex mcp add localcode -- localcode mcp serve");
  expect(JSON.parse(MCP_CONFIG).mcpServers.localcode).toEqual({ command: "localcode", args: ["mcp", "serve"] });
  expect(connectText("run", s)).toContain("localcode run");
  for (const v of ["key", "curl-chat", "curl-models", "apps"]) expect(CONNECT_SECRET.has(v)).toBe(true);
  expect(CONNECT_SECRET.has("url")).toBe(false);
});
