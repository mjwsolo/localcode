import { expect, test } from "bun:test";
import Plugin from "../../src/localcode/ui/plugin/localcode";
import { isTurnStart, turnStart, turnStartIndices } from "../../src/localcode/ui/plugin/context";

// Model-request messages as opencode v2 hands them to session.hook("context"):
// assistant tool calls, with their results in the following role "tool" message.
const user = (text: string, localcode?: any) => ({ role: "user", ...(localcode ? { metadata: { localcode } } : {}), content: [{ type: "text", text }] });
const read = (id: string, value: string) => [
  { role: "assistant", content: [{ type: "reasoning", text: "thinking " + id }, { type: "tool-call", id, name: "read", input: { path: id } }] },
  { role: "tool", content: [{ type: "tool-result", id, name: "read", result: { type: "text", value } }] },
];

test("the history goes out whole: old results and reasoning are never shortened or dropped", async () => {
  const hooks = await (Plugin as any)({ directory: "/p", client: {} });
  const messages = Array.from({ length: 12 }, (_, i) => [user("request " + i, { turn: true }), ...read("f" + i, String(i % 10).repeat(60_000)), { role: "assistant", content: [{ type: "text", text: "done" }] }]).flat();
  const before = JSON.stringify(messages);
  const output = { messages };
  await hooks["experimental.chat.messages.transform"]({}, output);
  expect(JSON.stringify(output.messages)).toBe(before);
});

test("a nudge is known by the runtime's mark; a person may start a message with SYSTEM:", () => {
  const messages = [user("fix the bug"), ...read("a.py", "x"), user("SYSTEM: continue with the next item.", { nudge: true }), ...read("b.py", "y"), user("SYSTEM: design question, please answer")];
  expect(isTurnStart(messages[3])).toBe(false);
  expect(isTurnStart(messages[6])).toBe(true);
  expect(turnStartIndices(messages)).toEqual([0, 6]);
});

test("background notices and subagent reports continue the turn the person started", () => {
  const messages = [user("earlier request", { turn: true }), { role: "assistant", content: [{ type: "text", text: "done" }] },
    user("run the tests", { turn: true }), ...read("a.py", "x"), { role: "user", content: "Background command finished: npm test (exit 0)" }];
  expect(turnStart(messages)).toBe(2);
});
