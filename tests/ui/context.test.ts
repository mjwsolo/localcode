import { expect, test } from "bun:test";
import { applyPruned, leanMessages, PRUNED_OUTPUT, pruneCandidates, pruneLimits } from "../../src/localcode/ui/plugin/context";

// Model-request messages as opencode v2 hands them to session.hook("context"):
// assistant tool calls, with their results in the following role "tool" message.
const user = (text: string, extra: any[] = []) => ({ role: "user", content: [{ type: "text", text }, ...extra] });
// The abbreviated form itself: every earlier turn, at once (the default waits for a worthwhile step).
const NOW = { keep: 1, minimum: 0 };

test("older tool data is bounded without mutating saved messages or breaking tool pairing", () => {
  const messages = [
    user("edit this file"),
    { role: "assistant", content: [
      { type: "reasoning", text: "private old reasoning" },
      { type: "tool-call", id: "call-1", name: "read", input: { filePath: "app.py", content: "a".repeat(9000) } },
      { type: "text", text: "I updated the file." },
    ] },
    { role: "tool", content: [
      { type: "tool-result", id: "call-1", name: "read", result: { type: "content", value: [
        { type: "text", text: "b".repeat(24000) },
        { type: "media", mediaType: "image/png", data: "large" },
      ] } },
    ] },
    user("now explain it"),
    { role: "assistant", content: [{ type: "tool-call", id: "call-2", name: "read", input: {} }] },
    { role: "tool", content: [{ type: "tool-result", id: "call-2", name: "read", result: { type: "text", value: "c".repeat(9000) } }] },
  ];
  const original = JSON.stringify(messages);
  const result = leanMessages(messages, false, NOW);
  expect(JSON.stringify(messages)).toBe(original);
  const call = result[1].content.find((part: any) => part.type === "tool-call");
  expect(call.id).toBe("call-1");
  expect(call.input.filePath).toBe("app.py");
  expect(call.input.content.length).toBeLessThanOrEqual(600);
  const output = result[2].content[0];
  expect(output.id).toBe("call-1");
  expect(output.result.value).toHaveLength(1);
  expect(output.result.value[0].text.length).toBeLessThanOrEqual(800);
  expect(result[1].content.some((part: any) => part.type === "reasoning")).toBe(false);
  expect(result[1].content.at(-1).text).toBe("I updated the file.");
  expect(result[5].content[0].result.value.length).toBe(9000);
});

test("only automatic workspace context added by LocalCode is removed", () => {
  const parts = [
    { type: "text", text: "WORKSPACE SNAPSHOT AT SESSION START is what I want to discuss" },
    { type: "text", text: "WORKSPACE SNAPSHOT AT SESSION START: files", metadata: { localcode: true } },
  ];
  const messages = [{ role: "user", content: parts }];
  expect(leanMessages(messages)[0].content).toEqual([parts[0]]);
  expect(leanMessages(messages, true)[0].content).toEqual(parts);
});

test("interrupted tool output is also abbreviated and file identifiers remain exact", () => {
  const filePath = "a/".repeat(400) + "file.py";
  const failed = { type: "tool-result", id: "interrupted", name: "bash", resultType: "error", result: {
    error: { message: "cancelled " + "x".repeat(2000) },
    content: [{ type: "text", text: "log".repeat(9000) }],
  } };
  const result = leanMessages([
    { role: "assistant", content: [{ type: "tool-call", id: "interrupted", name: "bash", input: { filePath } }] },
    { role: "tool", content: [failed] },
    user("continue"),
  ], false, NOW);
  expect(result[0].content[0].input.filePath).toBe(filePath);
  expect(result[1].content[0].result.content[0].text.length).toBeLessThanOrEqual(800);
  expect(result[1].content[0].result.error.message.length).toBeLessThanOrEqual(400);
  expect(failed.result.content[0].text.length).toBe(27000);
});

test("requested skills and user decisions remain complete, while old pending calls shrink", () => {
  const calls = [
    { type: "tool-call", id: "s", name: "skill", input: { name: "requested" } },
    { type: "tool-call", id: "q", name: "question", input: { text: "pick".repeat(400) } },
    { type: "tool-call", id: "pending", name: "write", input: { content: "x".repeat(9000) } },
  ];
  const results = [
    { type: "tool-result", id: "s", name: "skill", result: { type: "text", value: "rules".repeat(2000) } },
    { type: "tool-result", id: "q", name: "question", result: { type: "text", value: "decision".repeat(200) } },
  ];
  const result = leanMessages([
    { role: "assistant", content: calls },
    { role: "tool", content: results },
    user("continue"),
  ], false, NOW);
  expect(result[0].content[0]).toEqual(calls[0]);
  expect(result[0].content[1]).toEqual(calls[1]);
  expect(result[1].content).toEqual(results);
  expect(result[0].content[2].input.content.length).toBeLessThanOrEqual(600);
  expect(result[0].content[2].id).toBe("pending");
});


test("local pruning thresholds scale down with context while preserving reclaim hysteresis", () => {
  expect(pruneLimits(8192)).toEqual({ protect: 2048, minimum: 1024 });
  expect(pruneLimits(32768)).toEqual({ protect: 8192, minimum: 4096 });
  expect(pruneLimits(262144)).toEqual({ protect: 40000, minimum: 20000 });
  for (const value of [0, -1, NaN, Infinity]) expect(pruneLimits(value)).toEqual({ protect: 40000, minimum: 20000 });
});

test("old tool output outside the protected window is pruned once enough is reclaimable", () => {
  const turn = (n: number, size: number, name = "read") => [
    user("turn " + n),
    { role: "assistant", content: [{ type: "tool-call", id: "c" + n, name, input: {} }] },
    { role: "tool", content: [{ type: "tool-result", id: "c" + n, name, result: { type: "text", value: "x".repeat(size) } }] },
  ];
  const limits = { protect: 1000, minimum: 1500 };
  // 4,000 chars = 1,000 tokens each. The last two user turns are never pruned.
  const messages = [...turn(1, 4000), ...turn(2, 4000), ...turn(3, 4000, "skill"), ...turn(4, 4000), ...turn(5, 40000), ...turn(6, 40000)];
  const pruned = new Set(pruneCandidates(messages, limits, new Set()));
  // c4 fills the protected window; c3 is a skill; c2 and c1 reclaim 2,000 tokens.
  expect([...pruned].sort()).toEqual(["c1", "c2"]);
  const result = applyPruned(messages, pruned);
  expect(result[2].content[0].result).toEqual({ type: "text", value: PRUNED_OUTPUT });
  expect(result[5].content[0].result.value).toBe(PRUNED_OUTPUT);
  expect(result[8].content[0].result.value.length).toBe(4000);
  expect(messages[2].content[0].result.value.length).toBe(4000);
  // Below the minimum reclaim nothing changes, and a pruned output stops the scan.
  expect(pruneCandidates(messages, { protect: 1000, minimum: 5000 }, new Set())).toEqual([]);
  expect(pruneCandidates(messages, limits, pruned)).toEqual([]);
  // Failed tools are never pruned.
  const failed = [...turn(1, 4000), ...turn(2, 0), ...turn(3, 0)];
  failed[2] = { role: "tool", content: [{ type: "tool-result", id: "c1", name: "bash", resultType: "error", result: { error: { message: "x" }, content: [] } }] };
  expect(pruneCandidates(failed, { protect: 0, minimum: 0 }, new Set())).toEqual([]);
});

test("a LocalCode nudge mid-turn keeps the current turn's tool data whole", async () => {
  const { isTurnStart } = await import("../../src/localcode/ui/plugin/context");
  const big = "r".repeat(5000);
  const messages = [
    user("fix the bug"),
    { role: "assistant", content: [{ type: "tool-call", id: "c1", name: "read", input: { filePath: "a.py" } }] },
    { role: "tool", content: [{ type: "tool-result", id: "c1", name: "read", result: { type: "text", value: big } }] },
    { role: "user", content: [{ type: "text", text: "SYSTEM: Plan check: 8 tool calls since your last todowrite." }] },
    { role: "user", metadata: { localcode: { nudge: true } }, content: [{ type: "text", text: "Continue with the next item." }] },
  ];
  expect(isTurnStart(messages[0])).toBe(true);
  expect(isTurnStart(messages[3])).toBe(false);
  expect(isTurnStart(messages[4])).toBe(false);
  const lean = leanMessages(messages);
  expect((lean[2] as any).content[0].result.value).toBe(big);
});

test("background notices and subagent reports continue the turn the person started", () => {
  const big = "r".repeat(5000);
  const typed = { role: "user", metadata: { localcode: { turn: true } }, content: [{ type: "text", text: "run the tests" }] };
  const messages = [
    { ...typed, content: [{ type: "text", text: "earlier request" }] },
    { role: "assistant", content: [{ type: "text", text: "done" }] },
    typed,
    { role: "assistant", content: [{ type: "tool-call", id: "c1", name: "read", input: { filePath: "a.py" } }] },
    { role: "tool", content: [{ type: "tool-result", id: "c1", name: "read", result: { type: "text", value: big } }] },
    { role: "user", content: "Background command finished: npm test (exit 0)" },
  ];
  expect((leanMessages(messages)[4] as any).content[0].result.value).toBe(big);
});

test("pruning preserves user answers and only changes history for a net saving", () => {
  const output = (id: string, name: string, value: string) => ({
    type: "tool-result", id, name, result: { type: "text", value },
  });
  const messages = [
    user("build"),
    { role: "tool", content: [
      output("answer", "question", "keep my changes ".repeat(100)),
      output("short", "shell", "passed"),
      output("read", "read", "a".repeat(400)),
    ] },
    user("review"), user("continue"),
  ];
  const candidates = (minimum: number) => pruneCandidates(messages, { protect: 0, minimum }, new Set());
  expect(candidates(99)).toEqual([]);
  expect(candidates(50)).toEqual(["read"]);
});

test("follow-ups keep a bounded, stable prefix of small text reads only", () => {
  const read = (value: string) => ({ type: "tool-result", name: "read", result: { type: "text", value } });
  const text = "x".repeat(1800);
  const wrapped = { ...read(text), result: { type: "content", value: [{ type: "text", text }] } };
  const content = [
    { ...read(text), name: "shell" },
    { ...read(text), resultType: "error" },
    { ...read(text), result: { ...read(text).result, error: "failed" } },
    { ...read(text), result: { type: "content", value: [{ type: "text", text }, { type: "image" }] } },
    read("界".repeat(1200)), read(text), wrapped, read(text),
  ];
  const history = [user("inspect"), { role: "tool", content }, user("explain")];
  const result = leanMessages(history, false, { ...NOW, inputBudget: 16384 })[1].content;
  expect(result[0].result.value.length).toBeLessThanOrEqual(800);
  expect(result[1].result.value.length).toBeLessThanOrEqual(800);
  expect(result[2].result.value.length).toBeLessThanOrEqual(800);
  expect(result[3].result.value).toHaveLength(1);
  expect(result[4].result.value.length).toBeLessThanOrEqual(800);
  expect(result[5]).toBe(content[5]);
  expect(result[6]).toBe(wrapped);
  expect(result[7].result.value.length).toBeLessThanOrEqual(800);
  for (const budget of [0, 8192, NaN, Infinity]) {
    expect(leanMessages(history, false, { ...NOW, inputBudget: budget })[1].content[5].result.value.length).toBeLessThanOrEqual(800);
  }
  const more = [...history, { role: "tool", content: [read(text)] }, user("again")];
  expect(leanMessages(more, false, { ...NOW, inputBudget: 16384 })[1].content).toEqual(result);
  expect(leanMessages([user("read"), { role: "tool", content: [read("x".repeat(20000))] }, user("explain")],
    false, { ...NOW, inputBudget: 1000000 })[1].content[0].result.value.length).toBeLessThanOrEqual(800);
});
