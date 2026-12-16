import { expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Plugin from "../../src/localcode/ui/plugin/localcode";

test("actual length finish continues once; guessed limits and interruption do not", async () => {
  const directory = mkdtempSync(join(tmpdir(), "output-limit-"));
  const prompts: any[] = [];
  const warnings: any[] = [];
  try {
    const hooks = await (Plugin as any)({directory, client:{session:{prompt: async (p:any) => {prompts.push(p)}},tui:{showToast:async (p:any) => {warnings.push(p)}}}});
    await hooks["chat.message"]({sessionID:"s",agent:"build"}, {parts:[{type:"text",text:"Write the complete answer"}]});
    await hooks.event({event:{type:"session.idle",properties:{sessionID:"s"}}});
    expect(prompts).toHaveLength(0);
    await hooks.event({event:{type:"message.updated",properties:{info:{id:"summary",role:"assistant",agent:"compaction",finish:"length",sessionID:"s"}}}});
    await hooks.event({event:{type:"session.idle",properties:{sessionID:"s"}}});
    expect(prompts).toHaveLength(0);
    for (const id of ["one", "two"]) {
      await hooks.event({event:{type:"message.updated",properties:{info:{id,role:"assistant",agent:"build",finish:"length",sessionID:"s"}}}});
      await hooks.event({event:{type:"session.idle",properties:{sessionID:"s"}}});
    }
    expect(prompts).toHaveLength(1);
    expect(warnings).toHaveLength(1);
    expect(warnings[0].body.message).toContain("may be incomplete");
    expect(prompts[0].body.parts[0].text).toContain("runtime reported");
    await hooks["chat.message"]({sessionID:"s",agent:"build"}, {parts:[{type:"text",text:"next"}]});
    await hooks.event({event:{type:"session.error",properties:{sessionID:"s",error:{name:"MessageAbortedError"}}}});
    await hooks.event({event:{type:"message.updated",properties:{info:{id:"three",role:"assistant",agent:"build",finish:"length",sessionID:"s"}}}});
    await hooks.event({event:{type:"session.idle",properties:{sessionID:"s"}}});
    expect(prompts).toHaveLength(1);
  } finally {rmSync(directory,{recursive:true,force:true})}
});

test("a turn that ran tools and ended without an answer is asked once to answer", async () => {
  const directory = mkdtempSync(join(tmpdir(), "empty-answer-"));
  mkdirSync(join(directory, "src")); writeFileSync(join(directory, "src", "ports.py"), "PORT = 8123\n");
  const prompts: any[] = [];
  try {
    const hooks = await (Plugin as any)({directory, client:{session:{prompt: async (p:any) => {prompts.push(p)}},tui:{showToast:async () => {}}}});
    const part = (p: any) => hooks.event({event:{type:"message.part.updated",properties:{part:{sessionID:"s",...p}}}});
    const idle = () => hooks.event({event:{type:"session.idle",properties:{sessionID:"s"}}});
    // Answered after its tools: nothing to do.
    await hooks["chat.message"]({sessionID:"s",agent:"build"}, {parts:[{type:"text",text:"Where is the port set?"}]});
    await part({type:"tool"}); await part({type:"text",text:"src/ports.py"}); await idle();
    expect(prompts).toHaveLength(0);
    // Tools, then an empty ending: asked once; still empty afterwards: not asked again this turn.
    await hooks["chat.message"]({sessionID:"s",agent:"build"}, {parts:[{type:"text",text:"Where is the port set?"}]});
    await part({type:"tool"}); await part({type:"text",text:"   "}); await idle();
    expect(prompts).toHaveLength(1);
    expect(prompts[0].body.parts[0].text).toContain("ended without answering");
    await part({type:"tool"}); await idle();
    expect(prompts).toHaveLength(1);
    // A plain chat turn without tools is never pushed.
    await hooks["chat.message"]({sessionID:"s",agent:"build"}, {parts:[{type:"text",text:"hi"}]});
    await idle();
    expect(prompts).toHaveLength(1);
  } finally {rmSync(directory,{recursive:true,force:true})}
});

test("literal desktop call gets one state refresh request, never a replay", async () => {
  const directory = mkdtempSync(join(tmpdir(), "computer-retry-"));
  const prompts: any[] = [];
  try {
    const hooks = await (Plugin as any)({directory, client:{session:{prompt: async (p:any) => prompts.push(p)}}});
    const part = (p: any) => hooks.event({event:{type:"message.part.updated",properties:{part:{sessionID:"s",...p}}}});
    const idle = () => hooks.event({event:{type:"session.idle",properties:{sessionID:"s"}}});
    const text = "<tool_call>\n<function=computer_click>\n<parameter=pid>703</parameter>\n</function>\n</tool_call>";
    await hooks["chat.message"]({sessionID:"s",agent:"build"}, {parts:[{type:"text",text:"Open Chrome"}]});
    await part({type:"text",text}); await idle();
    expect(prompts).toHaveLength(0);
    await part({type:"tool"});
    await hooks["tool.execute.after"]({sessionID:"s", tool:"computer_click", args:{}},
      {output:"Element belongs to another window", metadata:{error:true}});
    await part({type:"text",text}); await idle(); await idle();
    expect(prompts).toHaveLength(1);
    expect(prompts[0].body.parts[0].text).toContain("computer_inspect with op get_window_state");
    expect(prompts[0].body.parts[0].text).not.toContain("703");
  } finally { rmSync(directory,{recursive:true,force:true}); }
});

test("recover prose followed by an unexecuted call, without replaying arguments or examples", async () => {
  const { printedToolKind } = await import("../../src/localcode/ui/plugin/localcode");
  const call = "<tool_call>\n<function=computer_get_window_state><parameter=window_id>42</parameter></function>\n</tool_call>";
  expect(printedToolKind("Field filled. Let me check the next one:" + call)).toBe("desktop");
  expect(printedToolKind('Checking now. <tool_call>{"name":"read","arguments":{}}</tool_call>')).toBe("workspace");
  expect(printedToolKind("<tool_call><function=computer_click><param", true)).toBe("desktop");
  expect(printedToolKind("<tool_call><function=computer_click><param")).toBeUndefined();
  expect(printedToolKind("Example: " + call)).toBeUndefined();
  expect(printedToolKind("```xml\n" + call + "\n```")).toBeUndefined();
  expect(printedToolKind(call + "\nThis was only a demonstration.")).toBeUndefined();
  expect(printedToolKind("<tool_call><function=unknown></function></tool_call>")).toBeUndefined();
});

test("an unfinished coding call gets one inspection request and never replays its arguments", async () => {
  const directory = mkdtempSync(join(tmpdir(), "workspace-retry-"));
  const prompts: any[] = [], warnings: any[] = [];
  try {
    const hooks = await (Plugin as any)({directory, client:{tui:{showToast:async (p:any) => warnings.push(p)},session:{prompt: async (p:any) => prompts.push(p)}}});
    const dispatch = (type: string, props: any) => hooks.event({event:{type,properties:{sessionID:"s",...props}}});
    const part = (p: any) => dispatch("message.part.updated", {part:{sessionID:"s",...p}});
    await hooks["chat.message"]({sessionID:"s",agent:"build"}, {parts:[{type:"text",text:"Check the source"}]});
    await part({type:"tool"});
    await hooks["tool.execute.after"]({sessionID:"s", tool:"read", args:{path:"index.ts"}}, {output:"ok"});
    await part({type:"text",text:'Checking now: <tool_call>{"name":"shell","arguments":{"command":"do-not-copy"}}</tool_call>'});
    await dispatch("session.idle", {});
    await dispatch("session.idle", {});
    expect(warnings).toHaveLength(0);
    await part({type:"text", text:"<tool_call><function=read></function></tool_call>"});
    await dispatch("session.idle", {});
    expect(warnings[0].body.title).toBe("Task incomplete");
    expect(prompts).toHaveLength(1);
    expect(prompts[0].body.parts[0].text).toContain("Inspect the current project");
    expect(JSON.stringify(prompts)).not.toContain("do-not-copy");
  } finally { rmSync(directory,{recursive:true,force:true}); }
});
