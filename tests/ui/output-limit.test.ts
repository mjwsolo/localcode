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
    expect(prompts[0].body.parts[0].text).toContain("computer_get_window_state");
    expect(prompts[0].body.parts[0].text).not.toContain("703");
  } finally { rmSync(directory,{recursive:true,force:true}); }
});
