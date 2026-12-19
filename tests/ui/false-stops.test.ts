/** Cases where a gate stopped, refused or sent back work that was fine, or let unfinished work end as done. */
import { afterAll, describe, expect, spyOn, test } from "bun:test";
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Plugin, { asksOnly, hangsOnServer, isStubLine, missingCitations } from "../../src/localcode/ui/plugin/localcode";
import { MAX_TERMS, searchTerms } from "../../src/localcode/ui/plugin/retrieval";
import { recordReplies, recordUserText, renderUserRecord } from "../../src/localcode/ui/plugin/session-state";

const { PlateauTracker, BACKGROUND_WAIT, PLATEAU_NUDGE_AFTER, SAME_CALL_STOP_AFTER, isCheckCommand, checkPassed, looksAtResult, assertsResult } = Plugin as any;

const dirs: string[] = [];
const children: { kill(): unknown }[] = [];
afterAll(() => { for (const c of children) c.kill(); for (const d of dirs) rmSync(d, { recursive: true, force: true }); });
function project(files: Record<string, string> = { "a.py": "x = 1\n" }) {
  const dir = mkdtempSync(join(tmpdir(), "false-stops-")); dirs.push(dir);
  for (const [name, text] of Object.entries(files)) writeFileSync(join(dir, name), text);
  return dir;
}
async function engine(dir = project()) {
  const nudges: string[] = [];
  const to: string[] = [];
  const client = {
    session: { prompt: async (i: any) => { nudges.push(i.body.parts[0].text); to.push(i.path.id); }, abort: async () => {} },
    tui: { showToast: async () => {} },
  };
  const hooks = await (Plugin as any)({ client, directory: dir });
  let n = 0;
  const part = (sessionID: string, p: any) => hooks.event({ event: { type: "message.part.updated", properties: { part: { sessionID, ...p } } } });
  return {
    dir, hooks, nudges, to,
    user: (text: string, continuation = false, s = "A") => hooks["chat.message"]({ sessionID: s, agent: "build", continuation }, { parts: [{ type: "text", text }] }),
    tool: async (tool: string, args: any, output = "ok", metadata: any = {}, s = "A") => {
      await hooks["tool.execute.before"]({ tool, sessionID: s }, { args });
      await part(s, { type: "tool" });
      await hooks["tool.execute.after"]({ tool, args, sessionID: s }, { output, metadata });
      await part(s, { type: "step-finish", id: `p${++n}` });
    },
    say: (text: string) => part("A", { type: "text", text }),
    idle: (s = "A") => hooks.event({ event: { type: "session.idle", properties: { sessionID: s } } }),
    todos: (todos: any[]) => hooks.event({ event: { type: "todo.updated", properties: { sessionID: "A", todos } } }),
    edit: async function (n = 1) { await this.tool("edit", { path: join(dir, "a.py"), oldString: `${n}`, newString: `n${n}` }, "Edited", { diff: `d${n}` }); },
  };
}
const run = (command: string, output = "", exit = 0) => ({ tool: "bash", args: { command }, output, metadata: { exit } });
const change = (n: number) => ({ tool: "edit", args: { path: "a.py", oldString: `${n}`, newString: "x" }, output: "Edited", metadata: { diff: `d${n}` } });

describe("repeated checks", () => {
  const pytest = (failing: number, total = 12) => {
    const left = Array.from({ length: failing }, (_, i) => total - i);
    return left.map((i) => `____ test_${i} ____\nE   assert 0 == ${i}\ntest_x.py:${i}: AssertionError`).join("\n") + "\n" +
      left.map((i) => `FAILED test_x.py::test_${i} - assert 0 == ${i}`).join("\n") + `\n${failing} failed, ${total - failing} passed in 0.02s`;
  };
  test("fixing a file's tests one at a time is never called the same failure", () => {
    const t = new PlateauTracker("/p");
    for (let failing = 12; failing > 0; failing--) {
      t.observe(change(failing)); t.endRound();
      t.observe(run("pytest -q", pytest(failing), 1));
      expect(t.endRound()).toBe("none");
    }
  });
  test("failures that stay or go up and down still stop", () => {
    for (const counts of [Array(8).fill(5), [5, 4, 5, 4, 5, 4, 5, 4, 5]]) {
      const t = new PlateauTracker("/p");
      const seen = counts.map((failing: number, i: number) => {
        t.observe(change(i)); t.endRound();
        t.observe(run("pytest -q", pytest(failing), 1));
        return t.endRound();
      });
      expect(seen).toContain("repair-nudge");
      expect(seen.at(-1)).toBe("stop");
    }
  });
  test("a passing whole suite answers for its single tests; a subset or another suite does not", () => {
    const after = (failed: string, passed: string) => {
      const t = new PlateauTracker("/p");
      t.observe(run(failed, "FAILED a", 1)); t.observe(run(passed, "===== 12 passed in 0.10s =====", 0));
      return t.repeated.unresolved;
    };
    for (const [failed, passed] of [["pytest tests/test_a.py::test_x", "pytest"], ["pytest -x", "pytest -q"], ["pytest --tb=short -k 'a b'", "python3 -m pytest -rA"],
      ["npm test", "npm test -- --run"], ["npx vitest run src/a.test.ts", "npx vitest run"]]) expect(after(failed, passed), `${failed} / ${passed}`).toBe("");
    for (const [failed, passed] of [["pytest", "pytest tests/test_a.py"], ["pytest -k 'a -x b'", "pytest -k 'a b'"], ["cd api && pytest a.py", "pytest"], ["npm --prefix api test", "npm test"]]) {
      expect(after(failed, passed), `${failed} / ${passed}`).toBe("test");
    }
  });
  test("a summary that counts zero failed tests is a pass", () => {
    for (const out of ["100% tests passed, 0 tests failed out of 5", "Tests passed: 12\nTests failed: 0"]) expect(checkPassed(run("make test", out))).toBe(true);
    for (const out of ["80% tests passed, 1 tests failed out of 5", "10 tests failed", "Tests failed: 3", "Build failed"]) expect(checkPassed(run("make test", out))).toBe(false);
  });
  test("other languages' test commands are checks; look-alikes are not", () => {
    for (const c of ["./gradlew test", "./gradlew :app:testDebugUnitTest", "mvn -q test", "./mvnw verify", "bundle exec rspec", "rspec spec/a_spec.rb", "rake test", "vendor/bin/phpunit",
      "php artisan test", "dotnet test", "xcodebuild -scheme App test", "python manage.py test", "tox", "npm t", "pnpm -r test", "npm run -s test", "cargo nextest run", "ctest", "just test",
      "timeout 60 pytest", "time pytest -q", "env X=1 pytest"]) expect(isCheckCommand(c), c).toBe(true);
    for (const c of ["./gradlew clean", "mvn --version", "pip install tox", "cat tox.ini", "xcodebuild -version && echo test", "echo rspec", "npm toggle", "php artisan migrate", "timeout 5 sleep 9"]) expect(isCheckCommand(c), c).toBe(false);
  });
});

describe("the turn's end", () => {
  test("gates come back when the work resumes after the request to finish, not after one last edit", async () => {
    for (const [edits, expected] of [[1, 0], [3, 1]]) {
      const e = await engine();
      await e.user("Build everything");
      await e.todos([{ content: "one", status: "in_progress" }, { content: "two", status: "pending" }]);
      await e.tool("read", { path: "a.py" });
      await e.edit();
      for (let i = 0; i < PLATEAU_NUDGE_AFTER; i++) await e.tool("read", { path: "a.py" }, `r${i}`);
      expect(e.nudges.at(-1)).toContain("No new progress");
      const before = e.nudges.length;
      for (let i = 0; i < edits; i++) await e.edit(10 + i);
      await e.say("All finished."); await e.idle();
      expect(e.nudges.slice(before).filter((n) => n.includes("unfinished todo"))).toHaveLength(expected);
    }
  });

  const waiting = async (pid: number, command = "npm run build") => {
    const e = await engine();
    await e.user("build and deploy");
    await e.todos([{ content: "build", status: "in_progress" }, { content: "deploy", status: "pending" }]);
    await e.tool("bash", { command, background: true }, "moved to the background", { status: "running", pid });
    await e.say("The build is running.");
    await e.idle();
    return e;
  };
  const sleeper = () => { const c = spawn("sleep", ["60"]); children.push(c); return c; };
  test("waiting for a running background command is not unfinished work; a server or an ended command is not waited for", async () => {
    const child = sleeper();
    expect((await waiting(child.pid!)).nudges).toEqual([]);
    expect((await waiting(child.pid!, "node server.js")).nudges).toHaveLength(1);
    const gone = spawn("true"); await new Promise((r) => gone.on("exit", r));
    expect((await waiting(gone.pid!)).nudges).toHaveLength(1);
  });
  test("the gates run on their own when the command ends without a notice or takes too long, and not when the session woke", async () => {
    const saved = { ...BACKGROUND_WAIT };
    BACKGROUND_WAIT.every = 20;
    try {
      const child = sleeper();
      const e = await waiting(child.pid!);
      const woken = await waiting(child.pid!);
      woken.hooks["localcode.refusals"]("A", []);
      await Bun.sleep(100);
      expect(e.nudges).toEqual([]);
      await new Promise((r) => { child.on("exit", r); child.kill(); });
      await Bun.sleep(150);
      expect(e.nudges).toHaveLength(1);
      expect(e.nudges[0]).toContain("unfinished todo");
      expect(woken.nudges).toEqual([]);
      await woken.idle();
      expect(woken.nudges).toHaveLength(1);
      BACKGROUND_WAIT.max = 60;
      const slow = await waiting(sleeper().pid!);
      expect(slow.nudges).toEqual([]);
      await Bun.sleep(250);
      expect(slow.nudges).toHaveLength(1);
    } finally { Object.assign(BACKGROUND_WAIT, saved); }
  });

  test("the todo nudge quotes what the user typed last, and the end of a long message", async () => {
    const long = "Do this long job. " + "details ".repeat(80);
    for (const typed of [[long, "Leave the second part for tomorrow"], [long + "Leave the second part for tomorrow"]]) {
      const e = await engine();
      await e.user(typed[0]);
      await e.todos([{ content: "one", status: "completed" }, { content: "two", status: "pending" }]);
      if (typed[1]) await e.user(typed[1], true);
      await e.tool("read", { path: "a.py" });
      await e.say("The first part is finished."); await e.idle();
      expect(e.nudges[0].split("latest message: ")[1]).toContain("for tomorrow");
    }
  });
  test("a question does not reopen an earlier request's plan; asking to go on does", async () => {
    for (const [ask, expected] of [["What does a.py do?", 0], ["Now do the rest.", 1]] as const) {
      const e = await engine();
      await e.user("build"); await e.todos([{ content: "old work", status: "pending" }]);
      await e.user(ask);
      await e.tool("read", { path: "a.py" }); await e.say("It sets x to 1."); await e.idle();
      expect(e.nudges, ask).toHaveLength(expected);
    }
    for (const text of ["What's next?", "can you fix a.py?", "How about the second item", "Is it ready? Then continue", "why not do it now"]) expect(asksOnly(text), text).toBe(false);
    for (const text of ["Where is the port set?", "ok, explain the parser"]) expect(asksOnly(text), text).toBe(true);
  });
  test("an answer that hides a failed last check is sent back once; one that reports it is not", async () => {
    for (const [answer, expected] of [["All done, everything works.", 1], ["Done, but test_a fails on Python 3.9.", 0]] as const) {
      const e = await engine();
      await e.user("fix it"); await e.edit();
      await e.tool("bash", { command: "pytest" }, "FAILED t.py::a - x\n1 failed in 0.1s", { exit: 1 });
      await e.say(answer); await e.idle();
      await e.say(answer); await e.idle();
      expect(e.nudges.filter((n) => n.includes("your answer does not say so")), answer).toHaveLength(expected);
    }
  });
  test("a passing assertion or test file run checks the change, until the next edit", async () => {
    const e = await engine();
    await e.user("fix it"); await e.edit();
    await e.tool("bash", { command: 'python3 -c "from a import x; assert x == 2"' }, "(no output)", { exit: 0 });
    await e.say("Done."); await e.idle();
    expect(e.nudges).toEqual([]);
    await e.edit(2); await e.say("Changed again."); await e.idle();
    expect(e.nudges).toHaveLength(1);
    for (const c of ["python3 test_app.py", "cd x && node a.test.js", "python3 - <<'EOF'\nimport a\nassert a.x\nEOF"]) expect(assertsResult(run(c)), c).toBe(true);
    for (const c of ["python3 app.py", 'python3 -c "print(1)"', "python3 test_app.py || true", "python3 test_app.py; echo ok", "python3 latest.py"]) expect(assertsResult(run(c)), c).toBe(false);
    expect(assertsResult(run("python3 test_app.py", "", 1))).toBe(false);
  });
  test("looking at the page through the grouped computer tools counts as looking", () => {
    expect(looksAtResult({ tool: "computer_inspect", args: { op: "get_window_state" }, output: "x", metadata: {} })).toBe(true);
    expect(looksAtResult({ tool: "computer_get_browser_state", args: {}, output: "x", metadata: {} })).toBe(true);
    expect(looksAtResult({ tool: "computer_inspect", args: { op: "list_apps" }, output: "x", metadata: {} })).toBe(false);
  });
});

test("general advice is not a citation; a claim about the project still is", async () => {
  const dir = project();
  for (const text of ["Use Node.js/Express.js for the backend.", "See docs.python.org/3/library/asyncio.html for details.", '```html\n<link href="css/style.css">\n```']) expect(await missingCitations(dir, text), text).toEqual([]);
  expect(await missingCitations(dir, "```\ncode\n```\nIt is in src/made_up.py")).toEqual(["src/made_up.py"]);
  for (const [ask, expected] of [["How do I structure a Flask project?", 0], ["Where is the port set?", 1]] as const) {
    const e = await engine(dir);
    await e.user(ask); await e.say("Routes live in `app/routes.py`."); await e.idle();
    expect(e.nudges, ask).toHaveLength(expected);
  }
});

test("the server guard refuses only commands that would hang", () => {
  for (const c of ["npm run dev > /tmp/l 2>&1 & sleep 3; curl -s localhost:5173", "python3 -m http.server 8000 &\nsleep 1\ncurl localhost:8000", "cat > README.md <<'EOF'\n# App\nnpm run dev\nEOF",
    "npm run dev:build", "npx vite --version", "uvicorn --help", "git commit -m 'docs\nnpm run dev'", "cd app && npm start &"]) expect(hangsOnServer(c), c).toBe(false);
  for (const c of ["npm run dev", "npm run start:dev", "npm run dev && echo up", "npm run dev 2>&1", "npm run dev 2>&1 | tee log", "sleep 1 & npm run dev", "cat > a <<EOF\nx\nEOF\nnpm run dev", "npx vite --host"]) expect(hangsOnServer(c), c).toBe(true);
});

describe("sessions the user is not typing in", () => {
  const loop = async (e: any, s: string, rounds = SAME_CALL_STOP_AFTER) => { for (let i = 0; i < rounds; i++) await e.tool("websearch", { q: "same" }, "none", {}, s); };
  test("a subagent repeating one call is nudged, then stopped; its parent is not, and its next run starts clean", async () => {
    const e = await engine();
    await e.user("look into it"); await e.todos([{ content: "parent item", status: "pending" }]);
    await loop(e, "child");
    expect(e.to).toEqual(["child"]);
    expect(e.nudges[0]).not.toContain("parent item");
    expect(e.hooks["localcode.stopReason"]("child")).toContain("same tool call was repeated");
    await expect(e.tool("read", { path: "a.py" }, "", {}, "child")).rejects.toThrow("LocalCode stopped this task");
    expect(e.hooks["localcode.stopReason"]("A")).toBe("");
    await e.idle("child");
    expect(e.hooks["localcode.stopReason"]("child")).toBe("");
    await e.tool("read", { path: "a.py" }, "x", {}, "child");
  });
  test("a subagent that keeps reading the same files is left alone: only repetition is judged", async () => {
    const e = await engine();
    await e.user("look into it");
    for (let i = 0; i < 40; i++) await e.tool("read", { path: `f${i % 3}.py` }, "x", {}, "child");
    expect(e.nudges).toEqual([]);
  });
});

test("scrolling or a repeated key is not a loop while the screen changes, and is one when it does not", () => {
  const play = (screen: (i: number) => string) => {
    const t = new PlateauTracker("/p");
    return Array.from({ length: 20 }, (_, i) => {
      t.observe({ tool: "computer_act", args: { op: "scroll", direction: "down", window_id: 2 }, output: "Scrolled" }); const a = t.endRound();
      t.observe({ tool: "computer_inspect", args: { op: "get_window_state", window_id: 2 }, output: screen(i) }); return [a, t.endRound()];
    }).flat();
  };
  expect(play((i) => `page ${i}`).every((d) => d === "none")).toBe(true);
  expect(play(() => "the end")).toContain("stop");
  const t = new PlateauTracker("/p");
  const blind = Array.from({ length: 20 }, () => { t.observe({ tool: "computer_act", args: { op: "press_key", key: "down" }, output: "ok" }); return t.endRound(); });
  expect(blind.slice(0, 5).every((d: string) => d === "none")).toBe(true);
  expect(blind).toContain("stop");
});

test("finished code that says TODO or placeholder is not a stub; notes are", () => {
  for (const line of ['type Status = "TODO" | "DONE";', 'const COLUMNS = ["TODO","DOING"];', '<input className="bg-[#1e1e1e] placeholder-gray-400" />', '<a href="#"><input placeholder="Name"></a>',
    ".x{color:#999} input::placeholder{color:#777}", "  --placeholder-color: #999;", 'src="https://x.test/a" placeholder="b"']) expect(isStubLine(line), line).toBe(false);
  for (const line of ["{/* TODO wire this up */}", "pass  # TODO", "x = 1 #TODO later", 'print("TODO: implement export")', "<p>FIXME: show the list</p>", "// TODO(me): x", " * TODO document"]) expect(isStubLine(line), line).toBe(true);
});

test("a very long generated line is checked quickly", () => {
  const started = performance.now();
  isStubLine("# ".repeat(50_000));
  expect(performance.now() - started).toBeLessThan(1000);
});

test("a pasted log cannot start hundreds of searches, and the question's own words are kept", () => {
  const log = Array.from({ length: 600 }, (_, i) => `sym${i.toString(36)}x`).join(" ");
  for (const text of [`where is the plateau tracker ${log}`, `${log} where is the plateau tracker`]) {
    const terms = searchTerms(text);
    expect(terms).toHaveLength(MAX_TERMS);
    expect(terms).toEqual(expect.arrayContaining(["plateau", "tracker"]));
  }
  expect(searchTerms("plateau tracker")).toEqual(["plateau", "tracker"]);
});

test("a message sent more than once does not carry its first reply each time", async () => {
  const data = new Map<string, unknown>();
  const store = { get: async (k: string) => data.get(k), set: async (k: string, v: unknown) => { data.set(k, v); } };
  const turns = [["Port is 8080", "noted"], ["continue", "Step 1 done"], ["now tests", "written"], ["continue", "Step 2 failed, use port 9090"]];
  const messages = turns.flatMap(([u, a]) => [{ role: "user", content: [{ type: "text", text: u }] }, { role: "assistant", content: [{ type: "text", text: a }] }]);
  for (const [u] of turns) await recordUserText(store, "s", u);
  await recordReplies(store, "s", messages);
  const record = renderUserRecord(data.get("said:s") as string[], 4000, data.get("said-replies:s") as any);
  expect(record).toContain("[Assistant]: noted");
  expect(record).toContain("[Assistant]: written");
  expect(record).not.toContain("Step 1 done");
});

test("skill files are read only when the message speaks of a skill", async () => {
  const config = mkdtempSync(join(tmpdir(), "false-stops-")); dirs.push(config);
  mkdirSync(join(config, "skills")); writeFileSync(join(config, "cli.json"), "{}");
  const before = process.env.OPENCODE_CONFIG_DIR;
  process.env.OPENCODE_CONFIG_DIR = config;
  const parse = spyOn(Bun.JSONC, "parse");
  try {
    const e = await engine();
    await e.user("fix the port"); expect(parse).toHaveBeenCalledTimes(0);
    await e.user("use my changelog skill"); expect(parse).toHaveBeenCalledTimes(1);
  } finally { parse.mockRestore(); if (before === undefined) delete process.env.OPENCODE_CONFIG_DIR; else process.env.OPENCODE_CONFIG_DIR = before; }
});

test("a comment that only contains the word placeholder, stub or coming soon is finished code", () => {
  for (const line of ["/* placeholder text colour */", "<!-- search box placeholder -->", "# stub the network client in tests", "// Coming soon badge for unreleased products",
    "// shows a placeholder while the image loads", "# HTTP 501 not implemented is returned for PATCH"]) expect(isStubLine(line), line).toBe(false);
  for (const line of ["# placeholder implementation", "# stub", "// not implemented yet", "// placeholder for the real API call", "// stub: returns nothing yet", "/* placeholder */",
    "// Coming soon", "// export is not yet implemented", "// This is just a placeholder", "# the parser is a stub", "<!-- placeholder for now -->"]) expect(isStubLine(line), line).toBe(true);
});
