/**
 * Terminal-only LocalCode modes for the opencode v2 TUI plugin API: /mode (Chat or
 * Decisions), /decide (the System One decision form) and /server (the shared model
 * server's connection, port and start/stop). Everything is a dialog over the current
 * chat, so leaving a mode always returns to the exact session that was open.
 */
type Kind = "yes-no" | "choice" | "score";
type Status = { state: string; current?: string; supports_systemone?: boolean };
type Answer = { choice?: string; noul?: number; score?: number; probabilities?: Record<string, number>; legend?: Record<string, string> | string[] };
type Result = { model: string; answers: Record<string, Answer>; usage?: { input_tokens?: number; output_tokens?: number } };
type Form = { question: string; state: string; kind: Kind; options: string; image: string };
type Option = { title: string; value: string; description?: string; footer?: string; category?: string };

/** The parts of the v2 TUI plugin context this module uses (see @opencode/plugin/tui). */
export type ModesContext = {
  readonly keymap: {
    layer(factory: () => { mode?: string; commands?: readonly { id?: string; title?: string; group?: string; palette?: true; slash?: { name: string }; run: () => void | false | Promise<void> }[] }): void;
    dispatch(id: string, input?: string): void;
  };
  readonly ui: {
    readonly dialog: {
      set(options: { size?: "medium" | "large" | "xlarge" }): void;
      clear(): void;
      confirm(options: { title: string; message: string; label?: { confirm?: string; cancel?: string } }): Promise<boolean | undefined>;
      prompt(options: { title: string; description?: string; placeholder?: string; value?: string }): Promise<string | undefined>;
      select<Value>(options: { title: string; placeholder?: string; options: readonly { title: string; value: Value; description?: string; footer?: string; category?: string }[]; current?: Value }): Promise<Value | undefined>;
    };
    readonly toast: { show(options: { title?: string; message: string; variant?: "info" | "success" | "warning" | "error"; duration?: number }): void };
  };
};

export function requestFor(form: Form) {
  if (!form.question.trim()) throw new Error("Enter a question first");
  const options = form.options.split("\n").map((s) => s.trim()).filter(Boolean);
  if (form.kind === "choice" && (options.length < 2 || options.length > 52 || new Set(options).size !== options.length)) {
    throw new Error("Enter 2 to 52 different choices, one per line");
  }
  if (form.kind === "score" && (options.length < 2 || options.length > 10)) {
    throw new Error("Enter 2 to 10 levels, one per line, lowest to highest");
  }
  const question = {
    type: form.kind === "yes-no" ? "noul" : form.kind,
    instructions: form.question.trim(),
    ...(form.kind === "choice" ? { criteria: Object.fromEntries(options.map((label) => [label, null])) } : {}),
    ...(form.kind === "score" ? { criteria: options } : {}),
  };
  return { state: form.state, questions: { answer: question } };
}

export function answerRows(result: Result): Option[] {
  const answer = result.answers.answer;
  if (!answer) throw new Error("Decision response has no answer");
  if (answer.noul !== undefined) return [
    { title: "Yes", value: "result:yes", footer: `${(answer.noul * 100).toFixed(1)}%`, category: "Result" },
    { title: "No", value: "result:no", footer: `${((1 - answer.noul) * 100).toFixed(1)}%`, category: "Result" },
  ];
  return Object.entries(answer.probabilities ?? {}).sort((a, b) => b[1] - a[1]).map(([label, value]) => ({
    title: (Array.isArray(answer.legend) ? answer.legend[Number(label)] : answer.legend?.[label]) ?? (label + (label === answer.choice ? " ✓" : "")), value: "result:" + label,
    footer: `${(value * 100).toFixed(1)}%`, category: "Result",
  }));
}

/** The top answer and its probability, for a one-line summary. */
export function summary(result: Result): string {
  const rows = answerRows(result);
  if (!rows.length) return "no answer";
  const top = rows.reduce((best, row) => (parseFloat(row.footer ?? "0") > parseFloat(best.footer ?? "0") ? row : best));
  return `${top.title.replace(/ ✓$/, "")} ${top.footer}`;
}

/** What /connect shows: the local endpoint for other apps, and LocalCode itself as a command or MCP server. */
export type ConnectInfo = { state: string; base_url: string; model?: string | null; port: number; server_ready: boolean; sleeping?: boolean };

export const MCP_CONFIG = JSON.stringify({ mcpServers: { localcode: { command: "localcode", args: ["mcp", "serve"] } } }, null, 2);

export function connectRows(s: ConnectInfo): Option[] {
  const model = s.model ?? "";
  return [
    { title: "Base URL", value: "url", description: s.base_url, category: "Call the model directly (OpenAI compatible)" },
    { title: "Model ID", value: "model", description: model || "No model loaded: pick one with /models", category: "Call the model directly (OpenAI compatible)" },
    { title: "API key", value: "key", description: "Required; changes each run. Private", category: "Call the model directly (OpenAI compatible)" },
    { title: "Chat request (curl)", value: "curl-chat", description: "POST /v1/chat/completions, includes your API key", category: "Call the model directly (OpenAI compatible)" },
    { title: "List models (curl)", value: "curl-models", description: "GET /v1/models, includes your API key", category: "Call the model directly (OpenAI compatible)" },
    { title: "Other apps", value: "apps", description: "Set an OpenAI compatible provider to the base URL, model ID and API key", category: "Call the model directly (OpenAI compatible)" },
    { title: "Run a task (command)", value: "run", description: 'localcode run "task" --dir <folder>', category: "Call LocalCode (the agent)" },
    { title: "Add to Claude Code (MCP)", value: "mcp-claude", description: "claude mcp add localcode -- localcode mcp serve", category: "Call LocalCode (the agent)" },
    { title: "Add to Codex (MCP)", value: "mcp-codex", description: "codex mcp add localcode -- localcode mcp serve", category: "Call LocalCode (the agent)" },
    { title: "MCP config (other clients)", value: "mcp-json", description: "command localcode, args mcp serve (stdio, this Mac only)", category: "Call LocalCode (the agent)" },
  ];
}

/** The text a /connect row copies. Rows with the API key in them need ``key``. */
export function connectText(value: string, s: ConnectInfo, key?: string): string | undefined {
  const model = s.model ?? "MODEL_ID";
  const auth = `-H 'Authorization: Bearer ${key ?? ""}'`;
  switch (value) {
    case "url": return s.base_url;
    case "model": return s.model ?? undefined;
    case "key": return key;
    case "curl-chat":
      return `curl '${s.base_url}/chat/completions' ${auth} -H 'Content-Type: application/json' -d '${JSON.stringify({ model, messages: [{ role: "user", content: "Hello" }] })}'`;
    case "curl-models": return `curl '${s.base_url}/models' ${auth}`;
    case "apps": return `Base URL: ${s.base_url}\nModel: ${model}\nAPI key: ${key ?? ""}`;
    case "run": return 'localcode run "describe this project" --dir .';
    case "mcp-claude": return "claude mcp add localcode -- localcode mcp serve";
    case "mcp-codex": return "codex mcp add localcode -- localcode mcp serve";
    case "mcp-json": return MCP_CONFIG;
  }
  return undefined;
}

export const CONNECT_SECRET = new Set(["key", "curl-chat", "curl-models", "apps"]);

export function setupModes(context: ModesContext): () => void {
  let form: Form = { question: "", state: "", kind: "yes-no", options: "", image: "" };
  let status: Status | undefined;
  let result: Result | undefined;
  let busy = false;
  let pending: AbortController | undefined;
  let pageOpen = false;
  let showing = false;
  let rerender = false;
  let disposed = false;
  const control = (process.env.LOCALCODE_CONTROL_URL ?? "").replace(/\/$/, "");
  const headers = { "content-type": "application/json", "x-localcode-token": process.env.LOCALCODE_CONTROL_TOKEN ?? "" };
  const error = (message: string) => context.ui.toast.show({ variant: "error", message, duration: 8000 });
  const info = (message: string, duration?: number) => context.ui.toast.show({ variant: "info", message, ...(duration ? { duration } : {}) });

  /**
   * Redraw the decision form: the select dialog is closed and reopened with fresh rows.
   * Only while the form itself is showing; an open edit prompt is never interrupted, and
   * the form is rebuilt with current rows when the prompt closes.
   */
  const refresh = () => {
    if (!pageOpen || !showing) return;
    rerender = true;
    context.ui.dialog.clear();
  };
  const back = () => {
    pending?.abort();
    pageOpen = false;
  };

  async function poll() {
    if (!pageOpen || !control) return;
    try {
      const response = await fetch(control + "/status", { headers, signal: AbortSignal.timeout(2000) });
      if (!response.ok) return;
      const data = await response.json() as Status;
      const next = { state: data.state, current: data.current, supports_systemone: data.supports_systemone };
      if (JSON.stringify(next) === JSON.stringify(status)) return;
      status = next;
      refresh();
    } catch { /* Status is retried; explicit evaluation reports failures. */ }
  }

  function rows(): Option[] {
    return [
      { title: "Model: " + (status?.current ?? "none loaded"), value: "model", description: status?.supports_systemone ? "Ready for decisions" : "Load a decision model first", category: "Decisions" },
      { title: "Question", value: "question", description: form.question || "What should the model decide?", category: "Input" },
      { title: "Content (optional)", value: "state", description: form.state.slice(0, 60) || "Text or JSON to evaluate", category: "Input" },
      { title: "Answer type: " + form.kind, value: "kind", category: "Input" },
      ...(form.kind === "yes-no" ? [] : [{ title: form.kind === "score" ? "Levels (lowest to highest)" : "Choices", value: "options", description: form.options.replaceAll("\n", " · ") || "Enter one per line", category: "Input" }]),
      { title: "Image (optional)", value: "image", description: form.image || "PNG, JPEG or WebP file path", category: "Input" },
      // The answer also rides on this row: it stays in view when the full result
      // rows below are cut off on a short terminal.
      { title: busy ? "Evaluating…" : "Run decision", value: "run", description: result ? "Last answer: " + summary(result) : undefined, category: "Actions" },
      { title: "Back to chat", value: "chat", category: "Actions" },
      ...(result ? [{ title: "Answered by " + result.model, value: "result:model", description: "Prediction only; no tools or code actions executed", category: "Result" }, ...answerRows(result), ...(result.answers.answer.score === undefined ? [] : [{ title: "Score", value: "result:score", footer: result.answers.answer.score.toFixed(3), category: "Result" }])] : []),
    ];
  }

  async function edit(key: "question" | "state" | "options" | "image", title: string) {
    const value = await context.ui.dialog.prompt({ title, value: form[key] });
    if (value === undefined) return;
    form = { ...form, [key]: value };
    result = undefined;
  }

  async function kind() {
    const value = await context.ui.dialog.select<Kind>({ title: "Answer type", current: form.kind, options: [
      { title: "Yes / no", value: "yes-no", description: "Probability of yes and no" },
      { title: "Choice", value: "choice", description: "Pick from your own labels" },
      { title: "Score", value: "score", description: "Ordered levels, lowest to highest" },
    ] });
    if (value === undefined) return;
    form = { ...form, kind: value };
    result = undefined;
  }

  async function evaluate() {
    if (busy) return;
    busy = true;
    result = undefined;
    const controller = new AbortController();
    pending = controller;
    refresh();
    try {
      const body: ReturnType<typeof requestFor> & { images?: string[] } = requestFor(form);
      if (form.image.trim()) {
        const file = Bun.file(form.image.trim().replace(/^~\//, (process.env.HOME ?? "") + "/"));
        if (file.size > 5 * 1024 * 1024) throw new Error("Image exceeds 5 MB");
        const ext = form.image.trim().split(".").at(-1)?.toLowerCase();
        const mime = ext === "png" ? "image/png" : ext === "webp" ? "image/webp" : ["jpg", "jpeg"].includes(ext ?? "") ? "image/jpeg" : "";
        if (!mime) throw new Error("Image must be PNG, JPEG or WebP");
        body.images = [`data:${mime};base64,${Buffer.from(await file.arrayBuffer()).toString("base64")}`];
      }
      if (controller.signal.aborted) return;
      const response = await fetch(control + "/decision", { method: "POST", headers, body: JSON.stringify(body), signal: AbortSignal.any([controller.signal, AbortSignal.timeout(65000)]) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error ?? "The decision request did not work");
      if (!pageOpen) return;
      result = data as Result;
    } catch (cause) {
      if (pageOpen && !controller.signal.aborted) error(cause instanceof Error ? cause.message : "The decision request did not work");
    } finally {
      busy = false;
      pending = undefined;
      refresh();
    }
  }

  /** The decision form: a select dialog over the chat, reopened after every edit and status change. */
  async function open() {
    if (pageOpen) return;
    pageOpen = true;
    void poll();
    const timer = setInterval(() => void poll(), 2000);
    try {
      while (pageOpen && !disposed) {
        rerender = false;
        const selection = context.ui.dialog.select<string>({ title: "Decisions · System One", placeholder: "Choose a field or action", options: rows() });
        context.ui.dialog.set({ size: "large" });
        showing = true;
        const value = await selection;
        showing = false;
        if (value === undefined) {
          if (rerender) continue;
          back();
          break;
        }
        if (value === "chat") { back(); break; }
        if (busy) continue;
        // The model picker is a dialog of its own; the form keeps its fields for the next /decide.
        if (value === "model") { back(); context.keymap.dispatch("model.list"); break; }
        if (value === "kind") await kind();
        else if (value === "question") await edit("question", "Decision question");
        else if (value === "state") await edit("state", "Content to evaluate (optional)");
        else if (value === "options") await edit("options", form.kind === "score" ? "Levels: lowest to highest, one per line" : "Choices: one per line");
        else if (value === "image") await edit("image", "Image file path (optional)");
        else if (value === "run") {
          if (status?.state !== "ready" || status?.supports_systemone !== true) error("Select a decision model such as OpenJev using the Model row first");
          else void evaluate();
        }
      }
    } finally {
      clearInterval(timer);
      showing = false;
      pageOpen = false;
    }
  }

  async function choose() {
    const value = await context.ui.dialog.select<string>({ title: "LocalCode mode", current: pageOpen ? "decisions" : "chat", options: [
      { title: "Chat", value: "chat", description: "Ask questions and work on code" },
      { title: "Decisions", value: "decisions", description: "Typed choices, yes/no probabilities and scores" },
    ] });
    if (value === "decisions") await open();
  }

  let changingPort = false;
  let changingServer = false;
  // The /server dialog is a snapshot; while one is open, a start or stop in
  // progress refreshes it when the server settles instead of leaving it stale.
  let serverDialogOpen = false;
  let serverDialogSeq = 0;
  let watching = false;
  const settling = (state: string) => ["loading", "downloading", "stopping"].includes(state);
  async function watchUntilSettled() {
    if (watching) return;
    watching = true;
    try {
      for (let elapsed = 0; elapsed < 600_000; elapsed += 1500) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        const r = await fetch(control + "/server", { headers, signal: AbortSignal.timeout(5000) }).catch(() => undefined);
        // A body that is not JSON (a proxy error page, a cut connection) is a missed poll, not a crash.
        const state = r?.ok ? ((await r.json().catch(() => undefined)) as { state?: string } | undefined)?.state : undefined;
        if (!state || settling(state)) continue;
        if (serverDialogOpen) void server();
        else info(state === "ready" ? "Model server ready" : `Model server ${state}`);
        return;
      }
    } catch { /* Called with void: a failure here must not become an unhandled rejection. */ } finally {
      watching = false;
    }
  }
  async function changeServer(action: "start" | "stop", force = false) {
    if (changingServer) return;
    changingServer = true;
    let confirmStop = false;
    let detail = "";
    try {
      const response = await fetch(control + "/server/" + action, {
        method: "POST", headers, body: JSON.stringify(force ? { force: true } : {}), signal: AbortSignal.timeout(5000),
      });
      const outcome = await response.json() as { error?: string; state?: string; force_required?: boolean };
      if (!response.ok) {
        if (action !== "stop" || outcome.force_required !== true) throw new Error(outcome.error || `HTTP ${response.status}`);
        confirmStop = true;
        detail = outcome.error || "The server may be busy";
      } else info(action === "stop" ? "Stopping shared model server. Chat history stays available." : "Loading model. Refresh /server to check progress.", 8000);
    } catch (cause) {
      error(`Could not confirm server operation: ${cause instanceof Error ? cause.message : String(cause)}. Refresh /server before retrying.`);
      return;
    } finally {
      changingServer = false;
    }
    if (confirmStop) {
      const accepted = await context.ui.dialog.confirm({
        title: "Stop shared model server?",
        message: `${detail} Stop anyway? This interrupts requests in every LocalCode window and connected app, then frees model memory. Saved chat history stays available.`,
      });
      if (accepted === true) await changeServer("stop", true);
      return;
    }
    await server();
  }

  /** The port prompt stays available after a rejected value or a failed change, as a retry. */
  async function changePort(current: number | string | null, entered?: string) {
    const value = await context.ui.dialog.prompt({ title: "New API port (1024–65535 or auto)", value: entered ?? String(current ?? "auto") });
    if (value === undefined || changingPort) return;
    const input = value.trim();
    if (input !== "auto" && (!/^\d+$/.test(input) || Number(input) < 1024 || Number(input) > 65535)) {
      error("Enter a port from 1024 to 65535, or auto");
      return changePort(current, value);
    }
    changingPort = true;
    let moved: { base_url: string };
    try {
      const r = await fetch(control + "/server/port", { method: "POST", headers, body: JSON.stringify({ port: input === "auto" ? null : Number(input) }), signal: AbortSignal.timeout(3000) });
      if (!r.ok) throw new Error((await r.json() as { error: string }).error);
      moved = await r.json() as { base_url: string };
    } catch (e) {
      error(`Could not confirm port change: ${String(e)}. Refresh /server to check the current address.`);
      return changePort(current, value);
    } finally {
      changingPort = false;
    }
    info(`API moved to ${moved.base_url}. Update other apps to use this address; this chat stays connected.`, 8000);
    await server();
  }

  async function server() {
    if (!control) return error("Start LocalCode to manage its model server");
    let info_: { state: string; base_url: string; model?: string; port: number; preferred_port: number | string | null; server_ready: boolean; server_running?: boolean; sleeping?: boolean; warmup?: string; detail?: string; engine?: string; engine_note?: string; budget?: number; ctx?: number; performance?: { decode_tps?: number; prefill_tps?: number; prompt_reuse_estimate_pct?: number }; machine?: { warnings?: string[]; swap_used_bytes?: number; on_battery?: boolean } };
    try {
      const response = await fetch(control + "/server", { headers, signal: AbortSignal.timeout(12000) });
      if (!response.ok) throw new Error(`Server status: HTTP ${response.status}`);
      info_ = await response.json();
    } catch (e) { return error(String(e)); }
    const s = info_;
    const copy = async (value: string, secret = false) => {
      const proc = Bun.spawn(["pbcopy"], { stdin: new Blob([value]), stdout: "ignore", stderr: "ignore" });
      if (await proc.exited !== 0) throw new Error("Could not copy to clipboard");
      info(secret ? "Copied with API key. Keep the clipboard contents private." : "Copied to clipboard");
    };
    if (settling(s.state)) void watchUntilSettled();
    serverDialogOpen = true;
    const seq = ++serverDialogSeq;
    // Only actions belong in the keyboard selection list.
    const perf = s.performance;
    const speed = [
      perf?.decode_tps != null && `${Math.round(perf.decode_tps)} gen`,
      perf?.prefill_tps != null && `${Math.round(perf.prefill_tps)} prompt`,
    ].filter(Boolean).join(" · ");
    const machine = [
      s.machine?.on_battery == null ? "" : s.machine.on_battery ? "Battery" : "Plugged in",
      s.machine?.swap_used_bytes != null && `${(s.machine.swap_used_bytes / 1024 ** 3).toFixed(1)} GB swap`,
    ].filter(Boolean).join(" · ");
    const facts: Array<[string, string]> = [];
    if (s.detail && s.detail !== s.state && s.detail !== "Serving " + s.model?.replace(/^localcode\//, "")) facts.push(["Detail", s.detail]);
    if (s.engine) facts.push(["Engine", s.engine === "localcode" ? "LocalCode's engine (experimental)" : "llama.cpp"]);
    if (s.engine === "llama.cpp" && s.engine_note) facts.push(["Why llama.cpp", s.engine_note]);
    for (const warning of s.machine?.warnings ?? []) facts.push(["Warning", warning]);
    if (s.sleeping) facts.push(["Memory", "Freed while idle. The model loads again with the next request"]);
    if (s.ctx) facts.push(["Server context", s.ctx.toLocaleString() + " tokens"]);
    if (s.budget) facts.push(["Compaction budget", s.budget.toLocaleString() + " tokens"]);
    if (speed) facts.push(["Speed (tok/s)", speed]);
    if (perf?.prompt_reuse_estimate_pct != null) facts.push(["Prompt reuse", `${Math.round(perf.prompt_reuse_estimate_pct)}% (estimate)`]);
    if (machine) facts.push(["Mac", machine]);
    if (s.warmup && !["disabled", "idle"].includes(s.warmup)) {
      facts.push(["Warm start", s.warmup === "warming" ? "warming up" : s.warmup === "warm" ? "ready" : s.warmup === "cold" ? "cold (first use)" : s.warmup]);
    }
    const value = await context.ui.dialog.select<string>({ title: "Model server · " + s.state, options: [
      // Status rows are information: clicking one does nothing (no close-and-reopen flash).
      ...facts.map(([title, description], index) => ({ title, value: `fact:${index}`, description, category: "Status", info: true })),
      { title: "Copy base URL", value: "url", description: s.base_url, category: "Connection" },
      ...(s.model ? [{ title: "Copy model ID", value: "model", description: s.model, category: "Connection" }] : []),
      { title: "Copy API key", value: "key", description: "Private: only for clients you trust", category: "Connection" },
      { title: "Copy curl example", value: "curl", description: "Includes your API key", category: "Connection" },
      { title: "Change API port", value: "port", description: `Now ${s.port} · saved: ${s.preferred_port ?? "automatic"}`, category: "Connection" },
      ...(!["loading", "downloading", "stopping"].includes(s.state) ? [{
        title: s.server_running ? "Stop model server" : "Start model server",
        value: s.server_running ? "stop" : "start",
        description: s.server_running ? "Frees model memory for every window and app" : "Reloads the previous model",
        category: "Server",
      }] : []),
      { title: "Refresh", value: "refresh", description: "", category: "Server" },
    ] }).finally(() => { if (seq === serverDialogSeq) serverDialogOpen = false; });
    if (value === undefined) return;
    if (value === "refresh" || value.startsWith("fact:")) return server();
    if (value === "start" || value === "stop") return changeServer(value);
    if (value === "port") return changePort(s.preferred_port);
    const key = process.env.LOCALCODE_SERVER_KEY;
    if ((value === "key" || value === "curl") && !key) return error("API key unavailable; use localcode api --show-key in a terminal");
    const text = value === "url" ? s.base_url : value === "model" ? s.model : value === "key" ? key : `curl '${s.base_url}/models' -H 'Authorization: Bearer ${key}'`;
    if (text) await copy(text, value === "key" || value === "curl").catch((e) => error(String(e)));
  }

  async function connect() {
    if (!control) return error("Start LocalCode to connect other apps");
    let s: ConnectInfo;
    try {
      const response = await fetch(control + "/server", { headers, signal: AbortSignal.timeout(12000) });
      if (!response.ok) throw new Error(`Server status: HTTP ${response.status}`);
      s = await response.json() as ConnectInfo;
    } catch (e) { return error(String(e)); }
    const dot = s.server_ready ? "●" : "○";
    const state = s.sleeping ? "idle, model unloaded" : s.state;
    const value = await context.ui.dialog.select<string>({
      title: `Connect · ${dot} localhost:${s.port} · ${state}`,
      options: connectRows(s),
    });
    if (value === undefined) return;
    const key = process.env.LOCALCODE_SERVER_KEY;
    if (CONNECT_SECRET.has(value) && !key) return error("API key unavailable; use localcode api --show-key in a terminal");
    const text = connectText(value, s, key);
    if (!text) return connect();
    const proc = Bun.spawn(["pbcopy"], { stdin: new Blob([text]), stdout: "ignore", stderr: "ignore" });
    if (await proc.exited !== 0) return error("Could not copy to clipboard");
    info(CONNECT_SECRET.has(value) ? "Copied with API key. Keep the clipboard contents private." : "Copied to clipboard");
  }

  context.keymap.layer(() => ({ mode: "global", commands: [
    { id: "localcode.connect", title: "Connect other apps to LocalCode", group: "LocalCode", palette: true, slash: { name: "connect" }, run: () => void connect() },
    { id: "localcode.server", title: "Model server connection and port", group: "LocalCode", palette: true, slash: { name: "server" }, run: () => void server() },
    { id: "localcode.mode", title: "Choose Chat or Decisions", group: "LocalCode", palette: true, slash: { name: "mode" }, run: () => void choose() },
    { id: "localcode.decide", title: "Open decision mode", group: "LocalCode", palette: true, slash: { name: "decide" }, run: () => void open() },
  ] }));
  const startup = process.env.LOCALCODE_MODE === "decisions" ? setTimeout(() => void open(), 100) : undefined;
  return () => {
    disposed = true;
    clearTimeout(startup);
    pending?.abort();
    if (pageOpen) { pageOpen = false; context.ui.dialog.clear(); }
  };
}
