/**
 * The same actions with no LocalCode window open. `localcode mcp serve` runs this file with the bundled runtime:
 * the request arrives on stdin, the answer leaves on stdout. The person is asked with a macOS dialog, and the
 * caller opens LocalCode when the answer names a model to `open`.
 */
import { askOutside, control, NeedsConfirm, savedServers, type Outside, installedSkills, type ControlInput, type InstalledModel } from "./control";

const { request, models, python } = (await Bun.stdin.json()) as { request: ControlInput & Outside; models: InstalledModel[]; python: string };

// The text is an argument, never part of the script. Esc, Reject and no answer are all a no.
const SCRIPT = `on run argv
  set r to display dialog (item 1 of argv) with title "LocalCode" buttons {"Reject", "Allow once"} default button "Reject" cancel button "Reject" with icon caution giving up after 240
  if gave up of r then error "no answer"
end run`;

let open: string | undefined;
try {
  const message = await control(request, {
    servers: async () => savedServers(),
    skills: () => installedSkills(),
    ask: askOutside(request, async (what) => {
      const dialog = Bun.spawn(["/usr/bin/osascript", "-e", SCRIPT, `Another app asks LocalCode to:\n\n${what}`], { stdout: "ignore", stderr: "ignore" });
      if ((await dialog.exited) !== 0) throw new Error("The user said no. Nothing was changed.");
    }),
    async window() { return undefined; },
    models: async () => ({ current: undefined, models }),
    // Opening a downloaded model gives nobody any access, and an open window switches without asking too.
    async switchModel(model) {
      open = model.alias;
      return `Opening LocalCode with ${model.alias}.`;
    },
    async computerUse(on) {
      const code = "import sys\nfrom localcode import addons, hf_community\non = sys.argv[1] == '1'\n" +
        "if on and not hf_community.experiment_on('computer'): sys.exit('Turn on Computer use in /settings first.')\n" +
        "try: addons.set_enabled(addons.ADDONS['computer-use'], on)\nexcept ValueError as e: sys.exit(str(e))";
      const run = Bun.spawn([python, "-c", code, on ? "1" : "0"], { stdout: "ignore", stderr: "pipe" });
      const error = await new Response(run.stderr).text();
      if ((await run.exited) !== 0) throw new Error(error.trim().split("\n").at(-1) || "Computer use could not be changed.");
    },
  });
  console.log(JSON.stringify({ ok: true, message, open }));
} catch (error) {
  console.log(JSON.stringify({ ok: false, message: error instanceof Error ? error.message : String(error), ...(error instanceof NeedsConfirm ? { confirm: error.what } : {}) }));
}
