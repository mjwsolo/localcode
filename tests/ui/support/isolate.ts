// Preloaded for every test file (bunfig.toml): the plugin keeps per-project state and its log under
// XDG_DATA_HOME, so tests write to a throwaway folder, never the user's own.
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

process.env.XDG_DATA_HOME = mkdtempSync(join(tmpdir(), "localcode-ui-tests-data-"));
