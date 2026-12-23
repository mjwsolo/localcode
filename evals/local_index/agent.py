"""LocalCode as a Harbor agent: the Linux build of this checkout's UI and its plugin, in the task's container,
with the model on the Mac. run.py writes the bundle LOCALCODE_INDEX_BUNDLE points at."""
import json
import os
import shlex
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

BUNDLE = Path(os.environ["LOCALCODE_INDEX_BUNDLE"])
INFO = json.loads((BUNDLE / "bundle.json").read_text())
ROOT = "/opt/lc"

# DeepSWE's images hold the upstream repository's later branches and tags, the solution among them. The index
# drops everything past the task's own commit before the agent starts, and so does this.
STRIP_HISTORY = r"""
cd /app 2>/dev/null && [ -d .git ] || exit 0
git config --global --add safe.directory /app
H=$(git rev-parse HEAD) || exit 1
for r in $(git remote); do git remote remove "$r"; done
git for-each-ref --format='%(refname)' --no-merged "$H" | xargs -r -n1 git update-ref -d
rm -f .git/FETCH_HEAD .git/ORIG_HEAD .git/MERGE_HEAD
git reflog expire --expire=now --all; git gc --prune=now --quiet || true
[ -z "$(git for-each-ref --no-merged "$H")" ]
"""


class LocalCode(BaseAgent):
    @staticmethod
    def name() -> str:
        return "localcode"

    def version(self) -> str:
        return INFO["localcode"]

    async def _must(self, environment: BaseEnvironment, command: str) -> None:
        result = await environment.exec(command)
        if result.return_code:
            raise RuntimeError(f"{command.strip().splitlines()[0]}: {(result.stderr or result.stdout or '')[-400:]}")

    async def setup(self, environment: BaseEnvironment) -> None:
        await self._must(environment, f"mkdir -p {ROOT}/home/cache/localcode-agent/bin")
        await environment.upload_file(BUNDLE / "localcode", f"{ROOT}/localcode")
        await environment.upload_dir(BUNDLE / "plugin", f"{ROOT}/plugin")
        await environment.upload_file(BUNDLE / "config.json", f"{ROOT}/config.json")
        rg = f"{ROOT}/home/cache/localcode-agent/bin/rg"   # where the UI keeps the copy it downloads itself
        await environment.upload_file(BUNDLE / "rg", rg)
        await self._must(environment, f"chmod +x {ROOT}/localcode {rg} && {rg} --version")
        if INFO["strip_history"]:
            await self._must(environment, STRIP_HISTORY)

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        home = f"{ROOT}/home"
        env = {"LOCALCODE_CONFIG": f"{ROOT}/config.json", "OPENCODE_CONFIG": f"{ROOT}/config.json",
               "XDG_CONFIG_HOME": f"{home}/config", "XDG_DATA_HOME": f"{home}/data",
               "XDG_CACHE_HOME": f"{home}/cache", "XDG_STATE_HOME": f"{home}/state",
               "LOCALCODE_CONTEXT": "minimal", "LOCALCODE_VERSION": INFO["localcode"],
               "LOCALCODE_DISABLE_PROJECT_CONFIG": "1", "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
               "OPENCODE_DISABLE_CLAUDE_CODE_SKILLS": "1"}
        logs = self.environment_logs_dir
        await environment.exec(f"mkdir -p {logs}")
        await environment.exec(
            f"{ROOT}/localcode run --format json -m localcode/{shlex.quote(INFO['alias'])} {shlex.quote(instruction)} "
            f"> {logs}/localcode.jsonl 2> {logs}/localcode.err", env=env, timeout_sec=None)
