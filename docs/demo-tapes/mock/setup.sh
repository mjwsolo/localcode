#!/usr/bin/env bash
# Usage: setup.sh <name> [project]   -> prepares a throwaway HOME + workspace, starts the mock, writes env.sh
set -euo pipefail
CAP="$(cd "$(dirname "$0")" && pwd -P)"
W="${CAP_WORKTREE:-$(cd "$CAP/../../.." && pwd -P)}"
name="$1"; proj="${2:-retry-demo}"
root="${CAP_OUT:-/tmp/localcode-capture}/run/$name"; home="$root/home"; ws="$home/code/$proj"
pkill -f "capture_mock.py .*--cap-$name" 2>/dev/null || true
rm -rf "$root"; mkdir -p "$ws"
printf 'def retry(times):\n    pass\n' > "$ws/retry.py"
cat > "$ws/test_retry.py" <<'PY'
from retry import retry

calls = []


@retry(times=3)
def flaky():
    calls.append(1)
    if len(calls) < 3:
        raise ValueError("boom")
    return "ok"


def test_retries_until_success():
    assert flaky() == "ok"
    assert len(calls) == 3
PY
(cd "$ws" && git init -q -b main && git -c user.name=demo -c user.email=demo@example.invalid add -A && git -c user.name=demo -c user.email=demo@example.invalid commit -qm init)
port=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
CAP_SRC="$W/src" CAP_MOCK="$W/tests/e2e/mock_server.py" CAP_OVERRIDES="$CAP/overrides.py" E2E_HOME="$home" E2E_WS="$ws" \
  nohup python3 "$CAP/capture_mock.py" "$port" ${CAP_MOCK_ARGS:-} --cap-$name >"$root/mock.log" 2>&1 &
for i in $(seq 50); do curl -sf "http://127.0.0.1:$port/health" >/dev/null && break; sleep 0.1; done
alias=$(curl -s "http://127.0.0.1:$port/status" | python3 -c 'import json,sys;print(json.load(sys.stdin)["current"] or "")')
PYTHONPATH="$W/src" python3 -c "import sys; from pathlib import Path; from localcode.ui.launch import write_config; write_config(Path(sys.argv[1]), port=int(sys.argv[2]), ctx=32768, alias=(sys.argv[3] or None))" "$home/session.json" "$port" "$alias"
mkdir -p "$home/.config/localcode-agent"; : > "$home/.zshenv"; : > "$home/.zshrc"
[ -n "${CAP_AUTOAPPROVE:-}" ] && echo '{"session":{"permissions":"autoaccept"}}' > "$home/.config/localcode-agent/cli.json"
cat > "$root/env.sh" <<ENV
export HOME="$home" XDG_DATA_HOME="$home/.local/share" XDG_CONFIG_HOME="$home/.config" XDG_CACHE_HOME="$home/.cache" XDG_STATE_HOME="$home/.local/state"
export LOCALCODE_CONFIG="$home/session.json" LOCALCODE_CONTROL_URL="http://127.0.0.1:$port" LOCALCODE_CONTROL_TOKEN=e2e-token LOCALCODE_TEST_HOME="$home" LOCALCODE_AGENT_RUN_DIR="$home/run"
export OPENCODE_DISABLE_LSP_DOWNLOAD=1 OPENCODE_DISABLE_CLAUDE_CODE_SKILLS=1 LOCALCODE_DISABLE_PROJECT_CONFIG=1 OPENCODE_DISABLE_PROJECT_CONFIG=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost TERM=xterm-256color COLORTERM=truecolor LANG=en_US.UTF-8
export CAP_UI="$W/src/localcode/bin/localcode-ui" CAP_ALIAS="$alias" CAP_PORT=$port
cd "$ws"; export PWD="$ws" ZDOTDIR="$home" SHELL=/bin/zsh
ENV
printf 'source "%s"\nclear\nexec "$CAP_UI" -m "localcode/$CAP_ALIAS"\n' "$root/env.sh" > "$root/go.sh"
echo "$root"
