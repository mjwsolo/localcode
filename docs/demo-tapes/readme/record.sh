#!/bin/bash
# Record the real LocalCode take for the README demo.
# A throwaway HOME under /private/tmp, a tmux session with a clean environment, VHS filming the attached client,
# and drive.py typing the prompt. Needs: vhs, tmux, a venv with localcode installed (VENV), the Qwen 4 35B-A3B
# Q4 files already downloaded (MODELS), node on PATH.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
DEMO=${DEMO:-/private/tmp/lcdemo}; H=$DEMO/home
VENV=${VENV:?path to a venv with localcode installed}
MODELS=${MODELS:-$HOME/.local/share/localcode/models}
mkdir -p $H/.local/share/localcode $H/.local/state/localcode-agent $H/code $DEMO/bin $DEMO/tmp
ln -sfn "$MODELS" $H/.local/share/localcode/models
ln -sf "$(command -v node)" $DEMO/bin/node
# long listings show numeric owners, so no account name reaches the screen
cat > $DEMO/bin/ls <<'LS'
#!/bin/bash
for a in "$@"; do case "$a" in --) break;; -*l*) exec /bin/ls -n "$@";; esac; done
exec /bin/ls "$@"
LS
chmod +x $DEMO/bin/ls
rm -rf $H/.local/share/localcode-agent $H/.local/state/localcode-agent/prompt-history.jsonl $H/.local/state/localcode-agent/latest
# the project starts with the design kit (tokens, components and a guide) in design/
rm -rf $H/code/trace-viewer; mkdir -p $H/code/trace-viewer/design; cp "$HERE"/kit/* $H/code/trace-viewer/design/
git -C $H/code/trace-viewer init -q -b main; git -C $H/code/trace-viewer add -A
git -C $H/code/trace-viewer -c user.name=demo -c user.email=demo@example.com commit -q -m init
tmux -L lcdemo kill-server 2>/dev/null || true
tmux -L lcdemo -f "$HERE/tmux.conf" new-session -d -s demo -x 84 -y 24 -c $H/code/trace-viewer \
  env -i HOME=$H BASH_SILENCE_DEPRECATION_WARNING=1 USER=demo LOGNAME=demo TERM=tmux-256color COLORTERM=truecolor \
  LANG=en_US.UTF-8 TMPDIR=$DEMO/tmp/ PATH=$VENV/bin:$DEMO/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin PS1='\W $ ' \
  bash --noprofile --norc
rm -rf "$HERE/takef"
python3 "$HERE/drive.py" $H "$HERE/prompt.txt" "$HERE/take.events.json" > "$HERE/drive.log" 2>&1 &
(cd "$HERE" && vhs take.tape > take.log 2>&1)
wait
tmux -L lcdemo kill-server 2>/dev/null || true
echo "frames: $(ls "$HERE/takef" | wc -l)"
