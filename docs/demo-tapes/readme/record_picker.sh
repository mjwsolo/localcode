#!/bin/bash
# Record the real model picker for the README demo: /models, a Hugging Face search, one model's sizes.
# A stand-in model server that never loads anything keeps the GPU free; the picker itself is the real one.
# It is filmed as a 64 GB Mac (LOCALCODE_RAM_GB), so the Free RAM column shows that tier and not the recording
# machine. That column needs a window of about 110 columns, hence the slightly smaller font in settings_picker.tape.
# Needs: vhs, tmux, a venv with localcode installed (VENV), Qwen 4 35B-A3B Q4 already downloaded (MODELS).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
DEMO=${DEMO:-/private/tmp/lcdemo}; H=$DEMO/home
VENV=${VENV:?path to a venv with localcode installed}
MODELS=${MODELS:-$HOME/.local/share/localcode/models}
mkdir -p $H/.local/share/localcode $H/.local/state/localcode-agent $H/code/trace-viewer $DEMO/bin $DEMO/tmp
ln -sfn "$MODELS" $H/.local/share/localcode/models
printf '#!/bin/sh\nexec sleep 100000\n' > $DEMO/bin/no-model-server; chmod +x $DEMO/bin/no-model-server
tmux -L lcdemo kill-server 2>/dev/null || true
tmux -L lcdemo -f "$HERE/tmux.conf" new-session -d -s demo -x 112 -y 31 -c $H/code/trace-viewer \
  env -i HOME=$H BASH_SILENCE_DEPRECATION_WARNING=1 USER=demo LOGNAME=demo TERM=tmux-256color COLORTERM=truecolor \
  LANG=en_US.UTF-8 TMPDIR=$DEMO/tmp/ LOCALCODE_RAM_GB=64 LOCALCODE_LLAMA_SERVER=$DEMO/bin/no-model-server \
  PATH=$VENV/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin PS1='\W $ ' bash --noprofile --norc
cd "$HERE"; rm -rf pickf
python3 drive_picker.py > drive_picker.log 2>&1 &
vhs picker.tape > picker.log 2>&1
wait
tmux -L lcdemo kill-server 2>/dev/null || true
echo "frames: $(ls pickf | wc -l)"
