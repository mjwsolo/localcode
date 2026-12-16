# Demo recordings

The README aquarium is a 13-second illustration. It uses synthetic interactions and
shows the result of a follow-up edit. The timing is illustrative. To rebuild it on
a Mac with Node and ffmpeg, run these commands from the repository root.

    work=$(mktemp -d)
    cp docs/demo-tapes/aquarium.cjs "$work/"
    npm install --prefix "$work" --no-save --ignore-scripts @napi-rs/canvas@0.1.80
    node "$work/aquarium.cjs" | ffmpeg -y -f rawvideo -pix_fmt rgba -s 960x500 -r 25 -i - -filter_complex 'split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle' -loop 0 docs/assets/demo/localcode-demo.gif

The step-by-step GIFs under `docs/public/demo/` are recorded from the real app with
[vhs](https://github.com/charmbracelet/vhs). Re-record after any change to
the first-run flow:

    brew install vhs gifsicle
    # a project with a failing test, and the model already downloaded
    cd docs/demo-tapes && ./record.sh

The `.tape` files in this folder drove localcode 0.4.2 in `/private/tmp/retry-demo`. `record.sh`
captures PNG frames with VHS, builds crisp GIFs with ffmpeg, checks
that pytest passes after the full-turn take, and copies the assets into
place. The shorter verification GIF comes from the edit-and-test frames of
that same take. The full terminal, including its status line, stays in frame.

The model must already be downloaded. The recorder links downloaded GGUFs into
`/private/tmp/localcode-models` so the picker does not show a personal path.
If a model server is already running, it must use that temporary models folder
and have `Qwen3.6-35B-A3B-UD-Q8_K_XL` loaded; the script checks both before
recording. Restore your usual model folder afterward.

## Mock captures (current GIFs and stills)

Since 0.5.49 the three first-change GIFs, the hero poster and the import
screenshot are recorded from the real interface against the e2e mock model
server instead of a real model, so no GPU is needed and nothing personal is on
screen. `mock/` holds the setup: `setup.sh` starts `tests/e2e/mock_server.py`
with `mock/overrides.py` (catalog names, a Qwen 3.6 quant list and a scripted
retry-decorator turn), writes a throwaway HOME with the workspace under
`~/code/<project>`, and `cap.sh` records PNG frames with VHS:

    cd docs/demo-tapes/mock
    CAP_COMMON=common-gif.tape ./cap.sh step4 step4.tape      # GIF takes
    CAP_COMMON=common-big.tape ./cap.sh import import.tape    # 2x stills
    CAP_COMMON=common-poster.tape ./cap.sh poster poster.tape aquarium

Frames land in `/tmp/localcode-capture/o-<name>/f.png`. Build GIFs from the
`frame-text-*.png` files with ffmpeg and gifsicle, as `record.sh` does; crop
stills and save them as webp with `cwebp`. Check every frame for personal paths
before committing.
