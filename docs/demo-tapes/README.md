# Demo recordings

## README demo (`readme/`)

The README GIF and the landing-page video are one real LocalCode 0.6.0 run, cut like a
short launch video. Nothing in the window is drawn: the terminal is the real TUI filmed
by VHS, the browser window is the page the agent wrote, filmed by Playwright. The only
drawn parts are the wallpaper, window frames, captions, the speed pill and the two cards.

Script (28.8 s):

| Time | Shot | Caption |
| --- | --- | --- |
| 0.0 | Intro card: logo, "A coding agent that runs on your Mac." | |
| 2.6 | LocalCode home screen, Qwen 4 35B (Q4) loaded, 1x | Qwen 4 35B, running on this Mac. |
| 4.0 | The prompt being typed, 4x | Ask for a real app: an agent trace viewer. |
| 7.2 | The agent planning, writing `index.html` and checking it, 10x | It plans, writes the code and checks its own work. |
| 14.8 | Its summary, "Completed in 1m 17s", 1x | Done in 1m 17s, on a local model. |
| 17.3 | The viewer it built, served on `localhost:8000`, loaded with the trace of this same run (`trace_export.py`), one row expanded, 1x | The viewer it built, replaying its own run. |
| 25.4 | Outro card: tagline and `uv tool install localcode` | |

The prompt is in `readme/prompt.txt`. The take is unedited apart from the speed ramps;
the agent's own files are filmed as written, with its sample `trace.jsonl` swapped for
the export of the real session so the viewer shows the run you just watched.

To rebuild (needs vhs, tmux, ffmpeg, Python with Pillow, numpy and Playwright, and the
Qwen 4 35B-A3B Q4 files already downloaded):

    cd docs/demo-tapes/readme
    VENV=/path/to/venv-with-localcode ./record.sh          # real take into takef/
    S=/private/tmp/lcdemo/home/code/trace-viewer
    python3 trace_export.py /private/tmp/lcdemo/home/.local/share/localcode-agent/opencode.db "$S/trace.jsonl"
    (cd "$S" && python3 -m http.server 8000 --bind 127.0.0.1 &)
    python3 film_page.py http://localhost:8000/ viewf view_plan.json
    python3 build.py cut.json takef viewf ../../public/demo/localcode-demo.mp4 ../../assets/demo/localcode-demo.gif

`record.sh` makes a throwaway HOME under `/private/tmp/lcdemo`, so no personal path or
account name reaches the screen, and `drive.py` types the prompt and answers LocalCode's
own permission prompts with "Allow once". Every run of the model is different: check the
take's frames, then set the source seconds in `cut.json` to match. Check every frame for
personal details before committing.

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
