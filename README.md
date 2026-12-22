<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mjwsolo/localcode/main/docs/assets/logo/mascot-lockup-dark.png">
    <img alt="localcode" src="https://raw.githubusercontent.com/mjwsolo/localcode/main/docs/assets/logo/mascot-lockup-light.png" width="380">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/pypi/v/localcode?style=flat-square&labelColor=0B0E11&color=5B86FF" alt="PyPI">
  <img src="https://img.shields.io/badge/license-Apache_2.0-5B86FF?style=flat-square&labelColor=0B0E11" alt="License">
  <img src="https://img.shields.io/badge/python-3.10+-5B86FF?style=flat-square&labelColor=0B0E11" alt="Python">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-5B86FF?style=flat-square&labelColor=0B0E11" alt="Platform">
</p>

<p align="center">
  <strong>Agentic coding. Local models. On your Mac.</strong>
</p>

<p align="center">
  <a href="https://mjwsolo.github.io/localcode/"><img src="https://raw.githubusercontent.com/mjwsolo/localcode/main/docs/assets/demo/localcode-demo.gif" alt="LocalCode 0.6.0 on a Mac: pick an open model in /models or search Hugging Face, choose a size by the memory it leaves free, then one prompt to Qwen 4 35B builds an agent trace viewer from a design kit, the agent checks its work, and the viewer replays the run that built it." width="900"></a>
</p>

## Install

```bash
uv tool install localcode
```

## Run

```bash
cd your-project
localcode
```

To use the running model from another local app, open `/server` or run `localcode api` for its
OpenAI compatible endpoint. See the [Local API guide](https://mjwsolo.github.io/localcode/guides/local-api/).

To run one task from a script, use `localcode run "task" --dir folder`. To measure a model's speed, use `localcode bench`. See the [CLI reference](https://mjwsolo.github.io/localcode/reference/cli/).

## Use LocalCode from your phone or another computer

Any Mac can serve LocalCode by itself, with no one at the keyboard, and you use it from your
phone or laptop in the browser. It works over [Tailscale](https://tailscale.com/download): install
it on the Mac and on the phone, and sign in to the same account on both.

```bash
localcode serve --install   # keep serving in the background: starts now, at every login and after a crash
localcode remote pair       # shows a code: scan it with the phone, then type the six digits it shows
```

Bookmark the address the phone opens (in Safari: Share, then Add to Home Screen). `localcode serve --status`
shows the address, the model and the paired devices. `localcode remote devices` lists the devices and
`localcode remote signout "My iPhone"` signs one device out, and `localcode remote signout` signs them all out. Pairing also works over `ssh -t`. See [Serve a Mac](https://mjwsolo.github.io/localcode/guides/serve/). To control a LocalCode window you already have open, use `/remote` ([iPhone guide](https://mjwsolo.github.io/localcode/guides/iphone/), Experimental).

The Mac serves the model you used last, or the best one already downloaded; with none, pick and download
one from the phone. Opening and closing LocalCode in a terminal on the same Mac shares that model and
never stops it. While it shares, the Mac does not go to sleep on its own, also on battery. Stop serving
with `localcode serve --uninstall`.

## What it does

- Reads and edits files in your project
- Runs your tests, builds, Git and shell commands inside the project on its own, and asks before touching anything outside it
- Searches code by name, content or structure
- Scaffolds and launches apps, then checks that they respond
- Remembers the task across messages

## Use it from Claude Code, Codex and other apps

LocalCode is also an MCP server. Other apps can give it coding tasks, ask your local model questions, and control it: switch models, set the thinking level, turn MCP servers and skills on or off.

```bash
claude mcp add localcode -- localcode mcp serve   # Claude Code
codex mcp add localcode -- localcode mcp serve    # Codex
```

Anything that adds, removes or turns something on asks you first. See the [LocalCode MCP guide](https://mjwsolo.github.io/localcode/guides/localcode-mcp/).

## Requirements

- Mac with Apple Silicon, macOS 13 or newer
- 16 GB unified memory or more
- Python 3.10 or newer
- Disk space for LocalCode and your chosen model (download sizes below)

## Models

Choose from **15 models**, each in several sizes, for coding and image input. Models download from Hugging Face. Downloads run in parallel and can resume if interrupted. Switch with `/models`, which also searches Hugging Face for any other GGUF model. LocalCode recommends the most capable one that fits your Mac's memory and marks it with a star.

| Model | Smallest download | Largest download |
| --- | ---: | ---: |
| [Gemma 4 12B](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) | 4.7 GB | 24.3 GB |
| [Qwen 3.8 27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | 6.2 GB | 54.7 GB |
| [Inkling 2 Mini 26B-A5B](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 7.8 GB | 22.9 GB |
| [North Mini Code 30B-A3B](https://huggingface.co/unsloth/North-Mini-Code-1.0-GGUF) | 9.4 GB | 61.0 GB |
| [Gemma 4 26B-A4B](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | 10.4 GB | 51.0 GB |
| [Qwen 3.6 35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | 10.5 GB | 69.8 GB |
| [Flint 1.1 40B-A2.5B](https://huggingface.co/unsloth/flint-v1.1-GGUF) | 11.4 GB | 79.6 GB |
| [Muse Glimmer 30B](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF) | 12.4 GB | 57.4 GB |
| [Muse Glimmer 1.5 30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 15.7 GB | 55.7 GB |
| [Gemma 4 Diffusion 26B-A4B](https://huggingface.co/unsloth/diffusiongemma-26B-A4B-it-GGUF) | 16.8 GB | 50.5 GB |
| [Qwen 4 35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 21.3 GB | 112.8 GB |
| [Kolibri 1 78B-A3B](https://huggingface.co/Hob-forge/Kolibri-1-GGUF) | 28.6 GB | 83.1 GB |
| [NemoChonk Nano 95B-A7B](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 53.4 GB | 58.0 GB |
| [DeepSeek V4 Flash 284B-A13B](https://huggingface.co/unsloth/DeepSeek-V4-Flash-Vision-Exp-GGUF) | 82.4 GB | 161.9 GB |
| [DeepSeek V4.1 Flash 1214](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 233.0 GB | 233.0 GB |

## Optimisations

What LocalCode adds on top of the stock model server to make local models faster and better at coding.

Speed
- Drafting: the vendor's own drafter guesses tokens ahead (about 2x faster replies on Gemma 4, Qwen 3.6, Qwen 3.8 and Muse Glimmer)
- Copy drafting: when the model rewrites a file it already read, it copies instead of generating (3.5 to 4x faster on rewrites)
- Prompt cache reuse: the system prompt stays the same every turn, so the model only reads what is new
- Warm-up: the first request's prompt is read while the model loads, so your first message starts sooner
- Precompiled GPU kernels: no half-minute shader compile on first start
- Threads matched to your Mac's performance cores
- Flash attention on by default
- Inkling 2: its experts run on the GPU (were silently on the CPU, about 5x slower), banded attention and a fused activation op halve its GPU memory and read prompts 20 to 30% faster
- Downloads run in parallel, resume if interrupted, and keep going while you use another model

Memory
- 8-bit KV cache by default: half the memory of full precision, so longer context fits
- Inkling 2 uses a 16-bit cache instead: its attention reads it directly, so long prompts read 1.4 to 1.8x faster and it needs 3.3 GB less memory at 128K context
- Context sized from what the server reports, so long chats compact before they run out of room
- The picker recommends the most capable model that fits your Mac

Quality
- Thinking is off by default for models that can turn it off, so answers come straight away; models that always think use their low level, and one that gets stuck thinking is recovered instead of failing
- Plan panel: the model keeps a task list and is reminded to update it
- Stuck detection: a model that makes no progress, or keeps failing the same check, is nudged to change approach and then stopped so it reports what it has
- Every release is tested live on every model (load, reply, tool calls, images) before it ships

## Network

Inference is local. For verified models, LocalCode can download a missing drafter in the background for the next launch. Three features use the network: model downloads, the `web_search` and `web_fetch` tools, and any MCP servers you add. `/remote` and `localcode serve` listen on your Tailscale address only while they are on. See [Network Boundary](https://mjwsolo.github.io/localcode/concepts/network-boundary/) for the full list.

## Why local?

Powerful, personal AI should work for everyone, on any device, anywhere. That means running it locally. localcode is a first step.

## Sponsors

To sponsor localcode, [reach out](https://github.com/mjwsolo/localcode).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache 2.0. See [LICENSE](LICENSE).

<!-- mcp-name: io.github.mjwsolo/localcode -->
