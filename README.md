<p align="center">
  <img alt="localcode" src="https://raw.githubusercontent.com/mjwsolo/localcode/main/docs/assets/logo/lockup-dark-v2.png" width="420">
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
  <a href="https://mjwsolo.github.io/localcode/"><img src="https://raw.githubusercontent.com/mjwsolo/localcode/main/docs/assets/demo/localcode-demo.gif" alt="localcode: /models picks a model that fits the Mac, then the agent builds a pixel-art aquarium page, checks it, and the page runs with fish that eat the food you drop" width="900"></a>
</p>

## Install

```bash
uv pip install localcode
```

Upgrade with `uv pip install -U localcode`.

## Run

```bash
cd your-project
localcode
```

To use the running model from another local app, open `/server` or run `localcode api` for its
OpenAI compatible endpoint. See the [Local API guide](https://mjwsolo.github.io/localcode/guides/local-api/).

## Use it in VS Code

```bash
localcode vscode
```

Adds the LocalCode extension to VS Code, Cursor, Windsurf and VSCodium (whichever are installed).
In the editor, `Ctrl+Cmd+L` opens LocalCode beside your code with the current file in the prompt, and
`Ctrl+Cmd+K` adds the file and the selected lines, such as `@src/app.ts#L10-24`. The extension opens
no network port: it runs `localcode` in a terminal and pastes references into it.

## Control it from your iPhone (experimental)

Turn it on in `/settings` → Experimental → "Remote control from your phone", then type `/remote` and
follow the steps on screen; everything is set up from inside LocalCode. If the Mac has no Tailscale
yet, LocalCode shows the download size and, when you agree, installs Tailscale's official app (it
checks that Apple has notarized it and that it is signed by Tailscale Inc.), asking for your Mac
password once. Sign in with the QR code, scan the next code to get Tailscale on the iPhone, then scan
the pairing code and type the six digits the iPhone shows into LocalCode. The phone opens the chat
that is open on the Mac and stays live on both screens. Everything you do in LocalCode works there
too: prompts, permission answers, `/models` (switch and download), `/vision`, `/bench`, `/mcps`
(and import), `/skills`, `/permissions`, `/server`, `/status`, `/thinking`, `/cd`, and
light and dark. In Safari, Share, then Add to Home Screen keeps it one tap away.

It runs over [Tailscale](https://tailscale.com) (free, on the Mac and the iPhone with the same account),
so it works from anywhere, encrypted end to end, with no relay or LocalCode account.

- Only devices signed in to your own Tailscale account can connect. Each QR code works once, for 5
  minutes, and a scan only asks: nothing gets in until you type its six digits on the Mac.
- A paired phone can do anything you can do in LocalCode, including running commands on the Mac.
  Pairing new devices is only ever approved on the Mac.
- `/remote` lists paired devices, `r` signs them all out (signing out ends access; it does not undo
  what was done), and unused ones expire after 30 days. Nothing is reachable until you run `/remote`,
  and sharing stops when you press `s`, switch the setting off, or quit.

## What it does

- Reads and edits files in your project
- Runs your tests, builds, Git and shell commands inside the project on its own, and asks before touching anything outside it
- Searches code by name, content or structure
- Scaffolds and launches apps, then checks that they respond
- Remembers the task across messages

## Requirements

- Mac with Apple Silicon, macOS 13 or newer
- 16 GB unified memory or more
- Python 3.10 or newer
- Disk space for LocalCode and your chosen model (download sizes below)

## Models

Choose from **11 models**, each in several quant sizes, for coding and image input. Models download from Hugging Face. Downloads run in parallel and can resume if interrupted. Switch with `/models`. LocalCode recommends the most capable one that fits your Mac's memory and marks it with a star.

Speed: Gemma 4, Qwen 3.6, Muse Glimmer and Qwen 3.8 draft tokens with the vendor's own speculative drafter, which downloads with the model. The model server's GPU kernels ship precompiled, so the first start after an install is quicker.

| Model | Smallest download | Largest download |
| --- | ---: | ---: |
| [Gemma 4 12B](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) | 4.7 GB | 24.3 GB |
| [Qwen 3.8 27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | 6.2 GB | 54.7 GB |
| [Inkling 2 Mini 26B-A5B](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 7.8 GB | 22.9 GB |
| [North-Mini-Code 30B-A3B](https://huggingface.co/unsloth/North-Mini-Code-1.0-GGUF) | 9.4 GB | 61.0 GB |
| [Gemma 4 26B-A4B](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | 10.4 GB | 51.0 GB |
| [Qwen 3.6 35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | 10.5 GB | 69.8 GB |
| [Flint 40B-A2.5B](https://huggingface.co/unsloth/flint-GGUF) | 11.4 GB | 79.6 GB |
| [Muse Glimmer 30B](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF) | 12.4 GB | 57.4 GB |
| [Gemma 4 Diffusion 26B-A4B](https://huggingface.co/unsloth/diffusiongemma-26B-A4B-it-GGUF) | 16.8 GB | 50.5 GB |
| [Kolibri 1 78B-A3B](https://huggingface.co/Hob-forge/Kolibri-1-GGUF) | 28.6 GB | 83.1 GB |
| [DeepSeek V4 Flash 284B-A13B](https://huggingface.co/unsloth/DeepSeek-V4-Flash-Vision-Exp-GGUF) | 82.4 GB | 161.9 GB |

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
- Hidden thinking off by default, so answers come straight away; a model that gets stuck thinking is recovered instead of failing
- Plan panel: the model keeps a task list and is reminded to update it
- Stuck detection: a model that makes no progress, or keeps failing the same check, is nudged to change approach and then stopped so it reports what it has
- Every release is tested live on every model (load, reply, tool calls, images) before it ships

## Network

Inference is local. Three features use the network: model downloads, the `web_search` and `web_fetch` tools, and any MCP servers you add. `/remote` listens on your Tailscale address only while you have it on. See [Network Boundary](https://mjwsolo.github.io/localcode/concepts/network-boundary/) for the full list.

## Why local?

Powerful, personal AI should work for everyone, on any device, anywhere. That means running it locally. localcode is a first step.

## Sponsors

To sponsor localcode, [reach out](https://github.com/mjwsolo/localcode).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache 2.0. See [LICENSE](LICENSE).
