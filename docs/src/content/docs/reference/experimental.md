---
title: Experimental Features
description: Features still being tested, how to switch them on, and what it takes for one to become a regular feature.
---

Some LocalCode features are released early so people who want them can try them while they are still being finished.
They are off until you switch them on, they are marked **Experimental** wherever they appear, and they may change
between releases.

## Switch them on

Open `/settings` and search for **Turbo** to try faster generation. For phone control,
switch on **Experimental features**. Each has its own control.

## What is experimental now

| Feature | What it does |
| --- | --- |
| Remote control from your phone (`/remote`) | Use LocalCode on your Mac from your iPhone over Tailscale. See [Control it from your iPhone](/localcode/#control-it-from-your-iphone-experimental). |
| [Turbo mode](#turbo-mode) | A small helper proposes tokens and the loaded model checks them. |

## Turbo mode

1. Open `/settings` and select **Turbo mode (experimental)**. If no compatible model is loaded,
   select **Choose a model**, load **Qwen4 35B A3B** or **Qwen3.8 27B**, then return to Turbo.
2. Review the download size and select **Turn on Turbo**. The first use downloads a DFlash2
   helper from Hugging Face (about 241 MB for Qwen4 or 1.14 GB for Qwen3.8). LocalCode
   verifies and reuses the helper. Your original model stays on disk unchanged.
3. Wait for the shared model to reload. This affects all open LocalCode windows. Use the same
   menu to turn Turbo off. A fresh model load starts with Turbo off.

Turbo needs extra memory. Speed varies by Mac, quantization and task. If generation slows
down, switch it off and compare the same prompt.

## Tell us how it goes

LocalCode sends no usage data, so reports are the only way we hear what works and what breaks. Open an issue at
[github.com/mjwsolo/localcode/issues](https://github.com/mjwsolo/localcode/issues) with what you did, what you
expected and what happened.

## Trying releases early

New features first ship in release candidates. To install the newest one:

```
uv tool install --force --refresh --prerelease explicit "localcode>=0.5.0rc1"
```

To go back to the latest full release: `uv tool install --force --reinstall localcode`.

## When a feature stops being experimental

A feature leaves Experimental when all of these hold:

- Two releases in a row with no serious bug reported against it.
- It passes LocalCode's release checks, including a security review when it touches the network or other devices.
- It is documented, and tested on the real devices it is for.

Features that let another device control your Mac, such as remote control, stay something you switch on
deliberately even after they leave Experimental. They just stop being labelled experimental.
