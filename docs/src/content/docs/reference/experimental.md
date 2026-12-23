---
title: Experimental Features
description: Features still being tested, how to switch them on, and what it takes for one to become a regular feature.
---

Some LocalCode features are released early so people who want them can try them while they are still being finished.
They are off until you switch them on, they are marked **Experimental** wherever they appear, and they may change
between releases.

## Switch them on

Open `/settings` and go to **Experimental**. Each feature has its own switch.

## What is experimental now

| Feature | What it does |
| --- | --- |
| Remote control from your phone (`/remote`) | Use LocalCode on your Mac from your iPhone over Tailscale. See [Control it from your iPhone](/localcode/guides/iphone/). It shows in `/` only after you switch on Remote control. |
| Computer use | The model can see and use your Mac's apps, asking you first. With Computer use on, install it from `/plugins`. It starts off, and every click and keystroke asks first. |
| LocalCode engine | Faster replies on supported models. Needs an M3 or newer and macOS 26.4 or newer. |

## Tell us how it goes

LocalCode sends no usage data, so reports are the only way we hear what works and what breaks. Open an issue at
[github.com/mjwsolo/localcode/issues](https://github.com/mjwsolo/localcode/issues) with what you did, what you
expected and what happened.

## Trying releases early

New features first ship in release candidates. To install the newest one:

```
uv tool install --force --refresh --prerelease explicit "localcode>=0.6.0rc1"
```

To go back to the latest full release: `uv tool install --force --reinstall localcode`.

## When a feature stops being experimental

A feature leaves Experimental when all of these hold:

- Two releases in a row with no serious bug reported against it.
- It passes LocalCode's release checks, including a security review when it touches the network or other devices.
- It is documented, and tested on the real devices it is for.

Features that let another device control your Mac, such as remote control, stay something you switch on
deliberately even after they leave Experimental. They just stop being labelled experimental.
