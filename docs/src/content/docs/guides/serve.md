---
title: Serve a Mac
description: Keep LocalCode running on a Mac and use it from your phone or another computer.
---

`localcode serve` lets a Mac serve LocalCode by itself, with no terminal open. You use it from a phone or another computer in the browser, through [Tailscale](https://tailscale.com/download). Install Tailscale on the Mac and on the other device and sign in to the same account on both.

```sh
localcode serve --install    # keep serving: starts now, at every login and after a crash
localcode remote pair        # shows a code: scan it, then type the six digits the phone shows
```

`localcode serve` with no option runs in the terminal until you press Ctrl-C. `--dir FOLDER` sets the folder the agent works in (the default is your home folder).

## Check on it

| Command | What it does |
| --- | --- |
| `localcode serve --status` | Shows whether it runs, the model, the address and the paired devices |
| `localcode remote devices` | Lists paired devices and when each was last used |
| `localcode remote signout "My iPhone"` | Signs that device out |
| `localcode remote signout` | Signs every device out |
| `localcode serve --uninstall` | Stops serving and removes the background service |

`localcode remote pair` also works over `ssh -t`.

## Which model

It serves the model you used last, or the best one already downloaded. It never downloads a model by itself: with none on disk, pick and download one from the phone.

A LocalCode window opened on the same Mac shares that model, and closing the window never stops it. While it serves, the Mac does not go to sleep on its own.

## Privacy

LocalCode listens on your Tailscale address while it serves. Only your own devices can reach it, and each one has to be paired first. For the same thing from a LocalCode window you have open, see [Control it from your iPhone](/localcode/guides/iphone).
