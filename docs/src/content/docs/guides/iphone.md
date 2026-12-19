---
title: Control it from your iPhone
description: Use LocalCode on your Mac from your iPhone, over Tailscale.
---

`/remote` lets you use the LocalCode window you have open from your iPhone. It is
[Experimental](/localcode/reference/experimental), so the command shows up in `/` only after you switch on
Experimental features in `/settings`.

## Set up

1. Open `/remote`. It follows Tailscale's state and moves to the next step by itself.
2. If this Mac has no Tailscale, press `i` and LocalCode offers to install Tailscale's own app. It shows the download size first, and macOS asks for your password once.
3. Sign in to Tailscale on the Mac, then scan the code with your iPhone to install Tailscale from the App Store and sign in with the same account.
4. Scan the pairing code with the iPhone camera and tap the link. The iPhone shows six digits. Type them on the Mac.

The code works once and expires after a few minutes. In Safari, Share, then Add to Home Screen keeps the address on your Home Screen.

## What it can do

The phone shows the same chat. You can read it, send messages and answer permission questions.

## Stop it

In `/remote`, press `s` to stop sharing. Pick a phone with ↑ and ↓ and press `x` twice to sign out only that one, or `r` to sign out every paired device. The same actions work from a terminal: `localcode remote devices` and `localcode remote signout`.

## Privacy

Only devices signed in to your Tailscale account can reach the Mac, and each phone has to be paired by typing its digits here. LocalCode listens on your Tailscale address only while `/remote` is on. To use a Mac with no one at the keyboard, see [Serve a Mac](/localcode/guides/serve).
