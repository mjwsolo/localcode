---
title: Models
description: How localcode picks a model for your Mac, how the models list works, and what determines speed.
---

localcode has **no fixed default model**. When it starts, it checks your Mac's unified memory. It then recommends the most capable production-ready model whose weights fit in the available memory, and marks it with a star in the models list.

## The rule

A model fits when its files plus the memory it uses while running (KV cache, context checkpoints, compute buffers, measured per model near a full 64K window) stay inside the memory your Mac's GPU can use: about two thirds of RAM on 16 to 36 GB Macs and three quarters or more above. localcode recommends the most capable model that fits. A few models, such as Flint (it always reasons, so tasks take longer), are never the default pick, but you can choose them yourself.

## Recommendations for each Mac

| Unified memory | Recommended | Version | Weights |
| ---: | --- | --- | ---: |
| 16 GB | Gemma 4 26B-A4B | UD-IQ2_M | 10.0 GB |
| 24 to 36 GB | Qwen 3.6 35B-A3B | UD-IQ2_M | 11.5 GB |
| 48 GB | Gemma 4 26B-A4B | UD-Q8_K_XL | 27.6 GB |
| 64 GB and up | Qwen 3.6 35B-A3B | UD-Q8_K_XL | 38.5 GB |

Other models in the list are choices you make yourself:

- **Qwen 3.8 27B** - a dense 27B (about 18 GB at Q4, 31.5 GB at Q8) with a built-in drafter. Comfortable on 48 GB and up.
- **Gemma 4 12B and 26B-A4B, Qwen 3.6 35B-A3B** - the models above, in other versions.
- **Flint 1.1 40B-A2.5B** - Recursive's coding-agent MoE with about 2.5B active parameters, the December 2026 update of Flint (same base, better agentic coding and tool calls): 25 GB at Q4 (48 GB Macs and up) and 42 GB at Q8 (64 GB and up), with smaller versions from 11 GB. It reasons on every step and has no off switch, so its thinking stays hidden and agent tasks run slower than on Qwen 3.6.
- **NemoChonk Nano 95B-A7B** - Mistral's December 2026 preview (Mistral 5 Nano): a MoE with about 7B active parameters, mostly recurrent layers and 8 sparse-attention layers, so its cache stays small at long context. Unsloth's files: UD-Q4_K_XL (53.4 GB) and UD-Q8_K_XL (58 GB), both for 96 GB Macs and up, with image input and a separate MTP drafter for faster decoding. Its reasoning levels are low, high and max with no off level, so with thinking off it reasons briefly. It is new on this stack, so it is never the default pick yet.
- **DeepSeek V4 Flash 284B-A13B** - DeepSeek's large MoE with about 13B active parameters and image input (the Vision-Exp release). Every version is a multi-part download of 82 GB or more, so it runs on 128 GB Macs only: UD-Q2_K_XL (96.8 GB) is the curated pick; the IQ1, IQ2 and UD-IQ3_XXS (103 GB) versions also fit. It leaves little memory for other apps, so it is never the default pick.
- **DeepSeek V4.1 Flash 1214** - DeepSeek's December 14 release, Unsloth's 1-bit version: a 233 GB download, of which 111 GB is a table that stays on disk and is read as needed. It loads on 96 GB Macs and up with part of its experts on the CPU, and on 128 GB Macs streams them from the SSD, which is faster. It is never the default pick.
- **Muse Glimmer 1.5 30B** - Meta's December 2026 update of Muse Glimmer: a dense 30B for coding and agents with image input and 1M native context. Q4 (15.7 GB, 48 GB Macs and up) and Q8 (29.6 GB, 64 GB and up) are the curated picks, with Meta's DFlash 2 drafter. It always reasons, at xhigh unless you lower it with `/thinking`. It is new on this stack, so it is never the default pick yet.
- **North Mini Code, Muse Glimmer, Gemma 4 Diffusion (DiffusionGemma), Kolibri** - more models in the list, each verified to load, chat and call tools on every release.
- **Qwen 4 35B-A3B** - Alibaba's Qwen4, released in December 2026: a MoE with about 3B active parameters, image input and 1M native context. Every version includes an 11.5 GB per-layer embedding table, so downloads start at 22 GB. UD-Q4_K_XL (36.6 GB, 64 GB Macs and up) and UD-Q2_K_XL (27.7 GB, 48 GB and up) are the curated picks, and the list shows every Unsloth version. Both picks are Unsloth's Dynamic v3.5 files, which Unsloth says are more accurate and reason 10 to 20% less than other quants; LocalCode has not measured that. If you have an older copy, it keeps working and `/models` offers the update. It is new, so it is not recommended for you until it has been measured against the current picks.
- **Inkling 2 Mini 26B-A5B** - Thinking Machines' looped MoE: 26B weights, about 5B active per token, and image input. UD-Q4_K_XL (17.6 GB, 36 GB Macs and up) and UD-Q8_K_XL (22.9 GB, 48 GB and up) are the curated picks; the list shows every Unsloth version from 7.8 GB up, and on a 32 GB Mac it offers versions up to UD-Q3_K_XL (13.6 GB). Beyond its files it needs about 5 GB while running (its 16-bit cache and loop state), which is why the 4-bit file does not fit the GPU memory a 32 GB Mac allows. It starts with thinking off. It is new on this stack, so it is never the default pick yet.

## The models list

With no model loaded, the list opens when you send your first message. Type `/models` to open it at any time. Esc closes it, or goes back one level.

**Level 1: models.** Three sections: **Supported** (LocalCode's own list, each model checked on every release), **Community** (other makers' versions of those models, also checked) and **Hugging Face search**, where you type a name or paste a Hugging Face link to find any other GGUF model. Models already on your Mac are marked **Installed**. A model that can read images has an **images** tag, or **images +1.2 GB** (for example) when its image support still has to be downloaded. The loaded model is marked **loaded**. The star marks the best fit for this Mac's memory. Press Enter on a model to choose a version.

**Level 2: versions.** Every version the model's Hugging Face repo ships, split into **Downloaded** and **Available to download**. Each row shows:

| Column | Meaning |
| --- | --- |
| Size | What you download: the GGUF plus the drafter and image support that come with it |
| Free RAM | About how much memory is left for your other apps once it is loaded. `tight` means very little. `runs slower` means part of the model runs on the CPU. A version that is too big says which Mac it needs, such as `needs 48 GB` |

The Free RAM column needs a window about 110 columns wide. If you do not see it, make the window wider.

A star marks the recommended version and `max` the largest that fits. The list opens on a version that is already downloaded, or on the recommended one when none is. Press Enter on a downloaded row to load it. The model server reloads on the same port and the session continues. Press Enter on a row under **Available to download** to start the download; the row shows a live percentage (`⇣ 42%`). Press Enter on a downloading row to cancel it.

Downloads use parallel requests and save verified chunks. After cancelling, losing your connection, or restarting LocalCode, select the same version again to resume. Resume needs range support and a stable server ETag; otherwise LocalCode starts a fresh transfer. Completed chunks are checked before reuse, and the finished file is verified against its checksum.

Partial downloads stay in the Models folder as `<filename>.part` and `<filename>.resume.json`. To reclaim that space, cancel the download, wait for it to stop, then delete those two files.

Nothing downloads without you choosing it and seeing its size. Downloads come from Hugging Face and happen once per version.

A **Models folder** entry at the bottom of the list shows where GGUFs are stored and lets you change it. The default is `~/.local/share/localcode/models`.

## Starting with a model

`localcode --model TAG` starts with an already-downloaded model alias instead of opening the models list. It does not download anything.

## What determines speed

Four things matter, roughly in this order:

1. **Active parameters per token.** On Apple Silicon, memory bandwidth limits decoding speed. A Mixture-of-Experts model uses only a few billion parameters per token. It reads far fewer bytes per token than a dense model with the same total size.
2. **Memory bandwidth.** This varies much more between chip tiers than the number of cores. It directly affects decoding speed.
3. **KV cache size.** TurboQuant compression (`q8_0`-K + `turbo4`-V) keeps the cache small enough for long contexts to remain practical. See [Unified Memory](/localcode/concepts/unified-memory).

4. **Speculative drafting.** Gemma 4, Qwen 3.6, Qwen 4, Muse Glimmer (1.0 and 1.5), Inkling 2 Mini and NemoChonk Nano ship with a vendor-trained drafter that downloads with the model; Qwen 3.8 uses a draft head inside its own file. The drafter proposes tokens and the model verifies every one, so the answer is the model's own and decoding is often 1.5 to 2 times as fast. Only drafters trained for the exact model are used.

The model server's GPU kernels ship precompiled, so the first start after an install or update takes seconds rather than 20 to 30. If the shipped kernels do not match your hardware, the server compiles them as before.

localcode does not publish throughput figures, because real speed depends on your chip, context length, thermal state and other running tasks. To measure your own Mac, run `/bench`: it shows the loaded model's load time, time to first token, prompt and generation speed, and peak memory, and compares it with your earlier runs.

## Thinking

Models that can turn thinking off start with it off. Flint, Muse Glimmer and NemoChonk always think: they have no off level, so with thinking off they use their low level (Flint's thinking stays hidden). `/thinking` sets the level, and **Show thinking** in `/settings` sets whether the thinking is shown.

## Vision

Image support (the model's image projector) downloads with a vision model, and the size the list shows includes it. For a model you downloaded without it, pasting or attaching an image offers to add it, with its size, before anything downloads. From then on that model can see images: drag or paste one into the prompt, or let the `read` tool open a PNG. The projector is per model.

## Next

- [Unified Memory](/localcode/concepts/unified-memory) - explains the memory budget.
