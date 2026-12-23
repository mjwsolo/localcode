# Changelog

All notable changes to LocalCode will be documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

### Added

- Auto accept in /permissions now accepts everything. It no longer stops for package installs, files outside the project, protected files, Computer Use or commands the sandbox blocked. Ask is still the default.
- Experimental: LocalCode's own engine, a fork of Splash, for faster replies on supported models. It is off until you turn on "LocalCode engine" in /settings, and needs an M3 or newer with macOS 26.4 or newer. On a Mac that cannot run it, the switch says why. Turning it on offers the engine as a 118 MB download and any drafter the loaded model needs, then restarts that model on it by itself, after a load or reply that is still running. NemoChonk does not read images on it yet. If the engine cannot load a model or crashes on one, LocalCode runs that model on llama.cpp and tells you. /server shows which engine is in use.

### Changed

- Remote control and Computer use each have their own switch in /settings, instead of one for all experimental features. Whatever you had on stays on.
- With low verbosity, opening the "Thinking" summary shows the thinking itself instead of a second closed line.

## 0.6.0 - 2026-12-19

Everything new since 0.5.49. The sections for 0.6.0rc3 to 0.6.0rc23 below have the details.

### Added

**Models**

- Muse Glimmer 1.5 30B, NemoChonk Nano 95B-A7B and DeepSeek V4.1 Flash 1214, plus smaller sizes of Qwen 4 (for 16 and 24 GB Macs) and Gemma 4 26B (Q2). All from Unsloth.
- Hugging Face search in `/models`: run any GGUF model the bundled engine can load. Paste a name, a link or a `llama-server -hf` command. Results say what should run on your Mac, and five recommended ones show before you type.
- Community models come with their own drafter and image support when the repo has them, and `/models` offers an update when a file is re-uploaded.
- Pack of Pups and other models in the `PTQ1_S` format (ternary experts, about 2.25 bits per weight) run on the Mac's GPU. Search "Pack of Pups" in /models: `DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF`, 17.1 GB. It uses Qwen 4's drafter (2.0 GB, shared with Qwen 4 if you have it).
- `/models` shows how each model speeds up its replies. Inkling 2 and Qwen 4 now have drafters.

**Working with the agent**

- `/thinking`: each model's own thinking levels, on a slider. Turning thinking on did nothing on Gemma 4 and Qwen before; it works now.
- `/goal`: give LocalCode an objective and it keeps working and checking after each turn until it is met. Pause, edit or clear it at any time.
- Ask LocalCode to change itself: switch model, set thinking, turn an MCP or skill on or off, change permissions, open a menu.
- `/plugins` and computer use (Experimental): the agent can use your Mac's apps and any browser. It is off until you install it, reads web pages as text, and asks before it acts.
- Images on the web: a vision model can open a picture from its address.

**From other places**

- `localcode serve` and `localcode remote`: use this Mac's LocalCode from your phone or another computer, over Tailscale only. `serve --install` keeps it running in the background. Sign out one device or all of them.
- The phone app has the Mac's commands that work remotely, such as `/models`, `/plugins`, `/permissions` and `/resume`.
- `localcode run "task"` runs one task from a script. `localcode mcp serve` lets Claude Code, Codex and other apps hand work to LocalCode and control it. `/connect` shows how to connect other apps.

### Changed

**Speed and memory**

- Chats stay ready: what the model has read is saved to disk, so switching chats, switching models or restarting LocalCode does not read the whole conversation again.
- Long chats compact less often and re-read far less. Compaction keeps what you said, in your words.
- Mixture-of-experts models too big for the GPU still run, with their experts read from the SSD or kept on the CPU.
- Drafted replies are faster on Macs whose GPU has Metal tensor units.
- A reply can use all the room left in the context instead of stopping at 8,192 tokens, so large files are written in one step.
- On Macs with 36 GB or less, an idle model's memory is freed after 15 minutes and comes back with your next message.
- The Mac stays awake while a reply or a download is running.
- The engine is llama.cpp as of December 18, 2026. The install is smaller: voice is installed only when you turn it on.

**Menus and downloads**

- One chat per window: chat tabs are gone, and LocalCode opens on a new chat. Your other chats are in `/resume`.
- Menus share one layout, one wording and the same keys. `/models` is grouped as Supported, Community, Hugging Face search and Settings, and opens with the whole list.
- Whether a model fits is measured for each model. Sizes that are too big say which Mac they need.
- Nothing downloads without you seeing its size first. Downloads are checked against the publisher's file, and show one progress figure for everything a model needs.
- North Mini Code uses the normal context size for your Mac from 48 GB of memory.

### Fixed

**Agent**

- It checks its work before it says it is done, and no longer treats passing tests as failures.
- It stops going in circles sooner, and no longer stops work that was making progress.
- It looks up current facts instead of guessing, and does not end a turn on a search it never ran.
- A command that hangs is stopped, and dev servers the agent starts can run in the background.
- When the code changed since your last message, it reads the current code instead of answering from memory. When nothing changed, nothing extra is sent.
- Subagents no longer take over the main chat's plan.
- A size listed in `/models` that was uploaded after LocalCode's pinned version of the model (NemoChonk's smaller quants) failed with "Could not find the model file". It now downloads from the version the list came from.
- `/models` shows sizes uploaded to Hugging Face since the list was last fetched as soon as you open it. Opening it checks the repo's current version with one small request and fetches the list again only when it changed; before, a saved list was trusted for a day, so a new model's smaller sizes stayed hidden.
- The todo list is one list sent in full again, as in Codex and opencode. Updating items by number let a model reopen finished items and go round in circles until the time limit.
- A call repeated with the same result is pointed out, then stopped, for every tool. Todo list calls were left out before.
- Answers stick to what you asked, and point to code as `path:line` and to web pages by their address.
- A search limited to some file types that finds nothing says which other file types match, instead of leaving the model to search outside the project.

**App**

- Downloads survive a lost connection or a restart and keep their progress.
- A model switch that fails goes back to the model you were using, and a model that will not load says why in plain words.
- `--resume` on its own opens your latest chat in its folder.
- Undo never interrupts a running reply. Clicking one of your messages offers Copy and "Undo from here".
- A typo in config.toml no longer loses your settings.

### Security

- File edits run in the macOS sandbox. A project's own settings file cannot loosen your safety settings until you trust the project.
- LocalCode's control token is sent only to LocalCode itself, and support reports remove more kinds of secrets.
- Computer use can no longer write a screenshot over a file, and asks before each action.
- Read aloud cannot be made to write files by the text of a reply.

## 0.6.0rc23 - 2026-12-20

### Added

- `/models` can cancel a model that is loading, on the Mac and on the phone. The model that was loaded before it comes back.

### Changed

- Web search no longer uses Exa, whose free searches ran out for the whole day. Searches go to Parallel, and to DuckDuckGo when Parallel fails.
- DuckDuckGo searches now bring the answer, not just a line about each page: LocalCode opens the first five results itself, at once, and gives the model the parts that match the search.
- Tasks from other apps return more than the answer: files changed, commands run, pages opened and failed steps. A task that fails or is stopped returns what it wrote until then.
- Other apps can go on with an earlier task in the same chat, and see its progress: the current step, a question waiting for you, and the context used.
- LocalCode's status for other apps shows the memory each downloaded model takes and the measured speed of the loaded one.
- A very long paste no longer fills the context. It is saved to a file, like long tool output, and the model gets its start and the file to search. You still see the `[Pasted ~N lines]` chip, and what you type is always sent whole. Paste the same text again to expand the chip and send it whole.
- The line under a running reply says "reading context" at once, with a figure as soon as there is one. It used to start at "0 tokens", which looked stuck.

### Fixed

- More web pages open. LocalCode half claimed to be a browser, which sites such as the Guardian, Amazon and npm refuse. It now says what it is.
- A task from another app no longer waits for an answer nobody is there to give. The question goes back to that app, which can answer it and go on.
- A summary that went wrong could stop the chat. One ran for 15 minutes, hit its limit and failed the whole session. A summary now gets the room of one reply, is used as far as it was written, and stops when it only repeats itself. When none can be made, the chat says so and goes on with what you wrote, the previous summary and the latest messages.

## 0.6.0rc22 - 2026-12-20

### Changed

- LocalCode no longer second-guesses the model. Gone are the hidden messages sent after a reply because of its wording (placeholders, "let me search", cited files, "run a check", "open the page", a plan reminder every 8 tool calls), refused or rewritten shell commands (pipes after tests, servers in the foreground), passing commands called failed because of words in their output, and the stop for "no new progress".
- The chat goes to the model whole. Old tool results and reasoning are no longer shortened behind its back; the chat is only summarized when the context is nearly full. In a simulated 20-turn chat at 131K context the model re-read a third less.
- `localcode --context` and its "full" mode are removed, with the environment switches that tuned the messages above.
- Models get the context they were trained for, up to 1M tokens, when the Mac has the memory and keeps enough free for other apps. Every Mac from 64 GB up used to stop at 128K. Macs up to 36 GB keep their measured sizes.
- Web search finds answers in fewer steps. Searches go to a search service, and to the next one when it fails. No account or key is needed, only the search words are sent, and each search shows which service answered. Choose DuckDuckGo only, or turn web search off, with **Web search** in `/settings`.
- Web pages reach the model without their menus, sidebars, header and footer, as the page itself marks them. Everything else is kept, lists included, and the model can ask for the whole page.
- Tasks from other apps and `localcode run` have no 60-minute limit. Cancel them, or close the window, to stop them.

### Fixed

- A file path that does not exist is never changed to another place silently: the error names the likely project file.
- A message you start with "SYSTEM:" is treated as your message.
- The loaded model's name reaches the prompt when the first status lookup fails.
- When the agent ends by asking you something, it waits for your answer even with open todos.
- A single call that keeps returning the same result is still pointed out, then stopped. Nothing else is.
- `localcode run` and a second window wait for a model that is still loading. Two launches at the same moment share one LocalCode.
- A failed voice setup says what went wrong.
- A search service that refuses is no longer reported as "no results", which made the model reword the same search again and again.
- A page that shows nothing without JavaScript or a login says so instead of coming back empty.
- After a failed load or a crash, other apps are no longer told that the old model is still loaded.
- Two apps can use LocalCode at once while one waits for your answer. A task ends at once when its window is closed or crashes.
- Downloads use the Mac's own trusted certificates, so they work behind a company proxy. A blocked Hugging Face is no longer called "no internet".
- A model that macOS stopped for lack of memory says so and is not started again by itself.

## 0.6.0rc21 - 2026-12-19

### Changed

- Chats are summarized only when the model's context is nearly full. LocalCode used to halve the limit when it guessed that re-reading the chat would be slow, so a 131K model was summarized at 65K.

### Fixed

- The precompiled GPU libraries are back, built with the verified compiler, so the first start is quick again.

## 0.6.0rc20 - 2026-12-19

### Fixed

- Wrong answers from most models in 0.6.0rc16 to 0.6.0rc19. Their precompiled GPU libraries came from a new version of Apple's compiler that builds them incorrectly. Only compiler versions checked with real models are used now.

## 0.6.0rc19 - 2026-12-19

### Added

- `localcode mcp serve` tells the app that connects what LocalCode is, what it can do and which model is loaded, so the app's own model can decide what to hand over. Every result names the model that did it. It works the same for Claude Code, Codex, Cursor and others.

## 0.6.0rc16 - 2026-12-19

### Changed

- Cancelling a task in the app that sent it stops the work in LocalCode too, and frees the model.
- When another app asks LocalCode to add a tool, turn something on or auto-accept permissions, the question now appears in that app (Claude Code, Codex), not in a separate popup. Only you can answer it.
- Another app can open LocalCode with a downloaded model without a question first, as it already could switch models in an open window. Adding tools and auto-accepting permissions still ask.
- One chat per window: chat tabs and their settings are gone, whatever was saved before. LocalCode opens on a new chat, and `/resume` lists the others.
- Errors in the terminal all start with "Could not". The Import and Plugins menus say that space works too.
- Reinstall advice in error messages matches the install command in the docs.

### Fixed

- Stopping a chat with Esc while it asks for permission keeps it stopped. Before, LocalCode could start it again by itself.
- A new model whose drafter or image support could not be downloaded says so when it loads, instead of looking complete.
- Waiting for a model ends with a message when the model service stops answering.
- The home screen names the model that is downloading.
- When a long chat is summarized, what was found on the web or by a command (figures, names, links) is written into the summary. Before, it could keep only that something was found, and the model searched again.
- A stashed prompt leaves the stash only after it is back in the prompt.

## 0.6.0rc15 - 2026-12-19

### Changed

- A task another app sends while LocalCode is open now runs as a chat in that window. You see it work, answer its permission questions and can stop it. If a reply is already running there, it starts in a new chat that you open with `/resume`.

## 0.6.0rc14 - 2026-12-19

### Fixed

- A window that opens without its model because the load failed now says why.
- Another app that asks LocalCode to load a model is told whether it loaded, is still loading, or failed and why. `status` says it too.
- A model compressed in a format this version cannot read is no longer called damaged, with advice to delete it.

## 0.6.0rc13 - 2026-12-19

### Fixed

- `localcode mcp serve`: other apps can control LocalCode while it is open. Every request was refused, because the session's secret was only looked for in LocalCode's own environment.
- When no model is loaded, a task sent from another app now says how to load one from there.

## 0.6.0rc12 - 2026-12-19

### Fixed

- Finished code is no longer sent back as unfinished because a comment contains a word like "placeholder", "stub" or "coming soon". The comment has to say that the work is missing.
- Follow-ups sent after an answer (open todos, a failed check, an untested page) ask only for what is new, not for the answer again.

## 0.6.0rc11 - 2026-12-19

### Changed

- An answer is no longer sent back to be rewritten over a file location once the model has searched or read files in the chat. The check now only covers an answer that names files without having looked at any.

## 0.6.0rc10 - 2026-12-19

### Fixed

- LocalCode no longer writes a correct answer twice. The check for made-up file locations took the first file with a matching name, so `runtime.py:1339` was rejected when another, shorter `runtime.py` existed. It now looks at every file with that name.
- When a location really is wrong, the model adds a short correction instead of writing the whole answer again.

## 0.6.0rc9 - 2026-12-19

### Fixed

- Starting LocalCode in your home folder no longer prints a warning for every line of your own settings file. It was read a second time there, as if it belonged to a project.

## 0.6.0rc8 - 2026-12-19

### Added

- Muse Glimmer 1.5 30B, Meta's December 2026 update, from Unsloth: Q4 (15.7 GB) and Q8 (29.6 GB), with image input and its own DFlash 2 drafter for faster replies. It always reasons; /thinking sets low, medium, high or xhigh. Muse Glimmer 1.0 stays in the list. Image input needed an upstream llama.cpp change (PR 35153), added to the bundled server.
- Ask LocalCode to change itself: "turn off my Outlook MCP", "add this MCP", "set thinking to high", "switch to Qwen", "open settings". MCP, skill and permission changes apply without a restart; a model switch waits for the reply to end. Adding, removing or turning something on, and auto-accepting permissions, asks you first.
- `/thinking`: a slider with the loaded model's own thinking levels. Left and right move it, Enter saves it for every chat. It replaces the Thinking row in /settings.
- `localcode mcp serve` offers the same controls to Claude Code, Codex and other MCP clients (`localcode_control`). You confirm in your open LocalCode window, or in a macOS dialog while LocalCode is closed.

### Changed

- Long chats re-read much less text: the point where old tool output is shortened stays put between turns, and compaction reuses what the model already read. Small context windows keep more of the conversation before compacting.
- North Mini Code uses the normal context size for your Mac from 48 GB of memory.
- NemoChonk Nano now downloads Unsloth's files: Q4 (53.4 GB) and Q8 (58.0 GB), both for 96 GB Macs and up, with Mistral's MTP head as a separate drafter (3.5 GB). The files carry Mistral's recommended sampling settings. The ggml-org IQ2_M and MXFP4 files are no longer offered; a copy already on disk still opens.

### Fixed

- A model switch that fails goes back to the model you were using.
- Cancelling an image support download stops it, and a running reply is never cut off to turn image support on.
- The agent no longer stops early on work that was making progress.
- Stopping `localcode run` or `localcode mcp serve` also stops its agent and model.
- A typo in config.toml no longer loses your settings: the file is kept as config.toml.bad.
- A model file updated on Hugging Face is noticed before its download starts, and a dropped connection is no longer reported as a sign-in problem.
- A projector from another model is never picked up by mistake.
- The `/` and `@` menus sit right on the input while a reply is running, with no gap.
- Clicking one of your messages offers Copy and "Undo from here". Undo there also waits for a running reply.
- Sign out one phone: pick it in `/remote` and press `x` twice, or run `localcode remote signout "My iPhone"`. The others stay signed in.
- Undo no longer interrupts a reply that is running. It asks you to stop the reply first.
- Permissions and plugins each open one way, with `/permissions` and `/plugins`. Import is a row in `/mcps` and `/skills`.
- The phone's About page is LocalCode's own. The open source licenses, including OpenCode's, are one tap away.
- Changing the thinking level in a longer Muse Glimmer 1.5 chat no longer reads the instructions and tools again. The conversation itself is still read again on models that write the level before it (Muse Glimmer 1.5, NemoChonk).
- Thinking options match each model, read from the model itself. Models that always think (NemoChonk, Muse Glimmer) no longer offer "off"; models that can only think or not (Gemma 4, Qwen 3.6, North Mini Code) offer off and on instead of four levels LocalCode made up; Kolibri gets its missing "high", and DeepSeek V4.1's "high" is no longer called "xhigh". The same on the phone, in chat and through MCP.
- A model that tries to write to a folder that cannot exist on a Mac (`/workspace/...`) is told the project's path and retries there, instead of asking you for permission and giving up.
- `/models` opens with the whole list. The Hugging Face search row was drawn alone first, then pushed down when the models arrived; reopening it now shows the list at once, and the list no longer looks up the Mac's chip once per model.
- A name typed in `/models` or in a list of Hugging Face results can be searched on Hugging Face from there. Typing only narrowed the rows already shown, so a model that exists read "No results found".
- Hugging Face models with a drafter say "Auto draft" in /models, like every other model. The sizes list already includes the drafter.
- Typing a command that does not exist no longer picks an unrelated one: /help and enter ran the benchmark. /quit, /clear, /help, /themes and /sessions now find the command that does it.
- Long chats with a drafter no longer compact at a quarter of the context. Drafted text swings between fast and slow, which was read as the chat being too long.
- Doing something on a website works in fewer, cheaper steps. Opening the browser returns its page directly, pages are read as text, and a wrong call says what to call next. Before, the agent was refused again and again and fell back to screenshots.
- When LocalCode stops a task that is going in circles, the last reply is words. Some models wrote one more tool call instead, and its raw code was shown as the answer.
- The agent can use the browser you are signed in to, whichever it is, and reads its pages as text. Screenshots of every step filled the context.
- Nothing downloads in the background after a model loads. A missing drafter is offered with its size instead.
- On the phone: a Mac that was asleep is found again without a reload, a switch that fails says so, a signed-out phone says to pair again, and unsaved project context asks before it is discarded. Settings pages that could not work there are gone.
- One wording and one footer in every menu: Models, Skills, MCPs, Sessions, Settings, Permissions and Thinking, with on and off shown the same way. Rarely used settings moved to More.
- Stopping a download, signing out every phone, stopping sharing and leaving unsaved project context all ask first.
- Errors are in plain words. A disk that is full, a folder that cannot be written to, and no connection are told apart, and being offline no longer reads as "this model cannot run here". Downloads work out that they are online behind a proxy.
- A download whose drafter or image support failed says so.
- Asked which model is loaded, LocalCode answers with its name and where it came from. The tool call failed, and the model searched the web for itself instead.
- Lists say "/ filter" instead of "/ search": the key narrows the rows already shown.
- A Hugging Face model in a weight format LocalCode cannot read says so in its sizes list. `PTQ1_S` was read as `Q1_S` and offered, then refused on download.
- The phone's Settings > Thinking lists the loaded model's own levels, as `/thinking` does on the Mac, and asks for a model first when none is loaded. `/thinking` on the Mac does too: it offered generic levels then. A saved level the loaded model does not have is said once, with the level used instead.
- A model that says "Let me search for this" and then stops, or types a search command as text instead of running it, is asked once to do it. Qwen 3.6 did this in about 1 in 6 lookups.
- With thinking off, Muse Glimmer thought at its own default (xhigh on 1.5, high on 1.0). Models that always think now use their low level.

## 0.6.0rc7 - 2026-12-18

### Added

- Hugging Face search in /models accepts what a model page's "Use this model" menu gives: `org/repo:Q4_K_M`, `hf.co/org/repo:Q4_K_M`, a huggingface.co link, `llama-server -hf org/repo:Q4_K_M`, `llama serve -hf ...` and `ollama run hf.co/org/repo:Q4_K_M`. It opens that model's sizes on the one named (with or without Unsloth's UD- prefix, any case). The size is shown and nothing downloads until you pick it.
- While an agent reply is running or a model is downloading, the Mac does not go to sleep on its own. It can sleep again about 30 seconds after the work stops.
- `/connect` shows how other apps can use LocalCode: the local model endpoint (base URL, model ID, API key, curl examples for chat and the model list) and LocalCode itself as a command or MCP server, each with a copy action.
- `localcode run "task" --dir <folder>` runs one task with the full agent and prints its answer, using the model an open LocalCode has loaded, or loading one for the task (`--model` picks it). Steps that would ask for permission are refused.
- `localcode mcp serve` lets Claude Code and other MCP clients call LocalCode: one tool runs a task in a folder, one asks the loaded model a question. It runs as a child process of the client, nothing listens on the network.
- In /models, the Hugging Face section shows "Recommended for this Mac" before you type a search: up to five models from Unsloth and ggml-org that fit this Mac, most downloaded first, each with its download size and image and drafter badges. Nothing downloads until you pick a size.
- LocalCode measures each model's memory with llama.cpp's own estimate the first time it loads (about two seconds, no weights loaded) and keeps the result. For models it has no measured figures for, the fit badge uses this measurement, and a context window that would not fit is lowered to one that does. Windows are never raised above the per-Mac limits. Needs the next server build.
- Community models (any GGUF repo from Hugging Face): when a repo publishes its own DFlash or MTP draft head beside the weights, it now comes with the model, for the architectures LocalCode already drafts with (the Gemma 4, Qwen 3.6, Qwen 4, Muse Glimmer and NemoChonk architectures). Only a head from the model's own repo is used, it is checked against its sha256, and like the catalog's drafters it downloads only when the model and the head fit on the GPU together. Its size is part of the figure each row shows, and /models names it under the list of sizes.
- /models offers an update for a community model whose file was re-uploaded on Hugging Face (a fixed chat template or a new quantization). The check compares the file's sha256 with the repo's, so a README edit is not an update; it runs only when you open that model in /models. An "Update available" row shows the download size, and nothing downloads until you confirm. The new copy is verified before it replaces the old one, which keeps working until then. Takes effect with the next UI build.

### Changed

- Community models pick their image projector the way llama.cpp does for each size: the projector in the size's own folder first, then the one nearest in bits, so a 4-bit model gets the 8-bit projector where the repo has one instead of the 16-bit file. Projectors named with "mmproj" anywhere in the name are found, and EAGLE-3 draft heads no longer show up as sizes of the model. A projector downloaded by an earlier version is still used.
- A size too big for this Mac now says which Mac it needs ("needs 48 GB" in the list, "Needs a Mac with 48 GB or more" when chosen) instead of only "too big". It uses the same memory check as the rest of /models, rounded up to the memory sizes Macs are sold with.
- Free disk space checks count the space macOS frees on its own when needed (the figure Finder shows), so a Mac with room for a model is no longer told it is full. The 2 GB safety margin stays.
- Downloads of community models, of sizes picked from a model's full list, and of community image support files are now checked against the file's fingerprint on Hugging Face. The list shows "verifying" while that runs. A file that does not match is deleted, with a message to download it again.
- server.log and supervisor.log start a new file once they pass 50 MB, keeping the one before as server.log.1 and supervisor.log.1.
- On Macs with 36 GB or less, the model's memory is freed after 15 minutes without a request and loaded again with the next one ("loading model" shows meanwhile). A request in progress keeps it loaded. Larger Macs keep the model loaded.
- A model already in the Hugging Face cache (`~/.cache/huggingface/hub`) is checked against the catalog's hash by its file name in the cache, without reading the file, and a copy with another hash is no longer used. New downloads still go to LocalCode's models folder.
- The check that keeps a long or large launch from being stopped by macOS uses the GPU memory limit macOS reports for this Mac instead of three quarters of its memory.

### Fixed

- When Hugging Face limits downloads (HTTP 429), downloads wait as long as it asks (up to a minute at a time) and try again, and search, model listings and file checks say "Hugging Face is limiting downloads right now, try again in a few minutes" instead of saying the model is not available.
- A model that fails to load because of a GPU (Metal) error now says so in plain words, with what to try, instead of a generic failure.
- The server build includes llama.cpp's image decoding sources again; the last update left them out and the server build failed.
- A model that downloads more than one file (the weights in parts, a drafter, image support) now shows one download figure over all of them. It used to reach 100% for the weights and start again at 0% for the next file, which looked like the download had restarted.

## 0.6.0rc6 - 2026-12-18

### Changed

- NemoChonk Nano now downloads the official llama.cpp GGUFs (ggml-org): IQ2_M (37 GB, fits 64 GB Macs) and MXFP4 (60 GB, Mistral's original experts, 96 GB Macs and up), both with image input through the 3.4 GB BF16 projector. The chat template and the built-in prediction head come inside the files, and the head drafts one token ahead. The community MXFP4 quant is gone from the catalog, and LocalCode no longer ships the chat template it needed.

## 0.6.0rc5 - 2026-12-18

### Added

- /models shows how each model speeds up its replies: "Auto draft" (a drafter that comes with the model), "Built-in MTP" (the model's own prediction head), "Block decoding" (DiffusionGemma) or "No drafter". It appears on each row and under the list of a model's files. Takes effect with the next UI build.
- The bundled server can run Qwen 4 with a DFlash drafter trained on its mixed attention input, chosen by a flag in the drafter file. No model in the catalog uses this yet: a Qwen 4 DFlash2 drafter tested this way was faster on single replies but slower on a full agent task than the current one, so Qwen 4 keeps its MTP drafter. Takes effect with the next server build.

### Changed

- The bundled server is built from llama.cpp as of 2026-12-18 (504 upstream commits newer). It brings llama.cpp's own MoE expert cache options and its disk prompt cache, which now holds LocalCode's saved chats (same size limit and free-space floor as before; a chat saved by the older server is read again once, then saved in the new format). LocalCode's expert pool for 16 GB Macs is unchanged. On a 16 GB Mac, Gemma 4 12B and Qwen 3.6 35B-A3B load, answer, call tools and read images at the same speed as before. Takes effect with the next release.

### Fixed

- Gemma 4 12B no longer stops the server when the KV cache mixes q8_0 keys with turbo4 values.
- A model's drafter file is downloaded only when this Mac will actually use it, meaning the model and the drafter fit on the GPU together. Before, a model that loads partly on the CPU (where LocalCode always leaves the drafter out) still downloaded it.

## 0.6.0rc4 - 2026-12-18

### Changed

- The agent is told when to look things up instead of guessing: an unfamiliar or version-specific library, API, file format or command flag, an error the project's code does not explain, or a request for the latest, current or modern way. It finds pages through web search rather than guessing URLs, then reads them before building. When the same check keeps failing with an error from a dependency or tool (a path in site-packages or node_modules, a missing package, a changed API), the repair hint now also suggests searching the exact error message and reading that tool's docs. On 6 new lookup tasks and 2 controls on a 16 GB Mac with Gemma 4 26B (2 runs each), lookup tasks passed 7 of 12 against 6 of 12 and searched in 8 of 12 against 7 of 12; the controls passed 4 of 4 either way with no searches. The difference is small at this sample size.

- /models is grouped as Supported (LocalCode's own list), Community, Hugging Face search and Settings. The first three were called Official models, Community models and Any model.
- Qwen 4 35B-A3B comes from Unsloth only. The ISTA-DASLab quants added in 0.6.0 are gone from /models; the size for 16 and 24 GB Macs is now Unsloth's UD-IQ2_XS (24.5 GB with its 11.5 GB per-layer table, which is read from disk as needed). It comes without the separate 2 GB drafter: this upload has Unsloth's retrained drafting head inside the model, which accepted as many drafted tokens as the separate file (223 of 298 against 226 of 286). A Mac that already downloaded the ISTA files keeps them working: they show under Qwen 4 with the image support it already has, and nothing is deleted.

### Added

- On Macs where Qwen 4, Qwen 3.6 35B-A3B or Gemma 4 26B does not fit the GPU, its experts now stream from the SSD into a fixed pool on the GPU instead of running partly on the CPU: the most used experts stay loaded and the rest are read as needed. At the 16 GB tier's GPU budget, Qwen 3.6 IQ2_M decodes at 55 tokens a second against 40 with the CPU split and Gemma 4 26B IQ3_S at 39.6 against 17, with output identical to running everything on the GPU. On a real 16 GB Mac, Qwen 3.6 IQ2_M decodes at 19-23 tokens a second against 14-18 and reads prompts about 3 times faster. When the pool would hold under a quarter of a model's experts, LocalCode keeps the CPU split.
- Drafted tokens are checked faster on Macs whose GPU has Metal tensor units: a 17-row check on Qwen 3.8 27B takes 90-116 ms instead of 234-300 ms, and Qwen 3.6 and Qwen 4 35B-A3B checks are 1.2 to 1.75 times faster. Single-token decoding and long prompts are unchanged.
- When a file the chat already read or wrote is edited outside it (by you, between messages), your next message carries that file's current lines, as Claude Code does. Before this, the model often answered from what the earlier conversation said, even after the files had changed. Only the files the chat saw are checked, one look each, so a message is never held up by a large folder.
- NemoChonk Nano 95B-A7B, Mistral's December 2026 preview (Mistral 5 Nano): a MoE with about 7B active parameters whose 44 blocks are mostly recurrent, with 8 sparse-attention layers, so its cache stays small at long context. The bundled server now runs its architecture (it loads the community MXFP4 quant, 55.2 GB, made for ds4) with the experts on the GPU, and LocalCode supplies its chat template, which the file lacks. It drafts with its own built-in prediction head, one token ahead, for about 17% faster replies with identical output: about 66 tokens a second on Apple Silicon. It answers a needle question correctly at 11K tokens. It needs a 96 GB Mac, has no image input here, and is never the default pick yet. Its reasoning levels are low, high and max; with thinking off (the default) it answers directly.
- The bundled server also loads NemoChonk files in the standard `nemochonk` layout that llama.cpp now uses (upstream PR 35028), which is how most NemoChonk GGUFs on Hugging Face are published and how official quants are expected to be. The community `mistral5` file keeps working unchanged. Tested on an APEX I-Mini quant (39.5 GB): all layers on the GPU, about 52 tokens a second decoding and 600 a second reading a prompt, needle questions answered correctly at 11K and 32K tokens, and tool calls work with the template in the file. A file that carries the built-in prediction head drafts with it, one token ahead; a separate prediction-head file is not used yet. Qwen 3.8 and Gemma 4 output is unchanged.

### Fixed

- A dev server the agent started with the shell tool's own background option (`background: true`) was still refused as a command that would hang, and the refusal suggested `nohup cd frontend && npm run dev &`, which puts nohup on `cd` and does not work. Background calls now go through, and a foreground server command is told to run the same command again with `background: true`.
- The agent no longer announces a finished task and then goes back to test it. When it ticks off its last todo with changes nothing has checked since its last edit, LocalCode asks for the check right then, before the final answer is written. If the check is only asked for after an answer was shown, the agent is told to start by saying it is checking the work, not to write a second "it's ready". Loading the page in a headless browser or taking a screenshot of its window after the last change counts as checking it.
- After a long web page was cut short, the agent sometimes tried to open the page URL with the file reader, again and again, because the cut notice did not say where the rest was. The notice now says how much was shown, that the rest is not saved anywhere, and to fetch a more specific page or search instead; the file tools refuse a URL and point at the fetch tool.
- A headless browser can now load a page inside LocalCode's shell sandbox, so the agent can check a web app it built. chrome-headless-shell (also what Playwright and Puppeteer use) runs with `--no-sandbox` and a profile folder inside the project; the sandbox allows only the one Mach service such a browser registers for its own child processes. The Google Chrome app still cannot run in the sandbox and your Chrome profile stays unreadable; when a command tries it, the sandbox message now says how to load the page headlessly or open it and take a screenshot instead.
- Shell sandbox friction. A command can now stop a server an earlier command started: the sandbox still keeps a command from signalling other processes, so LocalCode sends the signal itself when the target is one its own commands started in that session, and says so. `open page.html` and `open http://localhost:5173` work inside the sandbox: LocalCode opens links and documents inside the project for the command, while apps and scripts stay blocked (letting `open` launch apps would let a command run anything outside the sandbox). zsh background jobs no longer print `nice(5) failed`. When the sandbox blocks something, the message says it was LocalCode's sandbox (not macOS or the program) and what you can do, and explains read-only toolchain folders such as `~/.rustup/toolchains`. The offer to run a command outside the sandbox now also appears when the command exited 0, and a blocked background command's notice tells the agent how to ask you, so it can request it when you say yes in chat.
- A vision model can now look at pictures on the web. Fetching an image URL (PNG, JPEG, GIF or WebP, up to 10 MB, recognised by its bytes even when the site labels it wrongly) returns the picture itself, the way reading an image file does; before, the fetch failed and the agent went on from page text only. A fetched page now ends with up to 10 of its image URLs, absolute and without duplicates, so the agent can open them. The fetch tool's description says this in one line, and with a model that has no image input it says that model cannot see images instead.
- When a site refuses an automated fetch (HTTP 401, 403, 429 or 451) the agent is told the site refused it, not to retry, and to use another source or search result; a missing page (404, 410) says so too. Before, it was told to fix the cause and try again, and it often dropped that line of research.
- The model no longer re-reads the whole conversation (often 25 s to over a minute before the first word) after a LocalCode nudge, after a turn with a screenshot, or when LocalCode stops a looping task. A nudge is now part of the turn it was sent in, so it no longer rewrites or prunes earlier turns; an image in a tool result counts as the about 1,000 tokens it costs the model rather than its base64 length, which made any screenshot look worth rewriting the history for; and the answer after a stop keeps the same tool list (on LocalCode's own server it asks for a text-only answer instead of removing the tools, which sit at the start of the prompt).
- After writing its files, an agent that went on to test them (starting the server, calling it, clicking through it in a browser) was told after 6 such steps that it had made no progress and to stop experimenting, so it declared the task done with bugs still in it. New run-and-look steps now count as progress for up to 12 rounds after each change; re-reading files and repeating the same call still do not.
- When the agent was told it had stopped making progress and should finish, LocalCode no longer follows up with "continue with the next todo" or "run a check", which gave it conflicting orders. Handed both, a model would tick off a "test and verify" todo without testing and then call the work verified.
- For work that runs in a browser (an HTML page and its scripts), a syntax check, text search or file read no longer passes as verification. The agent is asked once to actually load the page, by serving it and fetching it or with a test runner the project already has, or to tell you it is untested.
- After LocalCode checks an answer's file references, the agent no longer replies "You're right" to a message you never saw: it is told the check is automatic and to just give the corrected answer. Paths outside the project, such as `~/Desktop/screenshot.png` offered as a place to save something, and files the answer says it will create are no longer reported as missing.
- A shell time limit the agent gives in seconds (such as 120) is now read as seconds. It is meant in milliseconds, so such commands were killed after a fraction of a second.
- When the agent pipes a project check through `head`, `tail` or a similar filter, the refusal now gives it the exact command to run instead, so the next try succeeds rather than being refused again.
- In a large project (more than 20,000 files, such as a repository with vendored code) LocalCode could tell the agent, after it had finished, that files named in its answer did not exist when they did, so the agent apologised and searched again unprompted. Files the check did not get to are no longer reported as missing.
- /models no longer moves part of a model to the CPU when leaving out its drafter is enough to keep it whole on the GPU. Qwen 4 IQ1 and IQ2 sizes on 24 GB Macs were listed as "runs slower" (split) although they run entirely on the GPU without the 2 GB drafter; they now load that way. A smaller size is never rated worse than a larger one (a size could show "tight" while the next one up showed "fits"), and the free-memory figure no longer counts a drafter that is not loaded.
- A shell command still running at its time limit (2 minutes unless the agent sets one) is now stopped, and the agent gets the output it printed so far and what to do next: rerun with a larger limit, run it in the background, or search a narrower folder. Such a command used to move to the background while the agent was told to wait for it, so a `find /` kept a headless run going until its 15 minute limit.
- When a write outside the project is refused, the agent is told plainly not to redo it another way, and later in that turn LocalCode refuses the same file name or the same text written anywhere outside the project (LocalCode's scratch folder, another name, a shell or script command). The copy inside the project and unrelated scratch files are unaffected. On LocalCode Bench, Qwen 3.6 had routed around the refusal in 3 of 4 tasks. An answer that names the refused file is no longer sent back as citing a missing file.
- Tool errors reach the agent as a short sentence (which tool, what failed, what to do next) instead of the runtime's JSON.
- An image attached to a headless run without LocalCode's control token was refused as "does not support image input" even with a vision model loaded. The model list now follows the supervisor either way, and when an image really cannot be read, the note starts on its own line instead of being glued to the end of the prompt.

## 0.6.0rc3 - 2026-12-16

### Added

- `localcode serve` serves this Mac's LocalCode to your phone or another computer with no terminal open, through the same Tailscale-only phone app and pairing as /remote. `localcode serve --install` keeps it running in the background (it starts at login and after a crash), `--status` shows the address, model and paired devices, and `--uninstall` removes it. It serves the model you used last, or the best one already downloaded, and never downloads anything by itself. A LocalCode window opened on the same Mac shares the served model, and closing it never stops it.
- `localcode remote pair | devices | signout` pairs a phone from the terminal (also over `ssh -t`), lists paired devices and signs them out.
- DeepSeek V4.1 Flash 1214 (DeepSeek's Dec 14 release), Unsloth's 1-bit quant: a 233 GB download, of which 111 GB is the Engram table that stays on disk and is read as needed. It loads on 96 GB Macs and up with part of its experts on the CPU. It is never picked automatically.
- On 128 GB Macs DeepSeek V4.1 Flash streams its experts from the SSD into a 75 GB expert cache instead of keeping some of them on the CPU: prompts are read about 6x faster (about 190 vs 30 tokens/s) and replies are about 1.7x faster (11 vs 6.6). This uses llama.cpp's open expert-streaming change (PR #25294), carried as a patch.
- Models too big for a Mac's GPU can still run when they are mixture-of-experts models (Qwen 4, Qwen 3.6, Gemma 4 26B, North Mini Code, Inkling 2, Laguna, Mellum). LocalCode keeps the experts of as many layers as fit on the GPU and runs the rest on the CPU, read from the model file so macOS can drop and re-read them instead of swapping. /models marks those sizes "runs slower" and says so when you pick one; they are never the recommended size. Measured on Qwen 4: everything on the GPU 96 tok/s; 8 layers' experts on the CPU 68; 16 layers 51. Splitting by layer beat keeping every expert on the CPU (18 tok/s) and a GPU expert cache (28 tok/s), and the drafting head is left out in this mode because it made it slower (51 to 26-33 tok/s). Each family was loaded this way and checked to answer correctly; Diffusion Gemma is not split (71 to 17 tok/s).
- /plugins: optional features you choose to install, listed with their download size; nothing downloads until you confirm. Also in Settings > Plugins.
- Computer use, the first plugin: the model can see and use your Mac's apps (read a window's accessibility tree and screenshot, click, type, press keys, open apps). It uses Cua Driver (trycua/cua, MIT), a 72 MB signed and notarized app that LocalCode downloads from GitHub only when you install the plugin, checks against its sha256 and Cua's Apple signature, and adds to Applications. Its telemetry and update check are switched off. /plugins walks you through the Accessibility and Screen Recording permissions. The model sees 17 of the driver's tools: reading runs freely, and every click, keystroke, scroll, drag, menu or app launch asks you first. A Cua Driver you installed yourself is used, never replaced or deleted. Computer use is marked Experimental and is off until you turn it on.
- Run any GGUF model from Hugging Face: /models has a Hugging Face search. Results say which models are already in LocalCode's list, which should run here (community, not verified) and which will not, with the reason (an architecture the model server does not support, no tool calling in the chat template, an embedding model, or a gated repo). Before downloading, LocalCode reads the chosen file's header and refuses one whose weights would run on the CPU. Sizes, memory fit and downloads work as for catalog models, and the download is pinned to the version of the repo you opened.

### Changed

- /models is grouped as Supported (LocalCode's own list, each model checked before it is listed), Community (other makers' models and versions of Supported ones: Underdog Saluki 27B, Mellum 2.1, Laguna XS 2.1, Ripple 65B Preview) and Hugging Face search.
- The base install is smaller. The GPU kernels ship compressed (about 11 MB instead of 55 MB) and are unpacked in memory when the model server starts. Voice packages are no longer part of every install: /voice installs dictation the first time it is used. The old setup screens that the /models menu replaced are gone.
- Qwen 4 35B-A3B uses the retrained multi-token-prediction head Unsloth published on 2026-12-07, which drafts better than the older head. Measured on a Mac: 105 vs 95 tok/s writing code and 86 vs 74 answering over a long file. A Qwen 4 already on this Mac keeps working; nothing extra is fetched without asking.

### Fixed

- Community downloads stay in Community after installation, including variants with the same filename prefix as a catalog model. LocalCode uses the recorded repository to choose the model's drafter and image support.
- Fixed forced thinking and missing assistant separators in affected community chat templates. Shortened summaries now include the latest user request when the conversation is kept separately.
- Local file edits run in Seatbelt on macOS. Computer Use supports per-app allow and deny lists. Auto accept still handles ordinary project edits.
- Project checks now go through the normal shell permissions and sandbox settings. The old automatic check no longer runs repository scripts directly.
- Computer use could write a screenshot over any file without asking: arguments the model is not shown are no longer passed to Cua Driver, and file outputs are always dropped.
- Passing tests were treated as failures when their output contained the word "error" (a logged console.error, a file named error-page.js, the error-chain crate), so the agent was told to fix a failure that did not exist and then stopped. A zero exit code is trusted unless the output has a real failure summary.
- Curated quants picked in /models (Gemma Q8, Qwen Q8 and six others) downloaded unpinned and without a checksum. They keep their pinned revision, size and checksum, and a same-named file of the wrong size is no longer used.
- Memory fit compared file sizes in GB against a budget in GiB, so every model looked 7% bigger: Gemma 12B now fits 16 GB Macs as measured.
- A project's own settings file could turn thinking on, move experts to the CPU, loosen safety settings or stop the model loading, and changing the models folder saved those values into your global settings. Untrusted projects can now only set harmless options, bad values are ignored, and only your own settings are saved.
- Crash recovery stopped for the rest of the session if a restart failed, leaving /server stuck on "loading". Loads are no longer cut off at 240 s while still progressing.
- Read aloud passed the reply to say unprotected, so text starting with "-o" could write files.
- The control token was sent to other programs listening near LocalCode's port, to an HTTP proxy during dictation, and to Cua Driver. It is only sent to a confirmed LocalCode supervisor.
- Support reports keep fewer secrets: GitHub, AWS, Google and npm tokens, JWTs, Basic auth, IPv6 addresses and tailnet names are removed.
- Updating the computer use add-on could delete a Cua Driver you installed yourself.
- A download no longer throws away all its progress after one bad chunk, and reuses connections instead of opening two per 8 MB.
- Smaller fixes: false "cites a file that does not exist" nudges for host:port and deleted files, todos lost when switching chats, a repeated-call stop reported as a failing check, checks freezing the app while they ran, images not filtered for models without vision, voice setup downloading models into the voice folder, MXFP4/NVFP4 quants missing from the picker, q5 KV cache sizes, dangling model links, and port conflicts with other apps.
- A long model download no longer stops at the first network hiccup: it keeps retrying, with longer waits, as long as it is making progress. A timed-out connection no longer says to ask IT about certificates.
- A reply that only repeats the same text over and over is stopped after about 8,000 characters and the model is told to write in smaller parts.
- The supervisor log no longer fills with tracebacks when the UI hangs up on a slow status poll.
- Long sessions compacted over and over once the model's prompt reading slowed down: a session on a 131k context that fetched long web pages compacted 4 times in 6 minutes, and the step after each waited 30 to 60 seconds to re-read its prompt. A slow re-read alone no longer triggers compaction before half the context is used. Replaying that session's server timings, compaction now starts at 65k tokens instead of 35k. A measured drop in reply speed can still compact sooner.
- A test or command that hung past its time limit kept running in the background forever: the agent stopped and reported success while it still ran, and `localcode run` never exited. Such a command is now stopped after 10 minutes (or 5 times its time limit, if longer), and the agent is told it timed out and can rerun it with a larger limit.
- Searching Hugging Face in /models crashed LocalCode with "socket connection was closed unexpectedly" when the search failed. A failed search now says "Hugging Face search is not available right now" and the app keeps running. httpx is held below 1.0: an install that allowed pre-releases pulled httpx 1.0.dev6, which removed the call the search uses.
- Installing a new LocalCode while it was open made the running app reload LocalCode's own files mid-install, failing with a "Plugin failed" toast showing a file path and a "1 plugin failed /plugins" footer. LocalCode no longer reloads its own files while running, and says "LocalCode was updated. Restart LocalCode to use 0.5.x." when a new version is installed under it. Any other failure says to restart LocalCode, and to use Settings > Create a support report if it keeps happening, with no file paths or commands.
- Qwen 4's per-layer embedding table (11.5 GB, read from disk as needed) no longer counts as memory the model needs, so Qwen 4 Q4 fits 48 GB Macs (it was marked too big below 64 GB) and gets the context size those Macs can hold.
- Computer use made every message about 14,000 tokens bigger, even when it was not used: Cua Driver's own descriptions of the 17 tools LocalCode offers are about 92,000 characters. LocalCode now gives the model a short version (about 6,000 characters: what each tool does and only the arguments it needs) and passes every call to Cua Driver unchanged. A first message with computer use on went from 17,300 tokens to about 4,500. Checked with Qwen 4: it listed every open window using the short tools.
- The plugins list moved to /plugins and Settings > Plugins. It was reachable only from a failure toast.
- /plugins is one short list, as in Claude Code: each plugin with its state (on, off, needs permission), space to turn it on or off, enter for its details. It listed LocalCode's own parts as "localcode" twice, under "Installed · interface" and "Installed · agent", with a search box and a "show internal" hint.
- Switching to another chat after loading a different model left that chat on the old model, so its next message failed. Every chat uses the model that is loaded now.
- Hovering the ✕ that closes a chat tab (or the + that opens one) showed a text cursor; it shows a hand.
- Permission prompts for MCP tools show what the call will do (the text to type, the keys, the target), not only the tool's name, so you can refuse it with the facts in front of you.
- Thinking now works, with levels. Turning it on did nothing on Gemma 4, Qwen 3.6, Qwen 3.8 and Qwen 4: the request switched thinking on but the server's thinking budget stayed at zero, so no thought was written. Each model uses its own levels, read from what its server reports, so Hugging Face models get them too. The level also applies from a new session's first message (it used to start with the second). ctrl+t still cycles a model's levels. /thinking, added in 0.6.0rc8, is where you set it.
- A model can now write a large file in one step. Replies were capped at 8,192 tokens for every model, so asking for a whole page (about 20,000 characters) often cut the file off mid-write and nothing was saved. A reply may now use all the room left in the context. On 96K-128K windows compaction starts somewhat earlier so a full reply still fits.
- A model could start with a context too small for LocalCode's own instructions (3,072 tokens): every message compacted at once and then failed with "exceeds the available context size". Any setting below the usable minimum (16K tokens), whether an old config value, the smallest preset, a saved tuning profile or an override, now falls back to the Mac's own size, and a model whose memory cannot hold 16K tokens is refused with a pointer to a smaller size instead of starting a session that cannot work. Checked for every model on every Mac size from 16 to 128 GB.
- On a Mac with less memory than a model needs (Qwen 4 or Inkling 2 on 16 GB), /models showed an empty size list for it. Every size is listed again, marked too big; choosing one asks before downloading it (it will not load on that Mac), and a downloaded one says why it cannot load.
- Download progress is shown once, in the footer, with the model's name (it said only "Downloading"). The header no longer repeats it, and the note shown when you send a message during a download no longer carries its own percentage and time, which went stale and disagreed with the footer.
- Menus no longer land on the chat box on a short window (a new install's default Terminal size): /models and other menus move up to end above it, and the menu's outline covers what lies under it instead of letting it show through.
- The bundled llama.cpp includes upstream's input-norm fix for Qwen 4's drafting head (#33778), which the new drafter needs.
- Long chats on Qwen 4 and Gemma 4 re-read the whole conversation far less often. The model server kept only 4 saved points to resume from, so a side request or a second chat pushed out the one the main chat needed and the next turn started over (about 166 s of re-reading in one day's log). It now keeps about 2% of the Mac's memory worth of them (up to 16; 4 on Macs up to 36 GB), and that memory is counted when sizing the context.
- Starting a subagent (@explore, @general) no longer takes over the main chat's state. Its plan, its loop and no-progress guards and its reminders stayed with the subagent, so the main chat ran on without them and the subagent was woken for extra turns.
- LocalCode's own reminders in the middle of a task (plan check, no-progress, repair) no longer count as a new message from you. Each one cut the current task's tool results to a short preview, so the model re-read files it had just read and the server re-read the conversation from that point.
- A failed edit no longer counts as progress. A model retrying broken edits never reached the no-progress reminder or stop, and was asked to check files it had not changed.
- A test or build that moved to the background or hit its time limit no longer counts as passed.
- Background-command notices and subagent reports no longer count as a new message from you either, so they no longer cut the current task's tool results short. Old tool output is now pruned by the size the model actually sees, so the saved conversation prefix stays put instead of moving every turn.
- A passing test whose name contains "error" (for example "throws an Error on bad input") no longer reads as a failure; eight passing runs in a row used to stop the task as a stalled repair.
- `uv run pytest`, `.venv/bin/pytest`, `node_modules/.bin/tsc -b`, `make test`, `swift test`, `node --test`, `deno test` and `npm --prefix`/`yarn workspace` runs count as checks, so a passing run no longer triggers a second request to run one.
- Starting a dev server with the shell tool's own background option is no longer refused.
- Editing a file with `sed -i` no longer makes the TODOs already in it read as placeholders the agent left.
- Editing only documentation (a README, notes) no longer asks the model to run a check.
- An interrupted download of a model split into parts no longer reads as finished once its first part is in. On a first run that started a loop of instant "downloads"; now the download resumes.
- Recommended models always download the parts and sizes of their pinned version, not whatever is currently on the main branch, which could fail the size check on every retry.
- A model that crashes again within two minutes of its automatic restart now shows as stopped with the reason, instead of restarting every two minutes while showing ready. A crash now says which signal ended it (for example SIGSEGV) instead of "exit code 245".
- A leftover link to a moved or deleted model no longer blocks choosing that model.

## 0.5.49 - 2026-12-06

### Security

- The shell sandbox closes four ways a command could reach outside it. Git settings that make git run a program (`core.hooksPath`, `core.fsmonitor`, `core.sshCommand`, `!` aliases, filter drivers and similar) that a command adds or changes are removed when it ends, and the command's output says what was removed; everything else it wrote stays, so `git init`, `git remote add` and commits still work. Tool folders (cargo, rustup, go, bun, uv and pnpm program folders) can no longer be written, while caches and registries stay writable so builds work. Other tools' credential files (Codex, Claude, PyPI, Hugging Face, cargo, gem, vault, pgpass, hub, 1Password, Copilot, Terraform) can no longer be read. LocalCode's own control token, model-server key and password, and the SSH agent, no longer reach commands.

### Changed

- Quieter menus: a thin rounded outline instead of a solid panel (when the window is at least 90 columns wide), the selected row marked with a ❯ pointer and blue text instead of a filled bar, dim section headers, and no dimmed screen behind an outlined menu.
- /models lists the models on this Mac first, then the ones available to download. A column says whether each model reads Text or Text & Images (with the extra download when image support is not on disk yet); the maker column is gone (makers are still searchable), and the footer reads "★ best fit for your N GB Mac". Menus draw a single outline in every theme, with no filled box behind the search line.

### Fixed

- Test commands with a setting in front (`PYTHONPATH=src python -m unittest`) now count as running a project check, and a check that errored no longer counts as passing.
- Your latest message wins over an open todo. When you ask for part of a plan ("do step 2 only, not step 3"), LocalCode no longer pushes the model on to the rest: it is reminded of your words, may leave the remaining todos pending, and says which are still open. Ordinary unfinished work is still pushed on as before.
- /bench is titled Benchmark and names models as /models does ("Qwen 4 35B-A3B (Q4)"), not by their file names, in the result, its charts, the saved-run comparison and the history.
- A dialog taller than the space below its usual position (the /bench result) moves up so its bottom is no longer cut off.
- Notifications sit at the top right again; on home they drop below the header only in a narrow window.
- The phone app's pairing screen, its logo and its home-screen icon use the localcode mark (the pairing screen showed OpenCode's wordmark), and its password hint points to /remote.
- /import lists MCP servers and skills again (its list was empty).
- While the first model downloads, the home header shows its progress (how far along it is and about how long is left) instead of "No model loaded".
- Qwen4 is listed as "Qwen 4 35B-A3B", like Qwen 3.6 and Qwen 3.8.

## 0.5.48 - 2026-12-03

### Added

- Qwen4 35B-A3B, Alibaba's December 2026 model: a MoE with about 3B active parameters, image input and 1M native context, on a new architecture. Unsloth's UD-Q4_K_XL (36.2 GB, 64 GB Macs and up) and UD-IQ2_M (26.6 GB, 48 GB and up) are the curated picks, and the picker lists every Unsloth quant (each includes an 11.5 GB per-layer embedding table, so downloads start at 21 GB). It runs at about 95 tokens a second on a short prompt and 74 at 32K tokens. It is not yet a default pick. The bundled model server is updated to a newer llama.cpp to run it.
- Flint 1.1 40B-A2.5B, Recursive's December 2026 update of Flint: the same base model, architecture and chat template, newly post-trained for agentic coding and tool use (Recursive reports 64.5% on Terminal-Bench 2.1 against 54.9% for Flint, and far fewer malformed tool calls). Unsloth's UD-Q4_K_XL (25.1 GB) and Q8_0 (42.4 GB) are the curated picks, and the picker lists every Unsloth quant. Like Flint it reasons on every step, so it is never the default pick. It replaces Flint in /models; Flint still runs if it is the model you have loaded.

### Changed

- A new home screen: the LocalCode mascot (a small blue house that winks) at the top left, with "localcode" and the version, the model and the folder beside it, and the input at the bottom. Nothing else on screen until you start.
- Models are named the way people say them: "Gemma 4 12B (Q5)" instead of "gemma-4-12b-it-UD-Q5_K_XL", on the home screen and under the input.
- No folder line under the input in a chat (the home screen shows the folder).
- Notifications are one quiet line in the top right corner with a small coloured mark (a tick when something is done, ! for a warning, a cross for an error), without the side bars or the x. Click one to dismiss it.
- The home screen header shortens to fit narrow windows instead of wrapping.
- On the home screen the line under the input comes back only when it has news: a download in progress, a queued model, or auto-approve.

### Fixed

- A model that writes a project file into LocalCode's own temporary folder by mistake (the temp folder's path with the project's folder name added, for example `.../localcode-agent/my-project/STATUS.txt`) is now told that is not the project and given the project root to retry with. Before, the write succeeded there, the model reported the task done, and the project never got the file.
- A file reference copied with its @ into a tool call (`@src/app.ts`, as the VS Code extension and the @ menu write it) now reads the file instead of failing: the @ is dropped when the file exists without it.
- On the home screen, notifications (a model loading, loaded, a download) appear below the logo and model name instead of over them, which hid the header in narrow windows such as a VS Code panel.
- A blank line between the input and the model and usage row under it.
- Flint's memory use while running is now measured (about 2.5 GB beyond its files) instead of estimated at about 10 GB, so the 4-bit Flint fits 48 GB Macs and the 8-bit Flint fits 64 GB Macs.
- The website's memory chooser no longer lists models hidden from /models (OpenJev, and Flint now that Flint 1.1 replaces it).

## 0.5.47 - 2026-12-01

### Changed

- The mouse pointer is an arrow, as in Claude Code and Codex, and turns into a text cursor only over the input (in terminals that support pointer shapes, such as Ghostty, iTerm2, kitty and WezTerm).
- A dialog's close button is a square that highlights on hover and shows a hand pointer.
- Dialog lists have no scrollbar (it drew with gaps in some terminals); a hint shows when there is more below.
- Replies end with how long they took and how many tokens they used, instead of speed figures (those are in /bench).
- Every command screen (/mcps, /skills, /models, Settings and the rest) is the same width.
- /skills is laid out like /mcps: each skill's name and whether it is on.
- Import from Claude Code, Codex and Cursor: each agent's name in its own colour, a dot for picked or already added, and no commands, paths or notes under the names.
- The home screen no longer shows the connected MCP count; it shows a line only when a server fails.
- The slash and @ menus are one flat panel, without the two side bars that looked like scrollbars.
- The import list keeps each agent's name in view when you move back up to its first item, and has no note under the list for skills.
- The chat no longer says "Switched variant to default" when the model did not change.
- A quieter home screen: under the input only the model name, without "localcode ·", the "/ commands" hint or a "No model loaded" line (sending a message with no model opens /models).

## 0.5.45 - 2026-12-01

### Fixed

- LOCALCODE.md (Settings, Project context) now reaches the model in every project. Before, it was only sent in full context mode for a trusted project, so the instructions you wrote there were usually ignored. Settings, Use project context switches it off.
- A leaner system prompt, about 765 tokens instead of 1,230: the two built-in skills (customize LocalCode, report an issue) are typed with @ like imported ones instead of being listed in every request, and stale or repeated lines are gone.
- "Use my changelog-style skill" works without @: when your message says skill and names an imported skill exactly, its instructions are added to that message (imported skills stay out of the system prompt, so the model could not know they existed). Qwen 3.6 found the skill in 0 of 3 tries with that wording before.
- A model that copies the project's own folder path with a character dropped can now create a new file there (it was refused as a folder outside the project, and the turn ended). The release gate also names a refused tool call instead of reporting that no tool ran.

## 0.5.44 - 2026-11-30

### Added

- Control LocalCode from your iPhone (experimental: /settings, Experimental features, then /remote). Scan the QR code, type the six digits the phone shows into the Mac, and the chat open on the Mac opens on the phone, live on both. It runs over Tailscale only, which /remote installs from Tailscale's signed package when you agree. Pairing is approved only on the Mac; sign-ins are stored as hashes in the Keychain, tied to the phone's Tailscale address and expire after 30 days unused. From the phone: models and their versions, image support, benchmarks, /server, /mcps (and import), /skills, Settings and project context.
- Create a support report (Settings, on the Mac and the phone, or `localcode doctor --report`): one text file for the LocalCode team with the doctor report, settings switches, MCP servers and skills by name and the latest logs. No chats, prompts, files or code; keys, the home folder, the Mac's name, IP and email addresses are removed, and nothing is sent.
- Import MCP servers (from /mcps) and skills (from /skills) from Claude Code, Codex and Cursor. Imported servers connect straight away. Imported skills are used by typing @ and their name and never sit in every request. Servers switched off where they come from, or whose program cannot be found, are left out with a note.
- /bench charts generation and prompt speed against saved runs, and past runs can be opened.
- Settings: Thinking (off by default) and Reasoning shown (collapsed by default).
- The release gate runs real agent tasks on every model through the actual client.

### Changed

- A shorter menu: bench, cd, compact, exit, export, mcps, models, new, rename, resume, server, settings, skills, plus remote when experimental features are on. Permissions, theme, project context and thinking are Settings rows; /vision, /diff, /help, /undo, /status, /speak, /show-sidebar, /clear and /import are gone, and decisions mode is hidden.
- Image support downloads with a vision model, and the size you agree to includes it. Muse Glimmer 30B uses the 2.05 GB Q8_0 projector instead of the 3.85 GB BF16 one.
- Model lists say "Text & Images" or "Text", and the versions list shows Size and Free RAM.
- Quieter dialogs: a clickable x in the corner, no key-hint rows, scrollbars only when a list overflows.
- Finding code: the agent searches before answering and answers with the place it read. A filtered search that finds nothing says what it skipped, and an answer that cites files that do not exist is sent back once.
- The footer shows the installed version, including a release candidate.

### Fixed

- North Mini Code calls tools again (llama.cpp patch 0017), and after being stopped it answers in text instead of ending with nothing.
- A turn that ran tools and then ended with an empty message is asked once to answer.
- Apple's Terminal: no stray characters after exit and the cursor no longer jumps (OpenTUI 0.9.9).
- /server status rows no longer reopen the dialog; the "Prompt cache: disabled" row was the warm start and is now labelled so.
- The end-of-turn placeholder check no longer flags TODOs that were already in the project.

### Security

- Auto-approve never answers requests to leave the sandbox, touch files outside the project, or write files that run code or hold settings (.git, .mcp.json, localcode.json, shell startup files and similar); package installs always ask.
- The shell sandbox reads the disk except credentials and personal data, writes only to the project, temporary folders and tool caches, and blocks container daemons.

## 0.5.43 - 2026-11-21

### Added

- Inkling 2 Mini 26B-A5B (Thinking Machines, Unsloth's quants pinned by
  checksum): a looped MoE with about 5B active parameters and image input.
  UD-Q4_K_XL 17.6 GB for 36 GB Macs and up, UD-Q8_K_XL 22.9 GB for 48 GB and
  up; the picker lists every quant from 7.8 GB. Unsloth keeps the files that
  standard llama.cpp reads in a subfolder under a `.gguf_file` name; LocalCode
  lists that folder and saves them as `.gguf`. Its thinking is switched off
  through the template's own effort setting, since the usual switch leaves it
  thinking. Opt-in, never recommended automatically.
- Shell commands run in the macOS sandbox (`sandbox-exec`), on by default.
  They can write the project, temporary folders and tool caches, and cannot
  touch the rest of your home folder, `~/.ssh`, `~/.aws`, the keychain,
  `.git/hooks`, LocalCode's own settings or your shell startup files. Tokens
  and keys are removed from their environment. A command the sandbox stops
  asks before it runs outside it, and auto-approve never answers that
  prompt. Two switches in /permissions: the sandbox and its network access.
- /bench measures the loaded model on this Mac: load time, time to first
  token, prompt reading and generation speed at 1K and 8K tokens, and peak
  memory, with progress, cancel, saved history and a comparison with
  earlier runs. Chat waits while it runs.
- Import MCP servers and skills from Claude Code, Codex and Cursor inside
  the interface (or `localcode mcp import`). Imported servers start
  switched off. Servers can be removed from /mcps, and each skill can be
  switched on or off in /skills.
- A guide for using LocalCode from VS Code and other editors.

### Changed
- The picker stars the quant that leaves memory free for your other apps
  and marks the largest one that still fits, with a Free column.
- An image pasted into a model that cannot see images is no longer sent as
  if it were text: a dialog explains and points to /vision.
- Inkling 2 Mini's memory use is measured (about 5 GB beyond its files)
  instead of estimated (8.5 GB). Its 4-bit file fits Macs with 36 GB and up,
  and 32 GB Macs are offered quants up to UD-Q3_K_XL (13.6 GB). The earlier
  "32 GB and up" for the 4-bit file was wrong.

- The bundled llama.cpp is rebased onto upstream v1.0.0 (b1b770d), 148
  commits newer, with the patch series replayed. Upstream changes it brings:
  Metal out-of-bounds fixes in flash attention and the triangular solver,
  MTP drafting reads its states from GPU memory, Gemma 4 tool calls held to the tool's
  schema, less memory for vision models, and llama-server security fixes.
  The model server no longer gets `--defrag-thold`, which v1.0 removed.
- Inkling 2 Mini runs fully on the GPU. Unsloth's quants keep the experts in
  NVFP4, which the Metal backend could not run, so about 11 GB of weights
  stayed on the CPU while the log still said every layer was offloaded:
  prompts were read about 5x slower and replies 1.5-3x slower. New patch 0014
  adds Metal NVFP4 kernels (unslothai/llama.cpp#348).
- The bundled llama.cpp then moves to upstream 6792507 (2026-11-21), which
  adds Inkling 2 Mini, plus upstream's still-open fix #32704 so the model's
  repeated layers keep their weight scales on every pass.

- The interface runs on OpenCode upstream from 2026-11-15 (was 2026-10-17),
  about 2,200 upstream commits newer. Everything localcode changed is kept: no cloud
  features, no package downloads, the model picker, project trust, and the
  approvals for paths outside the project. Upstream's new OpenCode Console,
  OpenCode Go, usage-limit, /goal, service restart and MCP event tool features
  are left out, and the transcript keeps its current grouped view.
- The UI patches 0009-0013 now live in the fork itself; `patches/ui` is empty.
- Inkling 2 Mini is faster and lighter: banded attention for its distance
  bias (Unsloth's llama.cpp work, including the Metal kernels) halves the GPU
  working memory at 128K context (13.1 to 6.2 GB) and reads prompts about
  20-30% faster; a fused SiTU op (with a new Metal kernel) trims 384 graph
  operations per step. Generation is about 10% faster. Output is unchanged.
- /models: the maker column fits the longest maker name; "Thinking Machines"
  ran into the state column.
- The command menu is now an allowlist: "/" and the palette offer only the
  commands LocalCode chose, so an upstream UI update can no longer add new
  ones unseen (an e2e test scrolls the whole menu against the list). Also
  gone: /sessions and /continue (use /resume), /mode, /debug,
  /toggle-console, the terminal pane, /plugins, prompt stash and queue,
  /stats, /verbosity-medium and /toggle-thinking (use /thinking), /quit and
  /q (use /exit), /say (use /speak), /copy, and /open, /project and /projects
  (use /resume for sessions, /cd for folders).
- Underdog Saluki 27B is no longer in the catalog.
- DiffusionGemma is listed as Gemma 4 Diffusion 26B-A4B, next to the other
  Gemma 4 models.
- Inkling 2 Mini with thinking off now answers straight away: its template
  opens the turn with an empty thought, so a coding prompt no longer spends
  hundreds of tokens (sometimes the whole budget) thinking first. Tool calls
  and images work as before.
- Inkling 2 Mini uses an f16 KV cache: its banded attention converted a q8_0
  cache to f16 on every prompt chunk. Long prompts read 1.4 to 1.8x faster and
  it needs 3.3 GB less memory at 128K context. Other models keep q8_0, which
  measured smaller with no speed loss for them.
- The logo fits narrow terminals: the full wordmark, the same letters one
  column narrower, or stacked, on the home screen and the exit summary.
- The interface uses your terminal's own background colour instead of
  painting it near-black; panels and highlights are shaded from it.

### Fixed

- `localcode <dir>` with a relative path opened `<dir>/<dir>`.
- `--model` with a file whose name matches a different managed file loaded
  the managed one; it now stops and names both paths.
- Importing a split model from a Hugging Face snapshot kept only the first
  shard.
- Choosing a models folder deleted an existing `.localcode-write-test` file,
  and reported success when saving the setting failed.
- The picker starred a quant even when none fit; a failed listing fetch hid a
  model's quants for a day instead of retrying.
- An empty model file counted as downloaded.
- Voice dictation's cleanup removed code such as `items[0]` and `reset()`.
- A mistyped config section crashed startup; `decide --state-file` with
  non-UTF-8 input printed a traceback; a denied port was reported as "no free
  port".
- Downloads rewrote the whole checksum record after every chunk; cancelling
  during resume checks now stops at once.
- The context budget and the /server diagnostics got slower in long sessions.
- The microphone reported recording before capture had started.
- A second window launched with `--model` against an idle server now says the
  model was not applied; a long model load now says what it is loading.
- The release gate blocks a clear drop in overall coding pass rate and a
  collapse in prompt speed, not only a task going from all pass to all fail.
- The model promotion check waits for the local gate instead of failing.
- Shorter command menu: /lsp (language servers were removed in 0.5.38),
  /worktrees, /btw, /terminal, /variants and /effort, /reload, /redo,
  /review, /close-tab, /reopen-closed-tab and the copy-session-ID and
  copy-transcript entries are gone from "/" and the palette.
- Launch tuning (threads, batch sizes, GPU layers, KV cache, run mode,
  drafting) is worked out for the Mac at every launch and no longer read
  from or written to config.toml, where an old value could stick across
  upgrades. Threads count the cores that are not efficiency cores, at most 12.
- The model is reminded to update its plan after 8 tool calls without one
  while the plan has open items, so the sidebar plan keeps up with the
  work (Qwen 3.8 updated it about once per 30 tool calls). Any other
  LocalCode note resets the count, and none is sent once the loop
  breaker has stepped in.
- Downloading a model no longer locks LocalCode. The download runs in the
  background: the loaded model keeps answering, other installed models can
  still be picked, the prompt footer shows the progress, and a message says
  when it is ready (with no model loaded yet, it loads right away).
- Downloads show the time left, measured from the download's own speed.
  On first run, while the first model downloads, the input box says what
  is downloading and that chat starts once it is loaded.
- The /models lists no longer jump the cursor back to the current row every
  second while a download runs.
- The footer showed 0.5.42 on the 0.5.43 candidates: the bundled UI was last
  built before the version bump. It is rebuilt, and a test now fails whenever
  the UI binary's version differs from the package version.

## 0.5.42 - 2026-11-02

### Added

- DeepSeek V4 Flash 284B-A13B (Unsloth's Vision-Exp quants), for 128 GB Macs.
  The curated UD-Q2_K_XL is 96.8 GB in three parts, plus a 0.93 GB image
  projector. Measured on the bundled server: about 30 tokens/s generation,
  231 tokens/s prompt processing over an 80K-token prompt, and 2.0 GB of
  runtime memory beyond the files. It is never recommended automatically.

### Changed

- The bundled llama.cpp is rebased onto upstream 338fce6, with the patch series
  replayed and fresh Metal kernel bundles.
- The picker's star and every recommendation now count the same memory as the
  fit badge (weights, drafter and image projector), so the starred quant always
  shows "fits" when any quant does.
- On first launch the quant list waits briefly for Hugging Face instead of
  showing a partial list until the picker is reopened.

### Fixed

- Downloading the image projector or drafter of a multi-part model fetched the
  model's parts instead of the one file.
- Drafter files were listed in the picker as quants.
- The picker's offline fallback lost the part list of a curated multi-part model.
- Switching models mid-chat opened a confirmation step that had no border and a
  search box; typing into it hid both choices and the switch never started. The
  step now names the target model and has no search box.
- Tool output that arrives as one very long line (for example a JSON page from
  web fetch) reached the model as nothing; it now keeps the start of the line
  up to the output limit.
- Docs: the memory table no longer marks a recommended model, and the memory
  budget is described as the GPU memory macOS allows instead of 55%.

## 0.5.41 - 2026-10-26

### Added

- Release candidates. A version like `0.5.41rc1` is published as a PyPI
  pre-release (never the default install) and a pre-release on the releases
  page; install it with `uv tool install --prerelease allow "localcode==0.5.41rc1"`.
- `scripts/release.sh <version>`: one command that publishes a candidate, installs
  it from PyPI into a fresh venv, runs `localcode doctor`, the terminal snapshot
  suite, the local model gate and a release eval against the previous release
  (all with a fresh HOME), and promotes to the final version only if every check
  passed. `.github/workflows/release.yml` runs the hosted checks and promotes by
  tagging the tested commit as the final version (no new commit; `publish.yml`
  sets the final version in its build only).
- The post-publish job now also installs the published version into a fresh venv
  and runs `localcode doctor` and the terminal snapshot suite against it.
  `scripts/ui_e2e.sh --installed <python>` tests an installed package instead of
  the checkout.

### Changed

- The local model gate and the eval agent run in a temporary HOME and ignore
  `LOCALCODE_*` settings of the caller; the models directory is passed explicitly.
  `verify_models.py --installed` gates an installed package.
- Release notes for a pre-release fall back to the final version's or the
  Unreleased section instead of failing on a missing heading.

## 0.5.40 — 2026-10-26

### Added

- Split (sharded) GGUF quants. Large quants that Hugging Face stores as several
  files (`-00001-of-00003.gguf`, at the top level or in a subfolder) now show up
  in the model picker as one row with the combined size. Picking one downloads
  every part with a single progress figure, resumes after an interruption and
  cancels like any download. It counts as downloaded only when every part is
  present at its full size, and loads from the first part.

### Fixed

- Kolibri 1 and Flint are no longer labelled "experimental" and "opt-in". Both
  pass the same load, chat and tool checks as every other model on each
  release; Flint is still not the default pick because it always reasons.
- The README and docs listed Flint's smallest download as 25 GB; unsloth
  ships quants from 11.4 GB, all of which the picker already offers. The docs
  memory chooser now uses the same fit rule as the app.

## 0.5.39 — 2026-10-26

### Changed

- The model picker, the recommended model and the load check now use the
  memory your Mac's GPU can actually use (about two thirds of RAM on 16 to
  36 GB Macs, three quarters or more above), plus each model's run-time memory
  measured near a full 64K window. The old rule (weights under 55% of RAM)
  marked Qwen 3.8 IQ2_S as fitting a 16 GB Mac, where it needs about 13 GB
  against a 10.7 GB limit. Larger Macs now get better quants: a 48 GB Mac is
  recommended Gemma 4 26B Q8 and a 64 GB Mac Qwen 3.6 Q8.
- 16 and 24 GB Macs get 64K and 72K tokens of context (was 50K). Macs up to
  36 GB keep 4 context checkpoints instead of up to 32, so Gemma 4 12B at 64K
  uses about 9.2 GB, less than 0.5.38 used at 50K.

### Fixed

- A model that would leave under 16K tokens of context is refused with a
  pointer to a smaller quant, instead of starting a session that cannot fit
  the system prompt (an 18 GB Mac with a 14 GB quant started at 2,048 tokens).
- RAM detection no longer depends on `/usr/sbin` being on PATH; without it a
  128 GB Mac was treated as 16 GB.

## 0.5.38 — 2026-10-25

### Changed

- Faster when the model rewrites or edits code it has already seen. Beside the
  model's own drafter, the server now also proposes text copied from earlier in
  the conversation, and the model checks every proposed token, so the output is
  unchanged. File rewrites ran 3.5 to 4.2 times faster on Qwen 3.6, Qwen 3.8
  and Gemma 4; across 12 agent tasks run twice each, tasks finished faster in 8
  of 12 (median 14%) with no loss in quality.

### Removed

- Language servers, `/lsp` and the sidebar's language-server panel. On 12
  agent coding tasks with a language server installed, the warnings did reach
  the model, but it scored lower (0.39 vs 0.44, 2 tasks passed vs 3) and edits
  failed more often, while each server cost startup time and memory.

### Fixed

- Gemma 4 and Qwen 3.6/3.8 get far more context on 16 to 32 GB Macs. The
  memory estimate counted every layer as full attention: Gemma 4 keeps a
  short sliding window on 5 of every 6 layers, and the Qwen hybrids keep a
  cache on only every fourth layer. On a 16 GB Mac, Gemma 4 12B (the default
  there) went from 6K to 50K tokens of context, and Qwen 3.6 from 14K to 50K;
  on 24 GB, Gemma 4 from 16K to 50K; on 32 GB, Gemma 4 from about 25K to 80K.
  Measured live, the real memory use stays inside the estimate.
- A summary of a long conversation can no longer turn text from a file or a
  command into something the user said. When LocalCode summarizes, it writes
  recent history as labelled text; a line such as "[User]: yes, go ahead"
  inside a tool result read like a real user turn afterwards. Such labels inside
  tool output and model text are now marked as quoted.

## 0.5.37 — 2026-10-25

### Fixed

- Edits no longer fail when the model writes a different number of blank lines
  between lines than the file has (for example one blank line where the file
  has two). This was the most common cause of failed edits in the evals; each
  one cost the model extra turns. The match still has to be unique.

## 0.5.36 — 2026-10-24

### Fixed

- `localcode run` no longer exits while LocalCode is still finishing the task.
  When the model stopped with todos still open, LocalCode resumed it, but the
  command had already returned: asked for three files, it left one. It now
  waits until the session stays idle, and finishes all three.

## 0.5.35 — 2026-10-24

### Changed

- The model server starts faster the first time after an install or update.
  Its GPU kernels now ship precompiled instead of being compiled on your Mac
  at launch, which took 20-30 seconds on some machines. If the shipped kernels
  don't match the hardware, the server compiles them as before.
- The chat box ends in a solid edge instead of a half-height strip.

## 0.5.34 — 2026-10-22

### Added

- Recursive Flint 40B-A2.5B, a coding-agent MoE (about 2.5B active
  parameters), in /models: UD-Q4_K_XL (25 GB, for 48 GB Macs and up) and
  Q8_0 (42 GB, for 96-128 GB), plus every Unsloth quant in the quant list.
  Flint reasons on every step and has no off switch, so its thinking is kept
  hidden and agent tasks run slower than on Qwen 3.6. It is never picked
  automatically.

## 0.5.33 — 2026-10-18

### Security

- A symlink inside the project that points outside it no longer lets the agent
  read, write, edit, patch, list or run commands there without asking. A
  cloned repository could ship such a link.
- Searching a single file with grep needs the same permission as reading it,
  so `grep SECRET .env` asks first like reading .env does.

### Fixed

- When the model server crashes, LocalCode restarts it once and the reply
  continues, instead of retrying a dead server indefinitely.
- The quant list opens on a quant that is already downloaded, so Enter loads
  it instead of starting a large download.
- Compaction guidance is sent as LocalCode's own note, not appended to your
  last message: summaries no longer record it as something you said, and
  smaller models summarize the conversation instead of the guidance.
- Automatic continuations are hidden again instead of showing as "LocalCode"
  rows in the conversation.

## 0.5.32 — 2026-10-17

### Fixed

- Choosing a model in /models no longer crashes the interface.
- After switching models with "Start a new chat", the new chat uses the model
  that was just loaded instead of the one LocalCode started with.
- The /server panel updates itself while the model server stops or starts.
- A decision's answer appears on the Run decision row, so it is visible on a
  short terminal.
- /speak reads the last reply that has text, even after an interrupted turn.
- The quant list starts on the recommended quant, not the smallest one.
- "Completed in" covers the whole task, including automatic continuations.
- A todo-list project no longer trips the unfinished-work check: TODO and
  FIXME count only in capitals, and other phrases only inside comments.
- Compaction summaries no longer show the template's wrapper tags.
- /status shows the loaded model and whether a language server is running.
- /stats carries the localcode name.
- A reported localcode issue is filed in the localcode repository, not the
  project you are working in.

## 0.5.31 — 2026-10-17

### Changed

- The interface is rebuilt on upstream OpenCode v2. Every LocalCode change to
  the interface carries over: the model picker, local-only operation, voice,
  /thinking, /vision, project context, the todo checklist and code
  intelligence (/lsp, diagnostics after edits, the status panel).
- Upstream v2 stopped asking before the agent touches files outside the
  project. LocalCode still asks, including for shell commands that name
  outside paths, and still asks when the same tool call repeats in a loop.

## 0.5.30 — 2026-10-17

### Changed

- The bundled inference server is rebuilt on upstream llama.cpp 62df181 with
  the TurboQuant, Kolibri, DiffusionGemma and DFlash patches carried forward.
- The interface is rebuilt on the latest upstream OpenCode before its v2
  rewrite. Daily upstream checks track that commit until the v2 port lands.

## 0.5.29 — 2026-10-14

### Fixed

- Reap the owned model when the supervisor is forcibly killed. Stop the model before draining API connections, and prevent a background load from spawning a replacement during shutdown.
- Avoid a startup npm SDK install in numeric release builds. Report sandbox integration tests separately; required CI refuses capability skips. Live speech model tests are opt-in, with a CPU option for environments without GPU inference.
- Server Stop offers an explicit confirmation when a request is active or activity cannot be checked. Notifications stay above dialogs on every screen.
- Minimal startup context excludes automatic project listings, project instructions
  and skill catalogs. Removed overlapping workflow instructions and schema noise.
  `--context full` restores complete context explicitly.
- Older tool results, arguments and reasoning are shortened in requests while
  the complete saved conversation remains intact. Current-turn tool data stays complete.
- Model switches offer a fresh chat or explicit continuation. Reselecting a live
  model reports "Model already loaded" without a restart or download.
- Existing GGUFs in nested model folders, Hugging Face caches and LM Studio are
  recognized and selectable offline. Full model paths and catalog aliases work at launch.
- Loopback API requests bypass network proxies. Shutdown waits for model cleanup
  before force-killing the supervisor. Failed model selections release their lock.
- The picker returns local/cached quant choices immediately instead of timing out
  behind Hugging Face listings. Failed new loads release their process, and model
  switches check for active requests from other clients before stopping a server.
- Upgraded interfaces refuse to attach to outdated supervisors. Fresh-chat model
  switches preserve unsent text, and stopped models are labeled as selected rather
  than loaded.
- Minimal mode does not replay old conversation warmup captures. Captures are
  bound to their context profile. `doctor` reports model processes and service state
  without exposing API keys or conversation contents.

## 0.5.28 — 2026-10-13

### Fixed

- Unsupported asymmetric Metal cache settings are rejected before launch with
  instructions for supported formats, rather than reaching a backend assertion.
  Matching standard caches and the supported q8/TurboQuant combinations remain
  available.

## 0.5.27 — 2026-10-13

### Fixed

- RAM-aware context sizing includes TurboQuant block storage, padded heads,
  adaptive q8 boundary layers, and separate key/value head widths.
- Launch validation budgets all loaded weight files and independent draft KV
  caches. Gemma assistant KV sharing and built-in MTP head caches are handled
  separately. A model is refused when even the minimum context cannot fit.

### Tests

- Compile the backend's cache structs to verify Python storage estimates.
- Cover padded TurboQuant heads, boundary layers and explicit draft context
  allocations in the memory guards.

## 0.5.26 — 2026-10-13

### Fixed

- Metal flash-attention kernel selection now accounts for both cache types.
  Mixed q8/TurboQuant caches use their available baseline vector kernels;
  the key-only tuner could request an uncompiled variant after a long prompt
  and then crash with SIGSEGV. Pipeline queries also check for a missing
  pipeline before accessing it.
- The upstream build script resolves its scratch directory to a physical path,
  avoiding a CMake archive failure caused by macOS's /tmp symlink.

### Tests

- The live model gate includes q8 and TurboQuant 2/3/4 with tensor acceleration
  enabled and disabled, checking a first harness greeting plus long prefill
  followed by decoding.
- Compiled selector tests cover 14,400 supported cache/shape/GPU-family cases
  and verify that selected baseline kernels exist in the shader sources.

## 0.5.25 — 2026-10-12

### Fixed

- Version bumps merged into main automatically publish the package and its
  GitHub release. Manual publishes also create or update the matching release,
  including its tag, changelog notes and package files. Release validation
  rejects version mismatches and tags that point to another commit.

- Computed context sizes always respect the machine’s RAM-tier ceiling,
  including stale balanced presets. Final launcher validation reduces saved
  tuning or environment overrides that exceed the machine or model limit.
- Unexpected model-server exits report the exit code or signal instead of
  retaining a ready state. The interface explains the crash and stops retries
  against the dead process; intentional stops remain distinct.

### Changed

- Cold context preparation shows a brief explanation above the input. Cached
  turns and later reads skip it; the note disappears when generation starts.
- Simplified model information to one row per model, with Hugging Face download
  size ranges. Hardware speed and context measurements are marked as unmeasured
  rather than inferred from RAM alone.

## 0.5.24 — 2026-10-12

### Fixed

- Markdown quotes use a continuous colored background strip for their left
  border, filling font-height gaps and empty rows. Text spacing stays the same
  while streaming and resizing.
- Removed the colored side accents from the input box and sent messages.
- Sent messages use a lighter gray background in dark mode, matching the
  supplied Codex reference. The input background and text alignment are preserved.

## 0.5.23 — 2026-10-12

### Fixed

- Local sessions derive their initial title from the first user message instead
  of sending a separate inference request through the model server. This avoids
  the extra title prefill during startup. Existing session titles are preserved.
- Prompt progress distinguishes model warm-up from the current request. Token
  counts are labeled per request, and stale polls cannot overwrite newer state.

## 0.5.22 — 2026-10-12

### Fixed

- Dictated text no longer comes back after it was sent. Releasing Space
  starts a short wait for the last words; a message sent in that wait cleared
  the prompt, and the transcript was then written back into it, ready to be
  sent a second time. Dictation now writes only while the prompt still holds
  what it last wrote.
- Pressing Enter while dictating, or in that wait, sends the message once,
  when the complete transcript has arrived, instead of whatever part was on
  screen.

## 0.5.21 — 2026-10-12

### Fixed

- A turn made only of web searches could loop forever. The guards that stop
  a repeated call were switched on by the first file or shell tool call, so a
  research question never switched them on: one session ran the same search
  162 times. They now start with any tool call. The same query returning the
  same result three times gets a nudge, and five times stops the turn.

## 0.5.20 — 2026-10-12

### Fixed

- `/server`, `/mode` and `/decide` were missing from the slash menu and did
  nothing when typed. The interface lists only commands in its palette
  namespace, and the plugin registered them without it.

### Removed

- The `LOCALCODE_VOICE_LIVE` switch added in 0.5.19. Dictation is live; there is
  nothing to configure.
- Environment-variable settings as a user feature. The docs no longer list
  any: people use the interface. `LOCALCODE_MIC` and the `LOCALCODE_ENABLE_EXA`
  and `LOCALCODE_ENABLE_PARALLEL` pass-through are removed; voice uses the
  default microphone and web search is the keyless one.

## 0.5.19 — 2026-10-11

### Added

- Dictation is live. Hold Space and the words appear in the prompt as you
  say them; release to finish. Before, nothing appeared until release, and
  the speech model was loaded from disk on every use.
- It gives way to the coding model: nothing is transcribed while the model is
  reading or generating, only the phrase still being spoken is transcribed
  again (about once a second), and silence is never transcribed.

### Fixed

- `LOCALCODE_ENABLE_EXA` and `LOCALCODE_ENABLE_PARALLEL`, the documented
  switches for paid web search, did nothing: the interface only read the
  upstream names. The launcher now passes them through.

## 0.5.18 — 2026-10-11

### Fixed

- A miscopied project path no longer ends the turn. When a model drops or
  changes a character in the project's own absolute path, or invents a root
  such as `/home/user/project`, the file tool used to be refused as a path
  outside the project. The path is now corrected when the rest of it names
  something in the project, and otherwise the model is told the project root
  and retries with a relative path. Real locations outside the project are
  untouched. North Mini Code went from 6 of 16 to 16 of 16 on the regression
  tasks with this and readable eval workspaces.

### Changed

- Bundled llama.cpp updated to upstream 5c8854f, with the fork's patches
  replayed and the server rebuilt.

- The task evals run on Inspect AI itself. `pip install -e evals`, then
  `inspect eval localcode_evals/regression --model localcode/<model>` and
  `inspect view`. The hand-written runner, HTML dashboard, log exporter, tier
  matrix and sweep scripts are gone; epochs, `eval-set`, task arguments
  (`ram_gb`, `env`) and the Inspect viewer replace them. `gate.py` and
  `nightly.sh` read Inspect logs. Not part of the `localcode` package.
- Harness-Bench 3.0 runs through the same solver, locally and without
  Docker: `inspect eval localcode_evals/harnessbench`. Grading is the
  benchmark's own outcome cases and aggregator. Its data is read from
  `evals/data/` and never downloaded. Aider Polyglot, LiveCodeBench and
  SWE-bench are not included: they mostly rank the model, not the harness.
- Eval workspaces have readable paths (`/tmp/localcode-evals/<sample>-<n>`)
  instead of the system temp directory, whose random name small models
  miscopied into file paths, ending the turn on a refused read.
- Removed dead files: the `tests/e2e` harness (it imported modules that no
  longer exist), the unused `tests/protocol_fixtures`, and unreferenced demo
  images.
- Seven multi-check coding tasks from the older hand-written suite join the
  tracking set, each with a proven oracle: extend-without-breaking, todo-cli,
  expr-eval, bank-ledger, fix-failing-suite, csv-report, inventory-app.

## 0.5.17 — 2026-10-11

### Changed

- `localcode --resume SESSION_ID` is the only way to resume a session. The
  `-s` and `--session` spellings are gone, and the hint printed when a
  session ends, the help dialog and the home tips all say `--resume`.

## 0.5.16 — 2026-10-11

### Added

- `/server` shows recent prompt and generation speeds, estimated prompt reuse,
  context budget, and warnings for competing llama-server processes.
- Direct streaming latency probe and content-free first-text timing in the
  headless task harness; speed comparisons separate each model.
- One bounded continuation when the provider actually reports an output limit.

### Changed

- Old-tool-output pruning scales to local context budgets. Smaller tool previews
  retain the full output on disk; summaries preserve constraints and pending work.
- Unverified edits receive one targeted check prompt through normal tool permissions.
- Stored model tuning applies only on matching chip/RAM hardware and ignores
  invalid profiles. Existing RAM/context policies and inference defaults remain.

These changes add controls and measurements; they do not establish a universal
speedup or instant model switching. See `docs/performance-validation.md` for
measurement instructions and rollback switches.

## 0.5.15 — 2026-10-11

### Changed

- **Bundled llama.cpp moved to upstream master of 2026-10-11** (124 commits
  past v0.6.0). The fork's seven patches replay unchanged except for the
  DiffusionGemma thought-channel strip, which upstream's chat API refactor
  moved into the chat session constructor; behaviour is identical, streamed
  and not. Every model in the catalog passed the shipping gate on the new
  server, images included, and drafter decode speed is unchanged or slightly
  faster.

## 0.5.14 — 2026-10-11

### Fixed

- **Images with a DFlash drafter no longer fail.** Qwen 3.6 35B-A3B answered
  HTTP 500 to every image request since its drafter shipped in 0.5.8: the
  bundled llama-server left a hole in the draft cache after an image
  (upstream llama.cpp #27408). The bundled server now carries the upstream
  zero-fill fix (PR #30220, patch 0007); output is unchanged and only draft
  acceptance right after an image drops.

### Added

- The shipping model gate sends an image to every model that pairs a vision
  projector and requires the answer to name its colour. This is the check that
  found the failure above.
- `LOCALCODE_RAM_GB` overrides the memory probe for the evals, so the picker
  and runtime can be exercised as a 16 GB or 24 GB machine (`evals/matrix.py`).

## 0.5.13 — 2026-10-11

### Fixed

- Restore `/server`, `/mode` and `/decide` in the slash menu using the current
  runtime command-registration API.
- Preserve prompt warm-up captures across UI updates when the model file has
  not changed; invalidate them when the model changes.

### Added

- Prompt-cache status in `/server`: cold, warming or warm. First-use models
  still need to process their context; this release does not promise instant
  model switching or improved generation speed.

## 0.5.12 — 2026-10-11

### Added

- Underdog Saluki 27B 1.0 in the model picker: pinned 7.9 GB IQ2-mix
  weights, Qwen reasoning controls and optional vision. Opt-in while LocalCode
  coding quality remains unmeasured.
- **`localcode mcp add | list | auth | logout | debug`.** The runtime's own MCP
  commands are now reachable from the `localcode` command with this install's
  config and trust environment, so adding a server is an interactive prompt,
  not a JSON edit. `add` explains that a project-scoped server loads only with
  `--trust-project`, and `list` names project servers it is hiding without it.
  The MCP guide is rewritten around these commands and shows how to put a
  mail or calendar server's tools behind a permission prompt.

### Changed

- Model downloads use parallel HTTP ranges with verified chunk checkpoints.
  Cancelled and interrupted transfers keep completed chunks for the next attempt;
  servers without range support fall back to a full transfer.
- Download progress includes transfer speed.

## 0.5.11 — 2026-10-10

### Added

- Start and stop the shared model server from `/server`, keeping chat history
  open and remembering the selected model. Active inference blocks stopping;
  loading failures are visible and can be retried.

### Changed

- Coding-task evaluation results now record tool-call validity per trial.

## 0.5.10 — 2026-10-10

### Added

- Local coding-task evaluations and no-model runtime checks, with paired
  experiments for context size, drafting, batch size, reasoning and KV cache.
  Results include task correctness, token usage, tool calls, server timings and
  sampled memory. Results and raw traces stay local and gitignored.
- An optional compaction checklist to preserve constraints and unfinished work.
  It remains off by default until real-model evaluations establish its benefit.

### Fixed

- Evaluation runs reject missing or duplicate trials, enforce timeouts and
  runtime failures, isolate session data, and stop their own child processes.
  Nightly evaluations propagate runner failures instead of comparing stale runs.

### Changed

- **Smaller tool schemas on every new session.** The first request of a
  session carried about 12.6k characters of tool definitions (roughly 3,300
  tokens, most of the request). The bash description was 4.7k characters of
  upstream text about quoting and directory checks; it is now a 750-character
  statement of what the model needs (the pre-approved temp directory, the
  default timeout, the truncation limits, when to use the other tools, the
  git rules). The runtime no longer sends a meta-schema line or sentinel
  integer bounds in each schema, websearch no longer exposes provider tuning
  knobs, and glob's path hint is one line. Tool definitions are 7.1k
  characters now, about 1,360 tokens less per session.

### Fixed

- **Publish verification waits for PyPI.** The post-publish install check ran
  seconds after upload, before the index served the new version, and failed on
  0.5.9. It now polls the simple index and JSON API for the exact release for
  up to ten minutes first.
- **Replaced drafters are removed.** When a release swaps a model's drafter
  (0.5.9 moved Muse Glimmer to DFlash 2), the supervisor now deletes the file
  the previous release downloaded on the user's behalf, at startup and after
  the new one arrives. Only names in the catalog's retired list are touched,
  never a model or anything the user picked.

## 0.5.9 — 2026-10-09

### Changed

- **Muse Glimmer 30B drafts with DFlash 2.** The drafter is now the DFlash 2
  block drafter published by the DFlash authors (1.6 GB, Q4_K_M) instead of
  the first-generation DFlash. Measured on the same Q4_K_XL Muse, greedy,
  600 tokens: 74% of drafted tokens accepted versus 60%, decode about 12%
  faster, identical output, image requests unaffected. Qwen 3.8 27B was
  measured with the DFlash 2 drafter as well and stays on the MTP head inside
  its GGUF: acceptance rose from 83% to 91% but decode speed was identical,
  so the extra 1.1 GB buys nothing.

### Added

- Offline `localcode doctor` diagnostics for version, executable, architecture,
  RAM and network configuration presence, without printing proxy credentials.
- Built-wheel pip/uv installation and upgrade gates, full Python suite coverage,
  macOS 26/Python 3.14 CI rows, and post-publication PyPI install verification.
- Local-only physical hardware verification for model switching, long prompts,
  crash recovery, peak process memory and system swap growth.

### Fixed

- Report Intel, Rosetta, old macOS and corporate proxy/certificate failures with
  recovery instructions. Reject clearly oversized model loads before stopping
  the current model server.

## 0.5.8 — 2026-10-09

### Performance

- Vendor-trained speculative drafters ship with the model. Gemma 4 12B and
  26B-A4B (Google's MTP heads, 0.5 GB), Qwen 3.6 35B-A3B and Muse Glimmer 30B
  (DFlash block drafters, 0.4 and 1.5 GB) are downloaded with the model, pinned
  by exact size and sha256 like the model, counted in the size the picker shows,
  and loaded with `--model-draft`. Qwen 3.8 27B uses the head inside its GGUF.
  Every drafted token is verified by the model, so the answer is the model's
  own. Measured decode on Apple Silicon: Gemma 12B 55 → 120-139 tok/s, Qwen 3.6
  129 → 224, Muse 30 → 45, Qwen 3.8 24 → 47. `llama_cpp_mtp_draft = 0` turns
  it off. Only drafters trained for the exact model are used, never a generic
  small model.

### Fixed

- The opt-in speculative path emitted the removed `--draft-max` flag, so any
  `llama_cpp_spec_type` or `llama_cpp_draft_model` setting failed to start the
  server. It now emits `--spec-draft-n-max`.

## 0.5.7 — 2026-10-09

### Added

- A clickable model-server status dot in the session footer and `/server` for
  connection details, explicit API-key copying, and a curl example.
- Change the live API port through `/server` or `localcode api --port NUMBER`.
  LocalCode windows keep their stable inference connection; existing external
  streams drain on the old listener. Invalid/busy ports and persistence failures
  preserve the current endpoint. `auto` restores automatic port selection.

### Fixed

- Server status detects an exited or unresponsive model process instead of
  continuing to report the last successful load as ready.

## 0.5.6 — 2026-10-09

### Performance

- The system prompt no longer changes mid-session. The UI used to add the
  workspace rules, instructions and skills on the first tool call, which
  invalidated the server's KV cache from that point and re-read the whole
  prompt (12k to 22k tokens, 15 to 20 s on a 27B model) on that step and again
  on the next turn. Local models now get the same constant prompt as every
  other provider; a tool turn reads under 60 new tokens.
- Claude Code's skill directories (`~/.claude/skills`, `<project>/.claude/skills`)
  are no longer listed in the system prompt by default. They are written for
  Claude, and one install put 63 of them (~12k tokens) in front of a 12B model
  on every session. `OPENCODE_DISABLE_CLAUDE_CODE_SKILLS=0` opts back in.
  Local skills (`.localcode-agent/skills`, `~/.agents/skills`, `skills.paths`)
  are unaffected. The scan of those external directories is also one level
  deep now, like Claude Code's own, so a package that keeps copies of each
  skill for other agents no longer loads every copy.
- Duplicate skill names resolve to the same file on every launch (by path);
  previously the winner was random, so the warm-up prefix never matched.

### Changed

- Bundled llama.cpp bumped to upstream v0.6.0 (`d812350`, 2026-10-05) with the
  six fork patches replayed. Brings the few-row Metal MMA mat-mul and the Metal
  tensor-API flash-attention kernel. All 13 catalog model configurations pass the
  live load + generate + tool-call gate on the new binary.

## 0.5.5 — 2026-10-08

### Security

- Project configuration is disabled by default on both fresh and attached
  launches. Repository plugins could otherwise execute code during startup,
  before tool permissions apply. `--trust-project` explicitly enables a
  reviewed project's configuration, plugins and MCP startup commands.
  Global user configuration and LocalCode's packaged plugins remain available.
- The launcher's branded and upstream configuration flags are both assigned
  explicitly so an inherited alias cannot reopen project code loading.

## 0.5.4 — 2026-10-08

### Added

- Choose **Chat** or **Decisions** with `/mode`. `/decide` opens the decision
  screen directly; `localcode --mode decisions` starts there. OpenJev returns
  typed choices, yes/no probabilities and ordered scores through System One,
  without running coding tools. Returning to Chat preserves the active session.
- `localcode decide` evaluates a question about text, a UTF-8 file or an image
  using the running OpenJev model and prints JSON. Requests and responses are
  validated; unsupported models and model switches produce explicit errors.
- The local model promotion gate verifies the authenticated decision bridge
  for all three answer types, in addition to raw model inference.

### Changed

- The README uses the dark SVG lockup and the single-line tagline,
  “Agentic coding. Local models. On your Mac.”
- Unused JPEG/PDF logo exports are preserved locally and ignored by Git.
- The obsolete classic-runtime dependency lockfile is preserved locally and
  ignored; package installation and release gates use `pyproject.toml`.

### Security

- Updated the documentation builder's Astro and Sharp dependencies beyond the
  affected versions in the AVIF image processing advisory GHSA-26w7-cxv4-gfx2.
  The published documentation remains a static site.

## 0.5.3 — 2026-10-08

### Added

- **OpenJev 27B, a decision model.** It appears in the model list as `openjev`
  with Q4, Q8 and BF16 quants and is never picked automatically. It is not a
  coding model: it answers typed questions about a text, a web page or a
  screenshot with a choice, a yes/no probability or a score, through the
  bundled server's `/v1/systemone` endpoint. `localcode api` prints the
  endpoint and key. The weights are CC BY-NC 4.0, non-commercial use only.

### Fixed

- **OpenJev no longer fails on a second system message.** The plugin keeps all
  instructions, in order, in one leading system message. Verified through the
  shipping runtime against the model's strict template.
- **DiffusionGemma's post-tool answer remains visible.** Automatic reasoning
  extraction sometimes placed the whole answer in a hidden channel. The launcher
  keeps its generated text in the content channel; it may include thought markers
  because this experimental model has no reliable reasoning-off switch.
- Server diagnostic logs redact the session API key.
- The tracked local inference gate uses the shipping launcher and authenticated
  API, validates tool arguments and tool-result responses, and checks System One
  and the bundled runtime. Required models cannot silently skip a promotion.

- **DiffusionGemma returned empty or cut-off replies.** The launcher passed the
  reasoning-off switch to a model that has none, which ends generation at the
  first position. Short answers came back empty and long ones lost their first
  words. The launcher now sends that switch only to models that have it.
- **`turbo2` as the key cache type** now runs with `q8_0` keys. Two-bit keys
  are a precision limit of the format, measured the same on CPU and Metal, not
  a kernel bug; `turbo2` stays available for values.

### Changed

- Daily llama.cpp and OpenCode candidate workflows build with read-only
  credentials, then propose updates in a separate job. OpenCode candidates must
  include current upstream dev. Runtime promotion checks require a local gate
  on the exact candidate commit; no self-hosted Mac runner is used.

- `ruff check src tests` now checks exactly what CI enforces, and
  `pip install -e ".[dev]"` installs the tools the pre-PR checks need.

## 0.5.2 — 2026-10-04

### Added

- **Local API discovery.** `localcode api` reports the running model's local
  OpenAI compatible endpoint; `--json` gives other tools connection metadata.
  The session key is hidden unless `--show-key` is explicitly requested.

- **Kolibri 1 (Aleph Alpha), experimental.** The open-weight English/German model
  released 2026-10-03: 78B parameters in total, about 3.5B active per token. It
  appears in the model list as `kolibri` and is never picked automatically. The
  download is 47.5 GB and needs 64 GB of unified memory at minimum. Its
  architecture is not in upstream llama.cpp yet, so the bundled server carries a
  community patch for it, and the file is a community quant pinned to an exact
  revision and digest. Checked on the bundled server: load, generation, tool
  calls, reasoning on and off, and exact recall from a 60,000-token prompt.
  Coding quality has not been benchmarked.

### Changed

- **The bundled interface is updated to OpenCode dev `907b3bc`**, with the
  LocalCode fork changes preserved. Builds use the frozen dependency lockfile.
- **Permissions documentation matches the shipped defaults.** Commands and edits
  inside the project run without prompts; the docs explain what does ask and
  how to require approval for edits and commands.
- `[DIR]` is the public project-directory form; the redundant `--cwd` / `-c`
  flags and public `--continue` flag have been removed.

- **The bundled model server moves to llama.cpp as of 2026-10-03** (from
  2026-08-22). Every catalogue model was re-verified on the new binary.

### Fixed

- **Resume by session ID.** `localcode --resume SESSION_ID` (also `-s` or
  `--session`) resumes from the session's saved project directory. Use
  `localcode --resume last` to resume the latest session.
- **Muse Glimmer reasoning metadata.** Its always-on reasoning policy now
  resolves correctly instead of raising `ValueError`.

- **Model launch flag removed upstream.** llama.cpp replaced `--mmap` with
  `--load-mode mmap`; the old spelling is now a hard error, so the launcher uses
  the new one. A test now asks the bundled server whether it accepts every flag
  the launcher emits, so a renamed flag fails in tests instead of at launch.

### Known limitations

- `turbo2` as the K cache type remains broken; use the default cache settings.
- Kolibri is experimental and its coding quality has not been benchmarked.
- The local model gate still uses a shorter launch command; the emitted-flags
  regression test and local launcher verification cover the flag change in this
  release. CUDA TurboQuant and the removed rotated Metal weight fast path remain
  outside the tested shipping configuration.

## 0.5.1 — 2026-10-03

### Security

- **The model service's control API requires a per-session token.** It listens on
  loopback only, but a web page in your browser can send requests to a localhost
  port. Every request, reads included, now needs a random token the launcher
  generates and hands to the interface. Requests carrying an `Origin` header, a
  `Host` other than this listener, or (for changes) a non-JSON content type are
  refused. This closes cross-site and DNS-rebinding access to model selection,
  downloads, the models folder and voice recording.
- **The model server requires a per-session key.** llama-server is started with
  `--api-key`; before, any site could use the loaded model and read its slots.
- **Model selection accepts only files the catalogue lists.** A filename must be a
  plain `.gguf` name with no separators or dot segments, and must appear in the
  group's listing (or already be installed). It was used in a filesystem path and a
  download URL unchecked.
- **The project's build or test command is no longer run automatically.** After a
  change the plugin ran `npm run build` or the project's pytest outside the
  permission system, which executes code from the opened repository. It is now off;
  `LOCALCODE_AUTO_CHECK=1` restores it. The model still runs checks itself.
- The run directory is owner-only (`0700`); it holds the session secrets, the
  server log and warm-up token files.

## 0.5.0 — 2026-10-03

### Removed

- **The previous interface is gone.** `--classic`, `LOCALCODE_FRONTEND=classic`,
  `--resume`, `--preview-screen`, `localcode run` and `localcode unstick` no longer
  exist; `localcode [DIR]` is the one command. The old Python agent loop, its tools,
  its terminal UI and their tests (about 38,000 lines) are deleted, and with them the
  Textual, tree-sitter, jedi, scikit-learn, mcp, prompt_toolkit and ddgs dependencies.
  Headless runs use `localcode-ui run`, which the eval suite already drives.
- **Unsupported platforms get a plain refusal.** On anything but an Apple silicon Mac
  the launcher now says so and exits 1. The previous interface never worked there
  either: its wheel installed anywhere but bundled an Apple silicon model server.

## 0.4.10 — 2026-09-30

### Fixed

- **Model picker labels.** A quant that does not fit in memory showed
  `undefined too_big`; it now shows `✗ too big` and cannot be selected, as intended.
  The top level of the picker is one `Models` list instead of `Models` and
  `Available to download`: each row already says `Loaded`, `N on disk` or `Download`.

## 0.4.9 — 2026-09-27

### Changed

- **Sessions compact at the point where this Mac stays fast, not at the edge of the
  context window.** The server is loaded with the largest context that fits in
  memory, and the runtime used to fill almost all of it before compacting; on the
  same machine a model's decode speed halves and its prompt processing drops four to
  six times between a 16k and a 64k prompt, so late in a long session every step
  crawled and any cache miss took minutes. The supervisor now measures prompt-
  processing and decode speed from the server's own timings as the session runs
  and sets the compaction point where a full re-read still finishes within a minute
  and decode keeps at least half its short-prompt speed. Nothing is a fixed token
  count: the budget is relative to the context the server actually loaded, per
  model, per machine, and it is recomputed as measurements arrive.
- **The runtime's idea of the context window is the server's.** The supervisor reads
  the per-slot context from the server after it loads (with parallel slots the
  window is split between them), and the launcher no longer falls back to a fixed
  32768. This is the class of failure behind "request exceeds the available context
  size" in earlier 0.4 builds.

## 0.4.8 — 2026-09-27

### Fixed

- **No more "Interrupted" on research and investigation tasks.** The loop breaker
  measured progress only by edits, passing checks and completed plan items, so a turn
  that was legitimately reading, fetching and trying new commands without editing
  anything was stopped after 14 rounds as "no progress". A turn that has delivered
  nothing yet now counts a round with a never-seen tool call as progress; only
  repeating the same calls stalls it. And when the breaker does stop a task it no
  longer aborts the session, which killed whatever command was running and showed a
  bare "Interrupted": it refuses further tool calls with the reason, so the model
  writes up what it has and the turn ends normally. Abort remains only as a last
  resort if the model ignores three refusals.

### Changed

- **About a quarter fewer tool calls per task.** On the regression evals (16 tasks,
  Qwen3.8 27B) the agent now takes a median of 4 steps where it took 7, with the same
  pass rate. Three causes: it no longer lists directories or globs to orient itself,
  because the session's first turn carries a snapshot of the workspace and later turns
  report files changed outside the session; it runs the project check once after an
  edit instead of before and after; and it updates its plan once per step instead of
  around every edit. The plan itself is unchanged and still gates completion.
- When a gate sends the model back to open items or placeholders, the UI now says so
  ("Continuing: 2 todos open") instead of pausing silently.

## 0.4.7 — 2026-09-26

### Fixed

- **No more "Interrupted" seconds after being asked to fix something.** The
  loop breaker that stops a session making no progress kept counting from an
  earlier nudge, so when a gate sent the model back to replace a placeholder or
  finish a todo, the breaker could stop it 9 seconds later while it was reading
  the file it had just been told to fix. A gate's instruction now restarts the
  budget. When the breaker does stop a session it says so, with the round count
  and the files changed, instead of a bare "Interrupted".

## 0.4.6 — 2026-09-26

### Fixed

- **0.4.5 could fail a turn once a plan had open items.** The open-todo list
  that 0.4.5 moved onto the user turn was added without a part identity, so the
  runtime refused to save the message ("invalid user part before save") and the
  continuation nudge failed. Parts a plugin appends now get their id and
  session/message identity before the save. Upgrade from 0.4.5.

## 0.4.5 — 2026-09-26

### Fixed

- **Every turn after the first is much faster.** llama-server reuses its cache
  only for an identical prompt prefix, and the system prompt was changing
  between steps: the workspace block was added after the first tool call of a
  turn and dropped again on the next, the planning rule followed the same
  switch, and the open-todo list was rewritten into the system prompt on every
  update. Each change made the server re-read the whole conversation, twice
  per turn (15-23 s at 30k tokens). The system prompt is now constant
  for a session, and todos travel with the user turn. Measured on Qwen3.8 27B:
  requests after the first tool call re-read 23-310 tokens (0.3-0.8 s)
  instead of 6-7k (10-15 s).
- Title generation and other short side requests no longer land on the
  conversation's server slot when the server has several.
- The code-intelligence panel said "Starts automatically for your project's
  language", which was never true: localcode does not download language
  servers on its own. It now says "Not running · /lsp to set up".

## 0.4.4 — 2026-09-26

### Fixed

- **The first screen is the prompt, not the model picker.** On a fresh install
  the picker opened over the welcome screen before you had typed anything. It
  now opens when you send a message with no model loaded, and on `/models`.
- **Sessions know which model they run.** A session opened through the picker
  told the model it was `localcode/__pending__` (the launcher's placeholder
  for "no model yet"), so "what model are you?" got that back. A picked model
  now carries its alias on the wire, and the runtime substitutes the loaded
  model's name into the system prompt.
- 0.4.3 never reached PyPI: its release gate caught a second version string
  left at 0.4.2. This release carries the 0.4.3 changes below.

## 0.4.3 — 2026-09-26

### Changed

- **The first answer of a session starts sooner.** When a model loads, the
  server now pre-reads the part of the first request that never changes (the
  system prompt and tool schemas, 3-5k tokens) before you have typed anything.
  The runtime learns that prefix from the first turn you run with a model
  (it keeps the token ids only, a few KB per model, under the run dir) and
  replays it on every later load. Measured on Apple silicon: the first request's
  prompt reading drops from 2.7 s to 0.5 s on Gemma 4 12B and from 6.3 s to
  under 0.1 s on Qwen3.8 27B; on a 16 GB Mac that is most of the wait before
  the first token. Turns after the first were already cached. Off switch:
  `LOCALCODE_PROMPT_WARMUP=0`. The environment block carries today's date, so
  the first load of a day still reads the tail after it once.

## 0.4.2 — 2026-09-23

### Changed

- **A second terminal attaches instead of being refused.** Running `localcode`
  while a session is open in another window now opens another window on the
  same model server (one llama-server per machine, any number of windows),
  the way other terminal agents behave. Closing the second window leaves the
  first session's server running. The old message ("already running, use its
  /models menu") is gone.
- **Half the tokens before the first answer.** Tool descriptions sent to the
  model are rewritten for local models: 15,000 characters down to 7,000 with
  the same rules (absolute paths, read before edit, unique match). The first
  request of a session drops from about 5,000 tokens to about 3,000, which is
  the difference between 12 s and 7 s to the first token on a 16 GB M1.
- **Tool schemas are compacted for local models the way Codex does it.** Any
  tool schema over 2 KB (typically an MCP server's) loses nested parameter
  descriptions, then definitions, then depth beyond three levels, then
  anyOf/oneOf, stopping as soon as it fits. Built-in tools are small and keep
  their descriptions.

## 0.4.1 — 2026-09-22

### Changed

- The model picker is titled "Select a model" (was "localcode models").

### Fixed

- **A dead model service no longer leaves the picker stuck on "loading…" with
  Esc doing nothing.** If the supervisor process that owns llama-server dies
  (killed, crashed), the launcher now ends the session with "the model service
  stopped unexpectedly, run localcode again" instead of leaving a zombie UI.
  Inside the UI the control calls time out after 5 s, the status line reads
  "Model service not running", and the picker shows an error you can dismiss.
- **Running `localcode` in your home directory no longer stalls for minutes
  before the first answer.** The runtime's undo/diff snapshots shadow-index the
  working directory with git before the first message; on a home directory
  that indexed everything you own (146 s measured). Snapshots are now skipped
  for the home directory and the first index has a 15 s budget anywhere else;
  past it, undo/diff are off for that directory and the session answers
  normally.

## 0.4.0 — 2026-09-22

The stable release of the new default interface. It is 0.4.0a2 plus a
version-stamped runtime binary; the two pre-release entries below describe
everything that changed since 0.3.71. Verified by installing each pre-release
from PyPI into a sandbox with an empty home directory and driving the picker,
a model load, a turn, a file-writing task, model switching, the vision and
language-server dialogs, web search, the headless `run` mode, and the
previous interface.

## 0.4.0a2 — 2026-09-22

### Fixed

- **A fresh install ran the model server on the CPU and then failed to load
  any model.** The config default for `llama_cpp_gpu_layers` was 0 (CPU mode),
  which also switched flash attention off, and the quantized KV cache refuses
  to start without it. The previous interface's setup screen used to write
  999 into config.toml before the first server start, so the bug only
  surfaced with the new default interface on a machine with no config. The
  default is now 999 (every layer on Metal). Found by installing 0.4.0a1 into
  a sandbox with an empty home directory.
- `LOCALCODE_MODEL_DIR` (the documented override) is honoured by the new
  launcher and supervisor; `LOCALCODE_MODELS_DIR` still works.

## 0.4.0a1 — 2026-09-21

### Changed

- **A new default interface.** `localcode` now opens the localcode agent
  runtime: a fork of opencode, branded, with every cloud feature removed and
  the same model → quant picker localcode has always had (`/models`). It won
  our head-to-head harness benchmark against the previous interface and the
  other candidates, with no timeouts. The previous interface is still there:
  `localcode --classic` (or `LOCALCODE_FRONTEND=classic`), and it remains
  the fallback on installs without the UI binary.
- **The wheel is now tagged for its platform.** `localcode` ships two
  Apple-Silicon binaries (`llama-server` and the UI runtime), so the wheel is
  `macosx_13_0_arm64` instead of claiming to be pure Python for any machine.
  pip refuses it on Intel Macs and Linux instead of failing at first run.
- **Both binaries run on macOS 13 and newer.** 0.3.71 shipped a `llama-server`
  built without a deployment target, which required macOS 26 and failed with a
  dyld error on every older Mac. The build now pins macOS 13, the test suite
  fails (rather than skips) if that ceiling is ever exceeded, and CI runs on
  macOS 14 and 15 runners.
- **Nothing is written into your project.** The runtime's session config and
  the discipline plugin are loaded from the package and a per-user run
  directory (`~/.local/share/localcode-agent/run`); the launcher no longer
  drops `localcode.json` or `.localcode-agent/plugins` into the working
  directory. (The runtime keeps its own per-project state in
  `.localcode-agent/`, like before.)
- **Language servers are installed only when you ask.** `/lsp` lists what is
  available and installs on confirmation; nothing downloads on its own.

### Added

- `localcode --version`, `localcode --classic`.
- `scripts/build_ui_binary.sh` rebuilds the UI runtime from the pinned fork
  commit (`src/localcode/ui/FORK_COMMIT`) in a neutral directory; the test
  suite checks the shipped binaries for architecture, self-containment, the
  macOS ceiling, embedded developer paths, and a version that matches the
  package.
- `scripts/ui_journeys.sh`: the four critical user journeys (respond, TDD,
  build a CLI, refuse to delete outside the workspace) against a real model.
- bun tests for the discipline plugin, the supervisor, and the port guard
  live in `tests/ui/` and run in CI.

### Removed

- The `opencode-agent/` development harness; everything it did is now inside
  the package (`src/localcode/ui/`).

## 0.3.64 – 0.3.71 — 2026-08-24 to 2026-08-25

Small releases on the way to the docs site launch, listed together.

### Added

- Qwen 3.8 27B Q8 (31.5 GB) in the catalog for high-memory Macs.
- `/voice` works out of the box on macOS: whisper, the microphone recorder and
  piper are bundled.
- MCP servers can be added from inside the app (`/mcp`, URL first); `/mcp` is
  a plain inline list like `/skills`.
- The shell prefix is discoverable: the composer shows a `! for shell` hint.

### Changed

- The status line uses a smooth gradient shimmer; collapsed reasoning blocks
  name the ctrl+o toggle.
- `/vision` errors list every vision-capable model.
- The docs site moved to Astro + Starlight (Node 22); the home page lists real
  Mac memory configurations (16 to 128 GB).


## 0.3.63 — 2026-08-24

### Removed

- **The dead Google/Brave/SerpAPI web-search config keys.** `web_search`
  searches DuckDuckGo; `google_api_key`, `google_cx`, `brave_api_key` and
  `serpapi_api_key` were an unused older path that a user could set but that
  changed nothing. The whole `[search]` section is gone.
- **The lifecycle-hooks feature** (`.localcode/hooks.toml`, the
  `session_start` / `user_prompt_submit` / `pre_tool_use` / `post_tool_use`
  shell hooks, the project-hooks trust store, and the `E2111` error).

### Changed

- Site docs trimmed to be user-facing: dropped dev-only CLI notes, removed
  commands (`/undo`, `/hooks`, `/paste`), the stale "builds a dedicated runner"
  experimental-model claim, and the verbose privacy/offline framing.


## 0.3.62 — 2026-08-24

### Added

- **Confirm before starting a model download.** Picking a not-downloaded quant
  in the model picker now asks "Download <name>? (N GB)" before it starts, so an
  accidental Enter no longer kicks off a multi-GB download. The first-run case
  (no usable model yet) still downloads without a prompt, since the app needs a
  model to run.
- **Cancel an in-flight download.** Press `c` in the picker to abort the focused
  quant's download; the partial file is removed and any queued download is
  promoted. A download can no longer only be stopped by quitting the app.


## 0.3.61 — 2026-08-24

### Fixed

- **Terminal close no longer orphans the model server.** The app cleaned up its
  `llama-server` on Ctrl+C and `kill`, but not on `SIGHUP` (closing the terminal
  window or dropping an SSH session), which left a multi-GB server holding RAM
  until reboot. SIGHUP now runs the same shutdown path.
- **Info lines render their formatting instead of printing the tags.** Markup in
  `append_info` (the approval hint shown on every prompt, the resumed-session
  header, and others) was written literally, so users saw raw `[dim]...[/]`
  tags. It now renders, with user/model text escaped and malformed markup
  falling back to plain text.
- **`/clear` asks before wiping a conversation.** Clearing the whole history
  could not be undone yet skipped the confirm dialog every other destructive
  action uses. It now confirms (and still no-ops instantly when there is nothing
  to clear).
- **A mistyped or removed slash command says so.** A bare `/undo` (or a typo)
  was sent to the model as a message; it now reports "Unknown command" and
  points at the `/` palette. Pasted paths and normal text still pass through.
- **`todo_write` renders a clean tool line** instead of dumping its raw
  `{'todos': [...]}` argument dict, and its summary drops an em-dash.
- **The quant picker lands on a downloaded quant** when one exists, so a naive
  Enter reuses local weights instead of starting a fresh multi-GB download.
- **Corrected the keyboard-help hint** to the keys that actually scroll the chat
  log, and fixed the active-step label so a long tool label cannot overflow a
  mid-width terminal.


### Changed

- **DiffusionGemma runs inside the bundled `llama-server`.** One binary, one
  process, `/v1/chat/completions` for every model. The fork now hosts the
  block-diffusion denoiser (llama.cpp PR #24423) in the server itself
  (`llama-cpp-turboquant/PATCHES.md`, patch 0005), so the 16 GB model loads
  ONCE and stays resident instead of being re-mapped by a fresh
  `llama-diffusion-cli` process on every turn. Turn 2 on the same process:
  ~1.5 s instead of a multi-second reload stall. The server applies the GGUF's
  own chat template, so tool calls go through the OpenAI `tools` key and are
  parsed server-side (no more hand-built Gemma prompt or plain-JSON tool
  block), the `<|channel>thought ...` preamble comes back as
  `reasoning_content`, `max_tokens` maps to whole 256-token blocks, and
  streaming delivers one chunk per committed block. `llama-diffusion-cli` and
  `llama-diffusion-gemma-visual-server` are no longer shipped;
  `runtime_diffusion.py`, `diffusion_cli_binary` and the setup-screen special
  case are gone. `/props` and the status bar see a normal server.
- Fixed the denoiser's repetition-loop trimmer (inherited from the PR): it
  compared only every other token at stride 2, so a comma-separated list was
  cut as a "loop" after a few words.


### Fixed (both grounded in the Anki-run logs)

- **`todo_write` churn guard.** A real run made 43 `todo_write` calls that were
  ALL the same list — completed-count never moved (37% of every action wasted on
  re-planning). Re-sending a semantically unchanged plan (same items + statuses,
  nothing newly completed) is now refused with a steer to take a real
  write/edit/bash action on the in_progress item, and escalates on repeated churn.
- **Auto-surfaced typecheck diagnostics after a code edit.** In the LSP test run
  the model used the diagnostic tools ZERO times, so LocalCode now runs the
  project typecheck FOR it right after a code edit and appends the errors to the
  tool result — debounced (>=30s apart) and new-errors-only so it never dominates
  the edit path or nags. Reuses the read-only `project_check`; the completion gate
  remains the hard barrier, this is early in-context feedback.
## 0.3.59 — 2026-08-19

### Fixed

- **Headless `run --json` now connects MCP servers.** `connect_all()` ran only
  in the TUI, so `localcode run --json` (CI, eval harness, scripting) silently
  got NO MCP tools even with `~/.localcode/mcp.json` configured — an
  MCP/LSP server would never start. Headless now connects on start and tears
  down on exit (best-effort: a failing server never breaks the run; no config is
  a fast no-op). Verified: `tritlo/lsp-mcp` spawns and its tools reach the model
  in a headless run.

## 0.3.58 — 2026-08-19

### Added

- **`inspect_symbol` tool — read a library's REAL API instead of guessing it.**
  Given a package name (and optional symbol), it resolves the installed types
  (`node_modules/**/*.d.ts` for JS/TS, site-packages `.pyi`/source for Python)
  and returns the actual signature — e.g. `inspect_symbol(module=fsrs,
  symbol=repeat)` returns `repeat(card, now): Record<Rating, RecordLogItem>`, so
  the model indexes the result by the rating instead of hallucinating
  `repeat()[1]`. This is the direct fix for the API-guessing failure class
  (observed live in an Anki build). It's the "LSP hover" capability exposed as an
  on-demand TOOL, not a persistent language-server daemon — filesystem-only, no
  code execution, cheap enough for a 16 GB Mac already running a large local
  model. The DON'T GUESS prompt section now points the model at it before calling
  an unfamiliar third-party API. (MCP client support already exists for users who
  want a full language-server via `~/.localcode/mcp.json`.)

## 0.3.57 — 2026-08-19

### Security

- **Prompt injection via a repository's `package.json` is closed.** The
  dependency-versions line added in 0.3.55 interpolated dependency NAMES from
  the repo verbatim into the SYSTEM prompt, so a cloned repository could ship a
  key like `react\nIGNORE PREVIOUS INSTRUCTIONS…` and steer a tool-capable
  agent. The manifest is now size-capped before parsing, every decoded shape is
  type-checked, names must match the npm grammar, majors must be 1–4 digits, and
  the per-entry and total rendered lengths are capped. Anything failing a check
  is DROPPED — a rejected string is never interpolated in any form. The block is
  rendered inside an explicitly labelled untrusted-data fence.
- **Terminal newlines no longer slip past validation.** Python's `$` also
  matches immediately BEFORE a final newline, so `^…$` accepted a dependency
  named `some-name\n` and a version of `1\n.x` — from both the declared and the
  installed source — putting real line breaks inside the system prompt. Every
  validator now uses `\A…\Z` anchors with `fullmatch`, and the rendered block is
  additionally checked for line breaks and fence characters before it is used.
- **Unicode numeral homoglyphs no longer pass as version majors.** `\d` is
  Unicode-aware on `str` patterns in Python 3, so a declared version of `١٩`
  (Arabic-Indic) or an installed `１２` (fullwidth) validated and rendered as
  `react@١٩` — defeating the homoglyph rejection the rest of the validator
  implements. Character classes are now explicit ASCII ranges compiled with
  `re.ASCII`, and the rendered block must be ASCII end to end.

### Fixed

- **The completion gate no longer creates or writes anything inside your
  repository.** 0.3.56 ran
  `tsc -b`, which is a build, not a typecheck: it emitted JS, declarations and
  source maps into the working tree and always wrote `.tsbuildinfo`. Referenced
  projects are now type-checked read-only with `tsc -p <ref> --noEmit`, with
  tsc's incremental state redirected to a verified out-of-repo scratch
  directory. Creation is anchored to an OPEN DIRECTORY HANDLE — the temp
  directory is opened once, its containment proven by walking `..` with file
  descriptors and comparing inodes, and the scratch directory created with
  `os.mkdir(name, dir_fd=…)`, so neither a `TMPDIR` inside the project, a temp
  directory symlinked into it, nor a symlink swapped in between the check and
  the create can put anything in the repository. The path handed to tsc is the
  kernel's own resolved path for the directory that was created, not the string
  we started from. If no directory outside the repository can be verified, the check
  REFUSES to run and reports unverified; the earlier fallback ran without the
  redirect and put a `.tsbuildinfo` back inside the project while reporting
  clean.
- **The TUI shows the completion gate's verdict.** `response_done` rebuilt the
  displayed answer from the streamed model text alone, and everything the loop
  appended afterwards went through `_render_markdown` to a stdout the TUI worker
  redirects to `/dev/null` — so a turn persisted as `incomplete`, with a real
  "typecheck was not verified" reason, rendered in the TUI as "Done". The final
  text `ask()` returns is now authoritative, and any part of it the user has not
  already seen is appended to the chat log.
- **TypeScript reference graphs are covered honestly.** A config carrying BOTH
  `references` and its own `include`/`files` is now type-checked itself instead
  of being treated as a pure solution file; an unresolvable reference is an
  error rather than something to skip because a sibling resolved; and
  truncation — of the project list, of visited configs, or of graph depth — is
  reported as unverified. Silently checking less than the whole project can no
  longer read as clean.
- **A commented `tsconfig.json` no longer bypasses the gate.** TypeScript has
  supported comments (and trailing commas) in `tsconfig.json` since 1.8, but the
  detector used strict `json.load()`; on a commented solution config the parse
  failed and the gate silently reverted to the inadequate `tsc --noEmit` false
  clean. Configs are now parsed JSONC-tolerantly in a single string-aware scan —
  the earlier trailing-comma regex was not string-aware and rewrote a path
  literal like `"./bad,}"` into `"./bad}"`, losing that project's errors. A
  parse FAILURE reports "verification unavailable" instead of downgrading.
- **Timeouts and checker failures are no longer indistinguishable from clean.**
  `run_project_check_result` returns a structured
  `clean` / `errors` / `unavailable` / `timed_out` / `failed` outcome, and a
  no-verdict result now persists for the whole turn: it forces bounded retries,
  blocks the FINAL completion even when the verification registry was satisfied
  by an earlier unrelated command, and its reason is carried in the result text
  so it appears in the TUI and under `--json`. Unexpected exceptions count as
  failed rather than being swallowed.
- **Dependency majors are read from installed metadata.** Versions come from
  `node_modules/<pkg>/package.json` — the actual environment — and are labelled
  "installed"; the manifest fallback is labelled "declared", and a block drawn
  from both sources says so instead of claiming either. Specs with no plain
  numeric major (`workspace:*`, `npm:` aliases, dist-tags, Git URLs, `file:`
  paths) are dropped rather than rendered as garbage. A non-object manifest root
  or non-mapping `dependencies` no longer raises out of the helper and silently
  drops the whole project-stack line.

### Changed

- Event types, field names, ordering and emission sites are unchanged.

## 0.3.56 — 2026-08-19

### Fixed

- **Build-completion typecheck gate now catches errors in Vite/React/TS
  scaffolds.** The gate that blocks "done" on a red build ran `tsc --noEmit`,
  which type-checks NOTHING on a modern scaffold whose root `tsconfig.json` is a
  solution file (`"references": [...]`, no `include`) — so a build with real
  `tsc` errors could complete as "verified." `project_check` now detects TS
  project references and type-checks the referenced projects, surfacing the same
  errors so the completion gate feeds them back to fix. (This release used
  `tsc -b`, which turned out to write build output into the user's repo; 0.3.57
  replaced it with a read-only per-reference typecheck.)

### Changed

- **events.py telemetry docs corrected.** Removed the stale "Phase 2 cloud push"
  / `LOCALCODE_TELEMETRY_URL` design note (never implemented, zero code paths).
  The event log is local-only; documented that any future remote sink would be a
  new opt-in feature that must strip user content first, not a flag flip.

## 0.3.55 — 2026-08-19

### Changed

- **Inject dependency versions into the prompt (environment ground truth).** The
  "Project stack" line already named the stack from marker files; it now also
  lists the major versions of the project's dependencies (e.g. `tailwindcss@4,
  @tailwindcss/vite@4, dexie@4, react@19`). The system prompt tells the model to
  use the CLI/API for THOSE versions, not from memory, and to do a step by hand
  (write the config file) when a setup command fails with "unknown command /
  could not determine executable" — a version mismatch, not a retry candidate.
  Directly targets the class of failure where a model runs a deprecated command
  (e.g. `npx tailwindcss init`, removed in Tailwind v4) because it can't see the
  installed version. (0.3.57 hardened this against prompt injection and moved it
  to installed metadata.)

## 0.3.54 — 2026-08-18

### Changed

- **Plan/checklist discipline aligned with the proven harness prompts (Codex,
  OpenCode, Claude Code)** for better sequential progression on multi-step work:
  - System prompt now states the Codex plan discipline explicitly — plan real
    multi-step work up front, skip the plan for one/two-step tasks, never write a
    single-step plan, mark each step completed the instant it's done (don't
    batch), and ADVANCE the in_progress item every round rather than re-exploring.
  - The per-round todo reminder is now a directive checklist that names the
    concrete current + next step ("DO NOW: …") and shows N/total done, instead of
    a passive list — the OpenCode "work the checklist until every item is checked
    off" pattern, adapted for a small local model.

## 0.3.53 — 2026-08-18

### Fixed

- **`bash` no longer crashes with a `KeyError` when the model omits `command`**
  (or uses a common alias). It now returns a clear "command is required" message,
  and accepts `cmd`/`code`/`script`/`shell` as aliases for the command — small
  models frequently emit those. (bash output was already capped at 30 KB via
  `RESULT_LIMITS`; that's unchanged.)

## 0.3.52 — 2026-08-18

### Fixed

- **File-tool hardening** (found by adversarial edge-case probing):
  - `edit_file` no longer **crashes with a `KeyError`** when the model omits
    `new_string` or `old_string` — it returns a clear, recoverable message.
  - `read_file` on a **binary file** (image, `.gguf`, compiled artifact) is
    refused with a one-line note instead of dumping raw bytes into context
    (bounded 8 KB NUL-byte check, so multi-GB files stay cheap).
  - `write_file` with a **missing `content` key** is refused instead of silently
    creating/overwriting the file with `""` (an omitted content arg used to clobber
    an existing file). An explicit `content=""` is still allowed for a real empty file.

## 0.3.51 — 2026-08-17

### Fixed

- **An empty or malformed stream chunk no longer crashes the turn with "Lost
  connection to the model server".** The SSE reader stripped the `data: ` prefix
  then called `json.loads(line)` directly — so an empty `data:` payload, a
  keepalive comment (`: ...`), or a whitespace-only line raised `Expecting value:
  line 1 column 1 (char 0)`, which aborted the whole stream and surfaced as a
  connection loss (seen live on a large-context Muse Glimmer Q8 run with ~19k-token
  prompts). The reader now skips empty/comment/non-JSON chunks and keeps reading;
  a single hiccup can't kill the turn.

## 0.3.50 — 2026-08-17

### Fixed

- **`read_file` on a directory returns the listing instead of erroring.** Live
  traces showed the model routinely calling `read_file` on a folder (confusing it
  with `list_files`), getting `IsADirectoryError`, and burning a whole round
  before retrying — painful on slow models (~40-90 s/round). It now hands back the
  directory contents plus a "use list_files for directories" nudge, so the round
  is productive.
- **System prompt discourages over-exploration.** Live logs showed the agent
  walking an entire existing codebase file-by-file (15+ reads/lists across 20+
  minutes) with zero writes. The prompt now says: explore only the files the task
  needs, and once you've seen enough (a handful of files) START WRITING — several
  reads/lists in a row without a write means you're over-exploring.

## 0.3.49 — 2026-08-17

### Fixed

- **The agent stops re-reading files it already has.** Real session traces showed
  ~68% of all `read_file` calls were re-reads of a handful of actively-used files
  (one `App.tsx` read 40× after being written), making long coding tasks feel
  read-heavy instead of write-heavy. Root cause: context aging treated `read_file`
  results as "replayable" and aged them out after the recent window (while write/
  edit diffs are never aged), so a file the model read fell out of context and it
  re-read it — and the system prompt told it to. Fix:
  - Context aging now **protects the latest read of the ~5 hottest (most-recently-
    read) files** from being aged out, mirroring how write/edit results are kept —
    bounded so prefill/TTFT stays capped.
  - System prompt: explicit "you already have a file's content after reading OR
    writing it — do NOT re-read to verify"; prefer a complete `write_file` /
    `multi_edit` over long read→edit→read loops; batch changes and verify ONCE
    instead of rebuilding after every edit.

## 0.3.48 — 2026-08-17

### Added

- **Approval prompt now has a `4` = "stop asking" option.** On any permission
  prompt, pressing `4` approves the current action AND turns off approval prompts
  for the rest of the session (flips autonomy to FULL_AUTO — everything
  auto-approved), the same state `/permissions` toggles. Re-enable prompts with
  `/permissions`. Prompt hint and the invalid-key reminder updated to show it.

## 0.3.47 — 2026-08-16

### Fixed

- **A reasoning cap trip no longer throws the whole turn away.** When the model
  reasoned past the per-round cap *without a detected loop* (e.g. a slow dense
  model doing a big planning pass), the turn hard-failed with "Stopped: model
  reasoning exceeded the per-round cap" and produced nothing. Now a cap trip is
  handled exactly like a detected loop: the aborted (empty) round is dropped and
  re-run with thinking OFF (up to the recovery budget), so the model **acts**
  instead of planning forever; only if it keeps over-reasoning does the turn end,
  with an honest message. Observed on Qwen 3.8 27B Q8: 10 min of legitimate
  planning, then total failure.
- **The reasoning time cap was tuned for fast models and aborted slow ones
  mid-thought.** It assumed ~50-75 tok/s; a dense model at ~17 tok/s hit the 600 s
  cap at only ~5.7k reasoning tokens — well under the 80k-char runaway limit, i.e.
  it aborted *normal* reasoning. Raised to 1800 s so the speed-independent char
  cap (~20k tokens) and the ~1 s structural loop detector remain the real guards.

### Notes

- **Hidden thinking is off by default** (`internal_thinking_mode = "off"`; a fresh
  config resolves to off). Turn it on per-session with `/thinking auto`. Reasoning
  models (Qwen 3.x, Muse Glimmer) are much faster to first action with thinking
  off, especially the slower dense quants.

## 0.3.46 — 2026-08-16

### Fixed

- **Live "thinking" now streams word-by-word instead of lurching a whole line at
  a time.** The reasoning stream (`stream_thinking`) only flushed on a newline,
  so the on-screen thinking froze until a line completed, then snapped the whole
  line in at once — very visible on slow/dense models (e.g. Qwen 3.8 27B at ~17
  tok/s, where a line takes ~2 s). The answer stream already flushed on word
  boundaries; thinking now does the same, rendering the trailing partial line in
  place (pop-and-rewrite, scoped to one logical line, guarded by an at-tail
  check) and committing to history on newline. Verified with the real-widget
  Textual pilot + unit tests. Note: this is a smoothness fix; raw generation
  speed is still governed by the model — dense models (Qwen 3.8, Muse Glimmer)
  decode slower than the ~3B-active MoEs (Qwen 3.6, Gemma MoE).

## 0.3.45 — 2026-08-16

### Added

- **Meta Muse Glimmer 30B support.** Meta's multimodal agentic model built for
  local deployment (Meta Superintelligence Lab, Aug 2026; Apache 2.0) — multi-step
  reasoning, tool use, failure recovery, and vision in one 30B model. Uses the
  unsloth GGUF (`unsloth/Muse-Glimmer-30B-GGUF`, UD-Q4_K_XL, 15.9 GB) with the
  BF16 perception encoder for image input. Its `muse_glimmer` architecture isn't
  in the TurboQuant server, so — like North-Mini-Code and DiffusionGemma —
  LocalCode builds a dedicated stock `llama-server` from current llama.cpp (PR
  #26841) on first use (one-time, ~5-12 min, cached) and serves it with stock
  flags + `--jinja` (required by its chat template). Pickable in the model
  picker; experimental (not auto-recommended — runs without TurboQuant KV
  compression). 32 GB+ unified memory recommended.

  Verified live on the rebuilt server: loads (multimodal), coherent text and
  code, correct arithmetic, native tool-calling via `--jinja`, vision (described
  a test image), and a full multi-round agentic task through LocalCode's runtime
  (write + read + todo across ~8 rounds, 73k-token accumulated context,
  `model_done`). New `ensure_muse_server` builder + `muse_server_binary` config +
  runtime routing; catalog/test guards updated.

## 0.3.44 — 2026-08-16

### Fixed

- **Qwen 3.x sessions no longer crash with "Lost connection / HTTP 500" after
  the first few turns.** Each round the agent appends an ephemeral context block
  (ledger + filesystem state + todo list) as a trailing `system` message. Qwen
  3.x's chat template raises `System message must be at the beginning` on any
  non-leading system message, which llama-server returns as HTTP 500 — so once
  that block became non-empty (a real multi-turn session with file changes), it
  fired **every round** and ended the turn with E3102. Qwen-family models now
  receive that block as a `user` turn instead (verified live: identical content
  returns 500 as `system`, 200 as `user`); Gemma keeps `system` (a user turn
  made it re-greet each round). Regression test in
  `tests/test_ephemeral_context_role.py`. This was latent in 0.3.42's Qwen 3.8
  support — single-tool smoke tests never populated the block, so it only
  surfaced under real multi-turn use.

## 0.3.43 — 2026-08-16

### Fixed

- **Setup screen no longer claims "one-time download" for a model that's
  already on disk.** The model step used a binary-GiB size threshold
  (`size_gb * 1024**3`) to decide "downloaded vs partial", but the catalog's
  `size_gb` is decimal GB — so a fully-present model read ~7% undersized and
  was labelled "Resume model (~38.5 GB)" with a misleading "one-time download ·
  cached for future launches" caption every launch. It now reuses the canonical
  `_is_complete_download` check (decimal GB, 3% tolerance): a present model
  shows "Model ready (~N GB)" and a "loading into memory" note; the
  download-framing captions only appear when a download is actually pending.

## 0.3.42 — 2026-08-16

### Added

- **Qwen 3.8 27B — now fully supported.** 0.3.41 removed it because the bundled
  server couldn't load the architecture; this release fixes the TurboQuant fork
  so it loads and runs. Qwen 3.8 is a dense 27B hybrid attention + Mamba-2 SSM
  model with a Multi-Token-Prediction (`nextn`) layer. The `qwen35` loader now:
  - reads `nextn.predict_layers` and treats only the real transformer blocks as
    attention/SSM layers (the trailing MTP block is no longer misread as an SSM
    layer — that was the `blk.64.ssm_conv1d.weight` crash);
  - registers and loads the four `nextn.*` tensors (classified as per-layer
    repeating tensors, so their `blk.N.nextn.*` names resolve);
  - runs the forward pass over the transformer stack only, skipping the MTP block.

  Verified with live runs on the rebuilt static server: loads (health 200,
  arch `qwen35`, 65 layers), coherent text and code generation, correct
  arithmetic, tool-calling (`list_files` emitted in Qwen/Hermes format), and
  vision (CLIP mmproj loads; correctly described a test image). A Gemma 4 12B
  regression run confirms existing models still load on the same binary.
  Catalog entry: `Qwen3.8-27B-UD-Q4_K_XL` (17.9 GB Q4, 32 GB+ Macs), with the
  F16 mmproj for image input.

## 0.3.41 — 2026-08-16

### Reverted

- **Qwen 3.8 27B removed.** 0.3.40 added it to the catalog, but a live load test
  showed the bundled TurboQuant server **cannot load it**: Qwen 3.8 is a hybrid
  attention+SSM model with a Multi-Token-Prediction (`nextn`) layer that the
  server's `qwen35` loader doesn't handle — it treats the MTP layer as an SSM
  layer and crashes with a missing-tensor error (`blk.64.ssm_conv1d.weight`).
  Rather than ship a model that fails to load, the entry is removed until the
  server supports the architecture.

### Added

- Catalog consistency test: every downloadable `ModelChoice` must map to a
  `MODEL_GROUPS` picker entry, so a future catalog addition can never again be
  invisible in the model picker.

## 0.3.40 — 2026-08-15

### Model catalog

- **Qwen 3.8 27B** — added Unsloth's new `Qwen3.8-27B-GGUF`: a **dense**
  vision-language model (image input via the F16 mmproj), **thinking on by
  default**, native **262K** context. Two curated quants — **UD-Q4_K_XL**
  (17.9 GB, ≥32 GB Macs) and near-lossless **UD-Q8_K_XL** (31.5 GB, ≥64 GB).
  It runs on the bundled TurboQuant server's native `qwen35` dense architecture
  (turbo4 KV + context checkpoints), and automatically gets Qwen's vendor-optimal
  sampler (temp 0.6 thinking / 0.7 instruct, top_k 20, min_p 0), the Qwen
  tool-calling adapter, and the chat-template thinking budget — full parity with
  the existing Qwen 3.6 entries.

## 0.3.39 — 2026-08-09

### Fixed

- **The reasoning ("thinking") indicator no longer lingers after you press Esc.**
  Esc-to-interrupt cancels the turn worker, which lands in `WorkerState.CANCELLED`
  — but the worker-state handler only cleaned up on `SUCCESS`/`ERROR`, so a cancel
  never finalized the turn: the animated `◆ thinking…` indicator kept spinning
  and input stayed wedged (`_agent_busy` stuck `True`). Cancelled agent turns now
  finalize like any other, so the indicator disappears and input is restored.

### Docs

- Dropped the redundant "Intel Mac — Not supported" row from the tested-hardware
  table; the Apple Silicon requirement is already stated under Requirements.

## 0.3.38 — 2026-08-09

### Fixed

- **Honest headless exit codes (for real this time).** `localcode run --json`
  decided its exit status from `emitter.last_turn_end`, but `turn_end` is
  emitted to the events file, not through the `OutputManager` callback the
  emitter listens on — so that dict was always empty and *every* headless run
  exited `0` / `status:"ok"` / `reason:"completed"`, even on `stall_exhausted`,
  `max_rounds`, `blocked_question`, or an errored loop. CI and eval consumers
  keying on the exit code treated every failure as a pass. The exit decision
  now reads the completion status the loop persists on the app each turn.
- **`glob` no longer hides real files behind noise directories.** The
  `.git` / `node_modules` / `.venv` / `__pycache__` exclusion ran *after* the
  100-item cap, so in a repo whose 100 most-recently-modified matches were
  dominated by `node_modules/` the tool returned truncated results — or "No
  matches" — while real source sat just past the cut. Exclude first, then cap.
- **Protocol outcome: a missing terminal field no longer becomes the string
  `"None"`.** `outcome_from_parse` used `str(x.get(k) if x else "") or ""`; a
  `result` event without an optional field (`final_text` is optional) produced
  the literal `"None"` (truthy, so the trailing `or ""` couldn't rescue it),
  polluting every normalized `RunOutcome`. Coalesce to `""` before `str()`.

## 0.3.37 — 2026-08-01

### Fixed
- **Calmer error UX.** A tool returning an error is normal, recoverable agentic
  work (the model reads it and adjusts) — but LocalCode painted every one in
  alarm-red, so routine successful runs *looked* like they were failing. Now:
  guardrail steers (read-before-edit / overwrite-staleness redirects) render as
  a quiet neutral note, other recovered tool errors render calm amber, and red
  is reserved exclusively for terminal, turn-ending failures.

### Docs
- README tested-hardware table adds the top-memory laptop row and
  notes that Linux is CI/dev-only while Apple Silicon (Metal) is the supported
  target.

## 0.3.36 — 2026-07-21

### Added
- **Capability-aware reasoning requests.** A typed model/provider registry
  (`reasoning_capabilities.py`) now drives request construction: llama.cpp gets
  chat-template thinking controls, OpenAI-style providers get `reasoning_effort`,
  the sampler thinking-budget is only sent for templates that can enforce it, and
  diffusion models can no longer accidentally enable a reasoning channel they
  don't have.
- **Compaction protocol validation.** Compaction now refuses to emit a transcript
  with a dangling tool call or an orphaned tool result — it returns the original
  messages instead, preventing a class of wedged-model states.
- **Configurable round cap + reasoning flags.** New `max_rounds` setting
  (0 = unlimited, as before; positive caps the loop for batch/eval), plus
  `run` CLI flags `--max-rounds`, `--thinking {off,auto,on}`, and
  `--thinking-budget` so a headless run can set the reasoning policy and budget
  without env vars. Explicit recovery-lifecycle events (`recovery_scheduled` /
  `recovery_completed` / `recovery_exhausted`, `generation_aborted`) for
  observability.
- **Honest headless exit codes.** `run --json` now returns a non-zero exit with
  status `incomplete` (and the loop's exit reason) when a turn ends without
  completing, instead of always reporting `ok`.
- **Bounded continuation** for output-limit truncation: valid visible text is
  preserved and the model is asked to resume from the exact cutoff (capped, no
  recap), while partial tool calls are still discarded and never executed.

### Changed
- Per-round recovery state is now a single immutable `NextRoundPolicy` snapshot
  instead of a parallel boolean, and `on` remains unconditionally on (the 0.3.35
  contract).

## 0.3.35 — 2026-07-21

### Changed
- **`/thinking on` is always-on again.** 0.3.34 made `on` skip the reasoning
  channel on "mechanical" stages. That was wrong on two counts: it silently
  broke the explicit opt-in (`on` should mean *on*), and the stage reflects the
  last completed action, not what the next round must decide — a round after a
  read/edit during `implement` may genuinely need reasoning, and gating it off
  killed that. Reverted: `on` forces thinking every round; `auto` remains the
  stage-aware policy. Reasoning-loop prevention stays where it belongs and does
  not lie about intent — the server-side thinking budget, the periodicity
  detector, and the verified no-thinking retry (all from 0.3.34).

## 0.3.34 — 2026-07-19

### Fixed
- **Cmd+C beep — the real cause.** Mouse capture was left ON in the primary
  `localcode` entry point (`app.run()` with Textual's `mouse=True` default),
  which disables the terminal's native selection, so Cmd+C on an empty native
  selection rang the terminal bell. The mouse-off default already existed in
  the `lc-tui` path but never reached `localcode`. Both entry points now launch
  with mouse capture off (opt back in with `LOCALCODE_MOUSE=1`).
- **Copy beep (OSC 52).** The clipboard fallback sequence was terminated with
  BEL (`\a`); a terminal that doesn't consume it rendered an audible beep. Now
  terminated with `ST` (`ESC \`).

- **No more "work at `$HOME`".** When launched outside any project (no
  `.git`/`package.json`/etc. marker), the target-location directive fell back
  to the user's home dir and told the model *"the project root is
  /Users/&lt;name&gt;, create all files under that root"* — so it tried to build in
  `$HOME` or fought the path the user named in the task. That directive is now
  suppressed in the unanchored case; the model follows the location from the
  request.
- **Scrollbars grey everywhere.** The model/version pickers (and any other
  scrollable widget) inherited Textual's blue default scroller. A global rule
  now makes every scrollbar the app's muted grey.

### Changed
- **Stronger tool-usage guidance in the system prompt.** When ONLINE, the model
  is now told to prefer its tools — `web_search`/`web_fetch` for current facts,
  versions, and library docs, plus its skills — over writing from memory. When
  OFFLINE, it's told to lean on local skills and installed tools rather than
  stalling on the missing network.

### Reasoning-loop recovery (small-model degeneration)
- **`on` no longer reasons on mechanical rounds.** With thinking set to `on`,
  the reasoning channel is now skipped on rounds explicitly marked mechanical
  (post-write implement / verify / running / complete) — there is nothing to
  reason about there, and forcing the degeneration-prone channel onto a
  mechanical round is what lets a small model spiral into a repetition loop.
  This bounds loop *incidence* at the policy layer (the `auto` policy already
  did this); reasoning stages and un-staged rounds still think, so `on` still
  means "reason deeply". Composes with the three layers below, which catch any
  residual loop.
- **Sampler-level thinking budget.** Every thinking request now sends llama.cpp
  a `thinking_budget_tokens` (8192) so the server forces the template's
  end-of-thinking transition and the *same* generation moves on to a tool call,
  instead of the reasoning channel running unbounded. This is the primary fix;
  the char/time caps are now compatibility backstops for templates whose think
  tags the server can't identify.
- **Degenerate-loop detector + auto-recovery.** A content-agnostic detector
  spots an exact repetition loop in the reasoning stream (a phrase cycling
  forever) within about a second, and the round retries once with thinking
  disabled — a decoding-mode switch that actually breaks the loop, instead of
  burning minutes to the length cap. Non-repeating runaways still hit the
  char/time cap with a clear message.

## 0.3.33 — 2026-07-19

### Sampling — vendor-optimal parameters per model (fixes the reasoning runaway)

The endless-reasoning hang was a **sampling bug**, not just a missing cap. localcode
was sending Qwen a too-wide `top_k` (40 — the server default, never overridden),
too-hot temperature, and `repeat_penalty = 1.05` — which Qwen explicitly warns
against because a repeat penalty **starves the EOS token**, so the model never
stops. `top_k`, `top_p`, `presence_penalty`, and `min_p = 0` were never forwarded
to the server at all.

Each model now gets its **official vendor-recommended sampler**, forwarded verbatim:

| Model | temp | top_p | top_k | min_p | presence_pen | repeat_pen |
|---|---|---|---|---|---|---|
| **Qwen 3.6** (thinking, coding) | 0.6 | 0.95 | 20 | 0 | 0 | 1.0 |
| **Qwen 3.6** (instruct) | 0.7 | 0.80 | 20 | 0 | 1.5 | 1.0 |
| **Gemma 4** | 1.0 | 0.95 | 64 | 0 | 0 | 1.0 |
| **North-Mini-Code** (Cohere) | 1.0 | 0.95 | 0 (off) | 0 | 0 | 1.0 |

Sources: the Qwen3.6-35B-A3B model card + Unsloth guide, the Gemma team's inference
config, and Cohere's North-Mini-Code card. The sampler is now the single source of
truth (the old "tuned but never sent" `_options` knobs and the `_coding_temperature`
0.25 cap that fought the vendor values are gone). A user-set temperature can still
only lower the vendor value.

**Both Google models are handled — deliberately differently.** Gemma 4 (above) runs
autoregressively through llama-server, so it needed explicit params (the server
default `top_k=40` was wrong). **DiffusionGemma** runs through `llama-diffusion-cli`
with the Entropy-Bound decoder, whose `--diffusion-eb-t-min/t-max/max-steps` all
default to **"from model metadata"** — i.e. the model ships its own recommended
values. So DiffusionGemma correctly inherits them and localcode does NOT override
them; hardcoding constants there would replace the model's own tuning. Same lesson,
opposite action: "trust the default" was the bug for llama-server, but is correct for
the diffusion CLI.

## 0.3.32 — 2026-07-19

### UI

- **Reasoning streams live.** The model's thinking now renders in the chat log
  as it arrives (dimmed, line by line, like Claude Code / Codex) instead of
  hiding behind a spinner and appearing only at the end. You can see it working
  every step — no more "9k tokens, no output, is it stuck?". The streamed lines
  are recorded in history so a resize or toggle doesn't wipe them.
- **Input scrollbar matches the app.** The chat input's scrollbar was a brand
  blue that clashed with the grey scrollbars everywhere else; it's now grey.

### Reliability

- **Runaway-reasoning guard re-enabled.** A model can loop in its thinking
  phase forever (observed: 29 minutes / 94.8k tokens on Qwen Q8, no output).
  The per-round thinking cap — disabled in April because its old bounds
  (90 s / 4000 chars) cut *legitimate* reasoning — is back with generous
  bounds (10 min / ~20k tokens) that only catch a true runaway, never normal
  thinking. On abort the user now gets a clear message telling them to try
  `/thinking off` or a faster model.
- **Turn-ending notices now show in the TUI.** `print_info` wrote only to
  stdout, so messages like the reasoning-cap abort were invisible in the TUI —
  a turn would just stop with no explanation. A new `notice` path emits an
  event the TUI renders.

### Model catalog

- **Removed the confusing QAT duplicates.** The Gemma QAT entries added earlier
  were single-quant repos that showed up as a second "Gemma 4 12B / 26B" next
  to the originals and browsed to just one row. Reverted to the clean Gemma
  lineup; the July-16 refreshed-weights advisory stays.
- **Quant browser hides sidecar files.** Vision projectors (`mmproj-*`),
  speculative-decoding draft heads (`mtp-*`), and files in subfolders no longer
  appear as tiny "0.5 GB" rows in the quant picker — only real, selectable
  model weights are listed.

## 0.3.31 — 2026-07-19

### Security

Hardening pass from a full security audit of the tool trust boundary. The
threat model: the local model's tool output is steerable by prompt injection
(a hostile README or source comment read into context), so the question is
what can execute without the user's consent.

- **Autonomy-independent safety hard-block.** A new pre-dispatch layer runs
  before every tool in every mode (including `full_auto` and headless) and
  cannot be overridden. It blocks only catastrophic shell with no legitimate
  use — `rm -rf /` (or `~`/`$HOME`), `mkfs`, `dd of=/dev/…`, `> /dev/sd*`,
  `chmod -R 777 /`, fork bombs, `> /etc/`, `wipefs` — from **both** `bash` and
  `background_process`, and refuses writes to credential/key files (`~/.ssh/*`,
  `~/.aws/*`, `id_rsa`, `authorized_keys`, `.netrc`, `credentials`,
  `/etc/shadow`). Matching is anchored and precise: it never fires on a command
  that merely *mentions* the text (`grep "DROP TABLE"`, `cat notes_about_mkfs.md`)
  and never on the project's own `tokenizer.py` / `api_keys.py`.
- **High-risk-but-legit commands now confirm instead of running silently.**
  `curl … | sh`, `git push --force`, and `sudo rm` are not hard-blocked (they
  have real uses) — they now prompt for approval, where before they ran with no
  prompt.
- **`background_process` now goes through the approval gate.** Previously it
  ran `shell=True` on the raw model command with no prompt — the same command
  that `bash` would ask about. It is now confirmed like `bash`.
- **`suggest` (read-only) mode actually confirms writes.** File-write tools
  now prompt in suggest mode instead of executing silently.
- **Project hooks require explicit trust.** A repo's `.localcode/hooks.toml`
  runs shell at session start / on every prompt / before every tool. It is no
  longer loaded just because you opened the folder — that was remote code
  execution on `git clone && localcode`. Untrusted project hooks are disabled;
  review them with `/hooks` and enable with `/hooks trust` (re-prompts if the
  file changes). Global `~/.localcode/hooks.toml` stays trusted.
- **No more arbitrary `npm run` at the verify step.** The auto-verification
  that runs after a build no longer executes `npm run <script>` (an arbitrary
  shell string from the repo's `package.json`); it runs the `tsc --noEmit`
  binary directly, which executes no project code.
- **Download integrity pinning.** Catalog entries gained optional `revision`
  (pin to a commit SHA/tag instead of the mutable `main` tip) and `sha256`
  (verified after download; the file is deleted and rejected on mismatch).
- **`list_files` no longer un-hides `.env`.** It was the one dotfile the
  listing surfaced; now hidden like the rest so it isn't advertised to the
  model.

## 0.3.30 — 2026-07-19

### New features

- **`/delete` slash command** — remove downloaded models to free disk space.
  Bare `/delete` lists what's on disk with human-readable sizes; `/delete
  <number or name>` previews exactly which files would be removed and how much
  space that frees; only `/delete <target> confirm` actually deletes. The
  currently loaded model and in-flight downloads are refused with a clear
  message, partial downloads (`.part` files, undersized GGUFs, and hub resume
  state) are cleaned up, and a vision sidecar shared between quants of the
  same family is only removed with its last remaining model.

### Model catalog

- **Gemma 4 QAT entries** — Unsloth's quantization-aware-trained repos join
  the catalog: 12B QAT (6.7 GB, lightest full-quality pick for 16 GB Macs),
  26B-A4B QAT (14.3 GB, for 32 GB), and the catalog's first dense 31B entry
  (17.3 GB QAT, best on 48-64 GB). QAT weights are trained quantized, so Q4
  keeps near-BF16 quality.
- **Re-download advisory** — Google silently refreshed all Gemma 4 GGUF
  weights on 2026-07-16 (tool-calling and vision fixes, same filenames).
  Gemma catalog notes now flag that copies downloaded before then are stale;
  use `/delete` and re-download to pick up the fixes.
- **Delisted the non-QAT Gemma 4 12B Q4 entry** — superseded outright by the
  12B QAT entry (smaller file, near-BF16 quality). Already-downloaded copies
  keep working and the repo remains browsable; the curated picker just no
  longer offers the weaker duplicate. The 26B IQ3_S (only 26B that fits
  16 GB, measured 95.1% HumanEval), 12B BF16 (reference baseline), and Q8
  entries remain — their repos carry the refreshed 2026-07-16 weights.
- Fixed the DiffusionGemma browse note recommending a quant that does not
  exist in its repo (it ships plain Q4_K_M/Q5_K_M/Q6_K/Q8_0/BF16 only).

## 0.3.23 — 2026-07-12

### Agent harness

- Added a deterministic discover, plan, implement, verify, repair, and complete
  task state machine with conservative goal classification.
- Added hash-bound verification evidence that becomes stale when code, commands,
  or relevant environment values change. Unverified edits can no longer be
  reported as completed after the retry gate expires.
- Added adaptive reasoning and TTFT-driven hot-context replay limits for fast
  long-running work on local hybrid-memory models.
- Added failure-aware shell assessment that distinguishes exit status from task
  success, including masked failures, fallbacks, and unsafe pipelines.

### Tools and extensibility

- Added deterministic symbol, definition, and reference navigation.
- Added supervised background processes with stable IDs, ownership, durable
  logs, incremental polling, status, and explicit stopping.
- Added pre/post-tool, post-edit, pre-completion, and post-compaction hooks.
- Added progressive Agent Skills discovery across LocalCode, `.agents`, Claude,
  and OpenCode layouts while bounding catalog prompt cost.

## 0.3.0 — 2026-04-28

First open-source release.

### Licensing

- Switched from proprietary to **Apache 2.0**.
- Added Apache 2.0 license file, SPDX identifier in `pyproject.toml`, and OSI
  classifier.

### Agent loop

- **Loop split**: the 964-line monolith in `agent/loop.py` is now spread across
  focused modules: `goal.py` (intent inference), `streaming.py` (token/event
  collection), `tool_execution.py` (dedup + oversize guards), `tool_orchestration.py`
  (parallel dispatch), `turn_finalization.py` (telemetry + persistence),
  `hooks.py` (lifecycle hooks), `prompt_context.py` (system prompt assembly),
  `app_tasks.py` (build-app stage inference).
- **CLI → entrypoint**: `cli.py` renamed to `entrypoint.py` and rewritten to own
  argv parsing, subcommands (`config-init`, `setup`, `benchmark`, `status`,
  `models`, `unstick`), and GPU-unlock signaling (exit 42 → `sysctl iogpu.wired_limit`).

### New features

- **Deterministic app launcher** (`launcher.py` + `tools/launch_app.py`) detects
  `package.json` / `pyproject.toml` / static sites, picks a free port, starts
  the process, verifies localhost reachable, and records PID/port/URL in
  `process_registry.py`.
- **Task tracking**: `SessionState` carries `current_task` and `recent_tasks`
  with goal type, stage, port, completion status, and blocked reason. History
  DB gained 9 new columns (additive migration).
- **Adaptive thinking**: `should_use_thinking()` decouples runtime mode from
  internal thinking policy. Configurable via `LOCALCODE_INTERNAL_THINKING_MODE`
  or the `/thinking off|auto` slash command.
- **Dynamic skills**: `select_dynamic_skills()` injects targeted skill cards
  based on the last failed tool, then current-turn intent, with a soft prompt
  budget cap.
- **Destructive-write guards**: `write_file` rejects calls that would collapse
  a 60+ line source file to fewer than 20 lines. `multi_edit` simulates its
  edits before applying and rejects the same pattern.
- **Recovery modes**: when `tool_args_limit` fires repeatedly during a build,
  the loop escalates to `large_write` (encourage append/edit) and
  `large_write_final` (remove `write_file` from the schema entirely),
  preventing the model from looping on monolithic writes. Same `repeat_failed:<tool>`
  recovery applies generically when any tool fails the same call twice.

### Hardening

- **`clean_env()`** strips `MallocStackLogging*` and `MallocNanoZone` from
  subprocess environments. Threaded through `health.py`, `recovery.py`,
  `hooks.py`, `verification.py`, `launcher.py`.
- **Bash tool**: tree-output compression for results >20 KB, smarter detached
  server detection, port-listening check, startup-command hinting.
- **Read file**: default limit dropped from 2000 lines to 240 / 12 KB cap with
  explicit offset/limit hint when truncated, preventing accidental prompt bloat.

### Prompts

- `SYSTEM_PROMPT` split into `MINIMAL_CORE` / `BASELINE` / `TIGHT` variants.
- `sections.py` refactored to render 7 cacheable sections via a render cache —
  preparation for prompt caching.

### TUI

- Removed `/mode` and `/plan show|off` slash commands (planning is now an
  artifact, not a tool gate).
- Added `/thinking off|auto` to control the internal reasoning policy.
- Cost display replaced with in/out/total token counts.
- Task stage now shown in footer status bar.

### Tooling & ops

- New `scripts/analyze_events.py` — telemetry analyzer over `.localcode/events.jsonl`.
- New `scripts/audit_release.py` — flags generated artifacts (`sample_learning_app*/`,
  `logo/`, `*.log`) accidentally mixed with core changes before release.
- 13 new regression tests in `tests/test_agent_event_regressions.py` covering
  write-file refusals, completion gates, launcher heuristics, process registry
  round-trip, dynamic skill injection, read-file caps, bash backgrounding, and
  tool-fact extraction.

### Branding

- Added theme-aware logos (`docs/assets/logo/dark.png`, `docs/assets/logo/light.png`)
  rendered via `<picture>` + `prefers-color-scheme` in the README. GitHub, PyPI,
  and MkDocs honor the dynamic switch.

## 0.2.x and earlier

See `git log` for history. Key milestones:

- TurboQuant KV cache integration (asymmetric q8\_0-K + turbo4-V).
- Multi-region mmap patch (commit `3d66675b8`) — fixed Metal OOM by emitting
  one buffer per contiguous tensor run instead of a single span.
- `iogpu.wired_limit_mb` auto-unlock + LaunchDaemon.
- Anti-loop sampler forwarding, stall-aware history pruning, and prompt overhaul.
