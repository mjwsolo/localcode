<img src="images/mascot.png" width="72" alt="The LocalCode mascot, a blue house with a terminal prompt, waving">

# LocalCode for VS Code

Open [LocalCode](https://github.com/mjwsolo/localcode), the coding agent that
runs entirely on your Mac, in a terminal beside your code. Send it the file
you are looking at and the lines you selected with one key.

Works in VS Code, Cursor, Windsurf and VSCodium.

## Install

1. Install LocalCode: `uv tool install localcode` (or `pip install localcode`).
2. Run `localcode vscode`. It adds this extension to every supported editor it
   finds, using the copy bundled with LocalCode, so the two always match.
3. Reload any open editor window.

## Use

| Keys | What it does |
| --- | --- |
| `Ctrl+Cmd+L` | Open LocalCode beside the editor, or go back to it |
| `Ctrl+Shift+Cmd+L` | Open another LocalCode session |
| `Ctrl+Cmd+K` | Add the current file and selected lines to the prompt, e.g. `@src/app.ts#L10-24` |

The LocalCode button in the editor title bar and **Add File or Selection to
Prompt** in the right-click menu do the same.

When LocalCode opens it already has `In @your/current/file` in the prompt.
A reference you send while LocalCode is still starting is added as soon as it
is ready. (This needs VS Code's terminal shell integration, which is on by
default for zsh and bash; without it, press `Ctrl+Cmd+K` once LocalCode is up.)

## Privacy and security

- Everything runs on your machine. The extension sends nothing anywhere and
  opens no network port: it runs `localcode` in a terminal and pastes
  references into it, as you would.
- References are pasted, not typed, so a file name can never press Enter or
  trigger a shortcut in LocalCode.

## Shortcuts already taken?

None of these keys is used by VS Code or macOS. To change them, open
**Preferences: Open Keyboard Shortcuts** and search for `LocalCode`.

## Credits

Based on the MIT-licensed opencode VS Code extension.
