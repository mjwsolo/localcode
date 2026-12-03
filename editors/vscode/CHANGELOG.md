# Changelog

## 0.1.1

- Opens about 7 s faster: LocalCode is typed into the terminal instead of waiting for VS Code to report the shell idle, and the reference goes in as soon as LocalCode's screen has finished drawing.
- Shortcuts are Ctrl+Cmd+L, Ctrl+Shift+Cmd+L and Ctrl+Cmd+K (Cmd+Esc is taken by VS Code and macOS).

## 0.1.0

- Ctrl+Cmd+L opens LocalCode in a terminal beside the editor, or returns to it.
- Ctrl+Shift+Cmd+L opens another LocalCode session.
- Ctrl+Cmd+K (or the editor's right-click menu) adds the current file and the
  selected lines to the prompt, as `@path#L10-24`.
- References sent while LocalCode is starting are added once it is ready.
- No network port: references are pasted into the LocalCode terminal.
