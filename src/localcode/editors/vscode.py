"""`localcode vscode`: add the LocalCode extension to VS Code and editors built on it.

The extension ships inside this package (localcode.vsix), so installing it
downloads nothing and its version always matches the launcher it drives.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

VSIX = Path(__file__).with_name("localcode.vsix")

# (display name, command on PATH, the command inside the macOS app bundle)
EDITORS = (
    ("VS Code", "code", "/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code"),
    ("VS Code Insiders", "code-insiders",
     "/Applications/Visual Studio Code - Insiders.app/Contents/Resources/app/bin/code"),
    ("Cursor", "cursor", "/Applications/Cursor.app/Contents/Resources/app/bin/cursor"),
    ("Windsurf", "windsurf", "/Applications/Windsurf.app/Contents/Resources/app/bin/windsurf"),
    ("VSCodium", "codium", "/Applications/VSCodium.app/Contents/Resources/app/bin/codium"),
)

USAGE = """usage: localcode vscode

Adds the LocalCode extension to every installed editor it finds:
VS Code, VS Code Insiders, Cursor, Windsurf and VSCodium.

In the editor:
  Ctrl+Cmd+L          open LocalCode beside your code (or go back to it)
  Ctrl+Shift+Cmd+L    open another LocalCode session
  Ctrl+Cmd+K          add the current file and selected lines to the prompt
"""


def find_editors(roots: list[Path] | None = None) -> list[tuple[str, str]]:
    """Installed editors as (name, command), each found once.

    Looks on PATH first, then in /Applications and ~/Applications (`roots`)."""
    roots = [Path("/"), Path.home()] if roots is None else roots
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, command, bundled in EDITORS:
        candidates = [shutil.which(command), *(str(root / bundled.lstrip("/")) for root in roots)]
        for path in candidates:
            if path and Path(path).is_file():
                real = str(Path(path).resolve())
                if real not in seen:
                    seen.add(real)
                    found.append((name, path))
                break
    return found


def install(command: str, vsix: Path = VSIX) -> tuple[bool, str]:
    try:
        done = subprocess.run([command, "--install-extension", str(vsix), "--force"],
                              capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)
    output = (done.stdout + done.stderr).strip()
    return done.returncode == 0, output


def main(argv: list[str]) -> int:
    if argv:
        print(USAGE, file=sys.stdout if argv[0] in {"-h", "--help", "help"} else sys.stderr)
        return 0 if argv[0] in {"-h", "--help", "help"} else 2
    if not VSIX.is_file():
        print("localcode: the editor extension is missing from this install. "
              "Reinstall with `pip install -U localcode`.", file=sys.stderr)
        return 1
    editors = find_editors()
    if not editors:
        print("localcode: no VS Code, Cursor, Windsurf or VSCodium installation found.\n"
              f"Install one, or add the extension by hand: Extensions view > ... > Install from VSIX > {VSIX}",
              file=sys.stderr)
        return 1
    failed = 0
    for name, command in editors:
        ok, output = install(command)
        if ok:
            print(f"Added LocalCode to {name}.")
        else:
            failed += 1
            print(f"localcode: could not add the extension to {name}: {output or 'no output'}", file=sys.stderr)
    if failed < len(editors):
        print("Reload any open editor window, then press Ctrl+Cmd+L to open LocalCode beside your code.")
    return 1 if failed else 0
