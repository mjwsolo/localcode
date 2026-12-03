"""`localcode vscode` and the extension it installs."""
import json
import zipfile
from pathlib import Path

import pytest

from localcode import entrypoint
from localcode.editors import vscode as editors

ROOT = Path(entrypoint.__file__).resolve().parents[2]


def test_find_editors_uses_path_and_app_bundles(monkeypatch, tmp_path):
    on_path = tmp_path / "bin" / "cursor"
    on_path.parent.mkdir()
    on_path.write_text("")
    bundled = tmp_path / "Applications/Visual Studio Code.app/Contents/Resources/app/bin/code"
    bundled.parent.mkdir(parents=True)
    bundled.write_text("")
    monkeypatch.setattr(editors.shutil, "which", lambda c: str(on_path) if c == "cursor" else None)
    found = editors.find_editors(roots=[tmp_path])
    assert ("VS Code", str(bundled)) in found
    assert ("Cursor", str(on_path)) in found
    assert len(found) == 2


def test_vscode_command_installs_bundled_extension_everywhere(monkeypatch, capsys):
    monkeypatch.setattr(editors, "find_editors", lambda: [("VS Code", "/x/code"), ("Cursor", "/x/cursor")])
    runs = []

    class Done:
        returncode = 0
        stdout = "installed"
        stderr = ""

    monkeypatch.setattr(editors.subprocess, "run", lambda argv, **kw: runs.append(argv) or Done())
    assert editors.main([]) == 0
    assert runs == [[c, "--install-extension", str(editors.VSIX), "--force"] for c in ("/x/code", "/x/cursor")]
    out = capsys.readouterr().out
    assert "Added LocalCode to VS Code." in out and "Ctrl+Cmd+L" in out


def test_vscode_command_without_editors_explains(monkeypatch, capsys):
    monkeypatch.setattr(editors, "find_editors", lambda: [])
    assert editors.main([]) == 1
    assert "Install from VSIX" in capsys.readouterr().err


def test_entrypoint_routes_vscode(monkeypatch):
    calls = []
    monkeypatch.setattr(editors, "main", lambda argv: calls.append(argv) or 0)
    with pytest.raises(SystemExit) as exc:
        entrypoint.main(["vscode"])
    assert exc.value.code == 0 and calls == [[]]


def test_bundled_extension_matches_its_source():
    """The shipped .vsix was rebuilt after the last change to the extension's manifest."""
    source = json.loads((ROOT / "editors/vscode/package.json").read_text())
    with zipfile.ZipFile(editors.VSIX) as vsix:
        shipped = json.loads(vsix.read("extension/package.json"))
        names = vsix.namelist()
    assert shipped["name"] == source["name"] == "localcode"
    assert shipped["version"] == source["version"]
    assert shipped["contributes"] == source["contributes"]
    assert "extension/dist/extension.js" in names


def test_packaging_declares_the_extension():
    assert "editors/localcode.vsix" in (ROOT / "pyproject.toml").read_text()
    assert "src/localcode/editors/localcode.vsix" in (ROOT / "MANIFEST.in").read_text()
