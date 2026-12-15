"""The CI check that the bundled UI binary matches FORK_COMMIT and patches/ui."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("check_ui_build", ROOT / "scripts/check_ui_build.py")
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def _tree(tmp_path: Path) -> Path:
    (tmp_path / "src/localcode/ui").mkdir(parents=True)
    (tmp_path / "src/localcode/bin").mkdir(parents=True)
    (tmp_path / "patches/ui").mkdir(parents=True)
    (tmp_path / "src/localcode/ui/FORK_COMMIT").write_text("abc\n")
    (tmp_path / "patches/ui/0001-a.patch").write_text("a")
    (tmp_path / "src/localcode/bin/localcode-ui").write_bytes(b"ui")
    (tmp_path / "src/localcode/bin/localcode-web.bin").write_bytes(b"web")
    assert check.main(["--write"], tmp_path) == 0
    return tmp_path


def test_matching_tree_passes(tmp_path):
    assert check.main([], _tree(tmp_path)) == 0


def test_patch_changed_without_rebuild_fails(tmp_path, capsys):
    root = _tree(tmp_path)
    (root / "patches/ui/0001-a.patch").write_text("a2")
    (root / "patches/ui/0002-b.patch").write_text("b")
    assert check.main([], root) == 1
    err = capsys.readouterr().err
    assert "0001-a.patch changed" in err and "0002-b.patch is not in the built binary" in err


def test_fork_commit_or_binary_changed_fails(tmp_path, capsys):
    root = _tree(tmp_path)
    (root / "src/localcode/ui/FORK_COMMIT").write_text("def\n")
    (root / "src/localcode/bin/localcode-ui").write_bytes(b"other")
    assert check.main([], root) == 1
    err = capsys.readouterr().err
    assert "FORK_COMMIT is def" in err and "localcode-ui is not the binary" in err


def test_missing_manifest_fails(tmp_path):
    root = _tree(tmp_path)
    (root / "src/localcode/ui/UI_BUILD.json").unlink()
    assert check.main([], root) == 1


def test_checked_in_binary_matches_its_recorded_build():
    assert check.main([], ROOT) == 0
