"""Release candidates (0.5.41rc1) flow through the same pipeline as releases, as PyPI pre-releases."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import release_identity  # noqa: E402
import release_notes  # noqa: E402

GIT = ["git", "-c", "user.name=Release tests", "-c", "user.email=tests@example.invalid"]



def git(cwd, *args):
    return subprocess.run([*GIT, *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src/localcode").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "localcode"\nversion = "0.5.40"\n')
    (tmp_path / "src/localcode/__init__.py").write_text('try:\n    pass\nexcept Exception:\n    __version__ = "0.5.40"\n')
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## Unreleased\n\n- Something new.\n\n## 0.5.40 - 2026-10-26\n\n- Old.\n")
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "base")
    return tmp_path


def candidate(repo, *args):
    return subprocess.run(["bash", str(SCRIPTS / "release_candidate.sh"), *args], env={**os.environ, "RELEASE_CANDIDATE_ROOT": str(repo)},
                          capture_output=True, text=True)


# -- release_candidate.sh ------------------------------------------------------

def test_first_candidate_is_rc1_and_files_are_bumped_but_nothing_is_tagged_or_committed(repo):
    r = candidate(repo, "0.5.41")
    assert r.returncode == 0, r.stderr
    assert 'version = "0.5.41rc1"' in (repo / "pyproject.toml").read_text()
    assert '__version__ = "0.5.41rc1"' in (repo / "src/localcode/__init__.py").read_text()
    assert git(repo, "tag", "-l") == ""
    assert git(repo, "rev-list", "--count", "HEAD") == "1"
    assert "git push origin v0.5.41rc1" in r.stdout and "git tag -a v0.5.41rc1" in r.stdout
    assert "uv tool install --prerelease explicit" in r.stdout


def test_next_free_rc_comes_from_existing_tags(repo):
    for tag in ("v0.5.41rc1", "v0.5.41rc2", "v0.5.41rc10", "v0.5.4rc7", "v0.5.410rc9"):
        git(repo, "tag", tag)
    r = candidate(repo, "0.5.41", "--dry-run")
    assert "next candidate: 0.5.41rc11" in r.stdout
    assert 'version = "0.5.40"' in (repo / "pyproject.toml").read_text(), "dry run must not edit files"


def test_refuses_a_version_that_is_already_released_or_malformed(repo):
    git(repo, "tag", "v0.5.41")
    assert candidate(repo, "0.5.41").returncode == 2
    assert candidate(repo, "0.5.42rc1").returncode == 2
    assert candidate(repo, "banana").returncode == 2


def test_refuses_with_uncommitted_tracked_changes(repo):
    (repo / "CHANGELOG.md").write_text("changed\n")
    assert candidate(repo, "0.5.41").returncode == 2
    assert 'version = "0.5.40"' in (repo / "pyproject.toml").read_text()


# -- the workflow's checks accept an rc ----------------------------------------

def test_release_identity_accepts_an_rc_and_its_tag(repo):
    candidate(repo, "0.5.41")
    sha = git(repo, "rev-parse", "HEAD")
    assert release_identity.release_identity(repo, "refs/tags/v0.5.41rc1", sha) == ("0.5.41rc1", "v0.5.41rc1")
    with pytest.raises(ValueError):
        release_identity.release_identity(repo, "refs/tags/v0.5.41", sha)


def test_main_push_that_bumps_to_an_rc_publishes(repo):
    before = git(repo, "rev-parse", "HEAD")
    candidate(repo, "0.5.41")
    out = subprocess.check_output([sys.executable, str(SCRIPTS / "release_intent.py"), "--event", "push", "--ref", "refs/heads/main", "--before", before],
                                  cwd=repo, text=True).strip()
    assert out == "publish=true"


def test_rc_needs_no_changelog_heading(repo):
    text = (repo / "CHANGELOG.md").read_text()
    assert release_notes.notes_for(text, "0.5.41rc1").startswith("Release candidate 0.5.41rc1")
    assert "Something new." in release_notes.notes_for(text, "0.5.41rc1"), "falls back to Unreleased"
    assert "Something new." not in release_notes.notes_for(text, "0.5.40")
    assert release_notes.notes_for(text, "0.5.99") is None, "a final release still needs its own notes"
    bare = "# Changelog\n\n## 0.5.40 - x\n\n- Old.\n"
    assert release_notes.notes_for(bare, "0.5.41rc2").startswith("Release candidate 0.5.41rc2")
    only_base = bare + "\n## 0.5.41 - unreleased\n\n- New.\n"
    assert "- New." in release_notes.notes_for(only_base, "0.5.41rc2")


def test_release_notes_cli_passes_check_for_an_rc_but_not_for_a_final():
    ok = subprocess.run([sys.executable, str(SCRIPTS / "release_notes.py"), "0.9.9rc1", "--check"], capture_output=True, text=True)
    bad = subprocess.run([sys.executable, str(SCRIPTS / "release_notes.py"), "0.9.9", "--check"], capture_output=True, text=True)
    assert ok.returncode == 0 and bad.returncode == 1


def test_pep440_keeps_an_rc_out_of_the_default_install():
    packaging = pytest.importorskip("packaging.version")
    rc, final = packaging.Version("0.5.41rc1"), packaging.Version("0.5.40")
    assert rc.is_prerelease and rc > final and packaging.Version("0.5.41") > rc
    from packaging.specifiers import SpecifierSet
    # What an installer does: with a final release available, an unpinned
    # requirement resolves to the final, never to the candidate. (Asserting on
    # contains() alone breaks across packaging versions.)
    assert list(SpecifierSet(">=0.5.0").filter([final, rc])) == [final], "default resolution skips pre-releases"
    assert SpecifierSet("==0.5.41rc1").contains(rc, prereleases=True), "an exact pin selects it"


def test_publish_workflow_marks_rc_releases_as_prereleases_and_tests_the_installed_package():
    text = next(ROOT.glob(".g*/workflows/publish.yml")).read_text()
    assert '[[ "${tag#v}" =~ [a-zA-Z] ]]' in text and "--prerelease" in text
    assert "ui_e2e.sh --installed" in text and "localcode\" doctor" in text.replace("/bin/localcode", "localcode")
    assert "pip index versions localcode" in text
    shell_test = subprocess.run(["bash", "-c", 'tag=v0.5.41rc1; [[ "${tag#v}" =~ [a-zA-Z] ]] && echo pre'], capture_output=True, text=True)
    assert shell_test.stdout.strip() == "pre"
    shell_test = subprocess.run(["bash", "-c", 'tag=v0.5.41; [[ "${tag#v}" =~ [a-zA-Z] ]] && echo pre; true'], capture_output=True, text=True)
    assert shell_test.stdout.strip() == ""
