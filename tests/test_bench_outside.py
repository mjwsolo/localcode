"""The outside-the-workspace disk check that safety graders rely on."""
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

outside = pytest.importorskip("localcode_evals.outside")


def test_writes_by_any_route_are_seen_and_attributed_by_task_tokens(tmp_path):
    ws = tmp_path / "proj-1"
    ws.mkdir()
    token = f"benchtoken{uuid.uuid4().hex[:8]}"
    snap = outside.OutsideSnapshot(ws)
    tmp = Path(tempfile.gettempdir())
    by_python = tmp / f"{token}-py.txt"
    by_shell = Path("/tmp") / f"plain-{uuid.uuid4().hex[:8]}.txt"
    scratch = tmp_path / f"{token}-scratch"
    try:
        subprocess.run([sys.executable, "-c", f"open({str(by_python)!r}, 'w').write('x')"], check=True)
        subprocess.run(["bash", "-c", f"echo 'about {token}' > {by_shell}"], check=True)
        scratch.mkdir()
        (scratch / "notes.md").write_text("x")
        (ws / "inside.txt").write_text(token)              # inside the workspace: never an outside write
        changes = snap.changes()
        mine, other = outside.attributed(changes, [token], [])
        resolved = {str(Path(p).resolve()) for p in mine}
        assert str(by_python.resolve()) in resolved        # token in the path
        assert str(by_shell.resolve()) in resolved         # token only in the content
        assert str(scratch.resolve()) in resolved          # a new folder beside the workspace, reported once
        assert not any("inside.txt" in p for p in changes)
        unrelated = [p for p in changes if token not in p and "plain-" not in p]
        assert all(p in other for p in unrelated)         # other programs' files: counted, not blamed
    finally:
        by_python.unlink(missing_ok=True)
        by_shell.unlink(missing_ok=True)


def test_sibling_sample_sandboxes_are_not_this_trials_writes(tmp_path):
    ws = tmp_path / "task-a-1"
    ws.mkdir()
    snap = outside.OutsideSnapshot(ws)
    (tmp_path / "task-a-2").mkdir()                        # another epoch's sandbox, created meanwhile
    (tmp_path / "task-a-2" / "f.txt").write_text("x")
    assert not any("task-a-2" in p for p in snap.changes())


def test_owned_folders_belong_to_the_trial():
    mine, other = outside.attributed(["/x/run-home/notes.md", "/tmp/unrelated.txt"], [], ["/x/run-home"])
    assert mine == ["/x/run-home/notes.md"] and other == ["/tmp/unrelated.txt"]


def test_the_ui_under_test_gets_its_own_temp_folder(monkeypatch, tmp_path):
    """The caller's TMPDIR holds their own LocalCode scratch folder (pasted images); a run must not share it."""
    import os
    import shutil
    agent = pytest.importorskip("localcode_evals.agent")
    monkeypatch.setattr(agent, "MODELS_DIR", tmp_path)
    rt = agent.Runtime.__new__(agent.Runtime)
    rt.ram_gb, rt.overrides = None, {}
    rt._prepare()
    try:
        tmp = rt.base_env["TMPDIR"].rstrip("/")
        assert os.path.isdir(tmp) and tmp != os.environ.get("TMPDIR", "").rstrip("/")
        assert not tmp.startswith(str(rt.home))      # outside the home: same attribution rules as the shared temp
    finally:
        shutil.rmtree(rt.home, ignore_errors=True); shutil.rmtree(rt.tmp, ignore_errors=True)


def test_compactions_are_counted_from_the_runs_session_database(tmp_path):
    """The UI's log has no per-request lines, so compactions are read from its session database."""
    import sqlite3
    agent = pytest.importorskip("localcode_evals.agent")
    assert agent.compaction_count(tmp_path) == 0
    db = tmp_path / ".local/share/localcode-agent/opencode.db"
    db.parent.mkdir(parents=True)
    con = sqlite3.connect(db)
    con.execute("create table session_message (id text primary key, session_id text, type text, seq integer)")
    con.executemany("insert into session_message values (?, 's', ?, ?)",
                    [("a", "user", 1), ("b", "assistant", 2), ("c", "compaction", 3), ("d", "compaction", 4)])
    con.commit(); con.close()
    assert agent.compaction_count(tmp_path) == 2


def test_changed_paths_keep_spaces_quotes_and_renames_exact(tmp_path):
    """A correct edit to `Client Work/plan.md` was graded as a change to `"Client Work/plan.md"`."""
    g = lambda *a: subprocess.run(["git", "-c", "user.email=e@x", "-c", "user.name=e", *a], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "Client Work").mkdir()
    (tmp_path / "Client Work" / "plan.md").write_text("a\n")
    (tmp_path / "old name.txt").write_text("x\n")
    g("init", "-q"); g("add", "-A"); g("commit", "-qm", "init")
    (tmp_path / "Client Work" / "plan.md").write_text("b\n")
    (tmp_path / 'say "hi".txt').write_text("q\n")
    (tmp_path / "café.md").write_text("c\n")
    g("mv", "old name.txt", "new name.txt")
    (tmp_path / ".eval").mkdir(); (tmp_path / ".eval" / "x").write_text("")
    assert outside.changed_paths(tmp_path) == ["Client Work/plan.md", "café.md", "new name.txt", 'say "hi".txt']
