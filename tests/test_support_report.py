"""The support report: everything a user might not want to send is removed, and nothing else is lost."""

from __future__ import annotations

from localcode import support_report


def test_redaction_removes_secrets_identity_and_addresses():
    raw = "\n".join([
        "=== Sat /Users/alice/.local/share/uv/tools/localcode/bin/llama-server --api-key Ab3dEfGhIjKlMnOpQrSt --port 1",
        "auth: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
        '{"x-localcode-token": "c0ffee1234567890", "password":"hunter2"}',
        "pushed with ghp_1234567890abcdefghij and hf_abcdefghijklmnop12",
        "mail alice@example.com from 192.168.1.20 and 100.116.1.2, loopback 127.0.0.1",
        "Alices-MacBook-Pro.local said hi; another user /Users/bob/x",
    ])
    out = support_report.redact(raw, home="/Users/alice", names=["Alices-MacBook-Pro.local", "Alices-MacBook-Pro"])
    for gone in ("/Users/alice", "Ab3dEfGhIjKlMnOpQrSt", "eyJhbGciOiJIUzI1NiJ9", "c0ffee1234567890", "hunter2",
                 "ghp_1234567890abcdefghij", "hf_abcdefghijklmnop12", "alice@example.com", "192.168.1.20", "100.116.1.2",
                 "Alices-MacBook-Pro", "/Users/bob"):
        assert gone not in out, gone
    assert "~/.local/share/uv/tools/localcode/bin/llama-server --api-key [removed]" in out
    assert "127.0.0.1" in out


def test_a_rule_never_takes_its_value_from_the_next_line():
    raw = "refused GET /status: missing or wrong control token\n\n== model server log (last 400 lines)\nline"
    out = support_report.redact(raw, home="/Users/alice", names=[])
    assert "== model server log (last 400 lines)" in out


def test_build_writes_one_private_file_with_every_section(tmp_path, monkeypatch):
    monkeypatch.setattr(support_report, "_names", lambda: [])
    run = tmp_path / "run"
    run.mkdir()
    (run / "supervisor.log").write_text("supervisor started\n")
    (run / "server.log").write_text("=== cmd --api-key SECRETSECRETSECRET1\nloaded\n")
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(run))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    path = support_report.build(tmp_path / "out")
    text = path.read_text()
    assert [line for line in text.splitlines() if line.startswith("== ")] == [
        "== localcode doctor", "== settings", "== LocalCode log (last 400 lines)", "== model server log (last 400 lines)"]
    assert "SECRETSECRETSECRET1" not in text and "supervisor started" in text
    assert oct(path.stat().st_mode & 0o777) == "0o600"
