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


def test_settings_row_route_writes_the_report_to_the_desktop(tmp_path, monkeypatch):
    """The real supervisor handler: Settings' "Create a support report" POSTs here with the control token."""
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from types import SimpleNamespace

    from localcode.ui import auth, supervisor

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCALCODE_AGENT_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(support_report, "_names", lambda: [])
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), supervisor.make_handler(SimpleNamespace()))
    port = httpd.server_address[1]
    sup = SimpleNamespace(control_token="t0ken", control_port=port)
    httpd.RequestHandlerClass = supervisor.make_handler(sup)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        def post(token):
            req = urllib.request.Request(f"http://127.0.0.1:{port}/support/report", data=b"{}", method="POST",
                                         headers={"Content-Type": "application/json", auth.TOKEN_HEADER: token})
            with urllib.request.urlopen(req, timeout=30) as res:
                return json.loads(res.read())
        try:
            post("wrong")
            raise AssertionError("a request without the control token was served")
        except urllib.error.HTTPError as exc:
            assert exc.code in (401, 403)
        body = post("t0ken")
        path = tmp_path / "Desktop" / body["display"].split("/")[-1]
        assert body["ok"] and path.is_file() and body["display"].startswith("~/Desktop/localcode-support-")
        assert body["text"] == path.read_text() and str(tmp_path) not in body["text"]
    finally:
        httpd.shutdown()


def test_redaction_covers_every_credential_format_and_network_name():
    pem = "-----BEGIN OPENSSH " "PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA\n-----END OPENSSH " "PRIVATE KEY-----"
    secrets = {
        "basic": "Authorization: Basic dXNlcjpwYXNzd29yZA==",
        "github_pat": "github_pat_" "11ABCDEFG0123456789_abcdefghijklmnopqrstuvwxyz",
        "ghu": "ghu_" "abcdefghijklmnopqrstuvwxyz0123",
        "ghr": "ghr_" "abcdefghijklmnopqrstuvwxyz0123",
        "aws": "AKIA" "IOSFODNN7EXAMPLE",
        "jwt": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N",
        "google": "AIza" "SyA1234567890abcdefghijklmnopqrstuv",
        "npm": "npm_" "abcdefghijklmnopqrstuvwxyz0123456789",
        "ipv6": "2001:db8:85a3::8a2e:370:7334",
        "linklocal": "fe80::1c2b:3cff:fe4d:5e6f%en0",
        "tailnet": "my-mac.tail1234.ts.net",
    }
    raw = "\n".join(list(secrets.values()) + [pem, "at 12:30:45 on ::1"])
    out = support_report.redact(raw, home="/Users/alice", names=[])
    for label, value in secrets.items():
        assert value not in out, label
    assert "dXNlcjpwYXNzd29yZA" not in out and "Basic" not in out
    assert "b3BlbnNzaC1rZXktdjEAAAAA" not in out
    assert "tail1234" not in out and "fe80" not in out
    assert "12:30:45" in out and "::1" in out    # clock times and loopback stay
