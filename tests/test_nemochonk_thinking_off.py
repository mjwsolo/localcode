"""NemoChonk has no thinking-off level: off must ask its template for low effort.

`--reasoning off --reasoning-budget 0` left the GGUF's template at its default
effort (high) with the thought cut at zero tokens, and the thought leaked into
the reply as a loop (0.6.0rc6).
"""
from localcode.ui import server_cmd


def _cmd(tmp_path, name):
    gguf = tmp_path / name
    gguf.write_bytes(b"GGUF")
    return server_command_safe(str(gguf))


def server_command_safe(gguf):
    return server_cmd.server_command(gguf, 18999)


def test_nemochonk_off_asks_for_low_effort(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCALCODE_INTERNAL_THINKING_MODE", raising=False)
    cmd = _cmd(tmp_path, "NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf")
    assert "--chat-template-kwargs" in cmd
    assert cmd[cmd.index("--chat-template-kwargs") + 1] == '{"reasoning_effort":"low"}'
    assert "--reasoning-budget" not in cmd
    assert cmd[cmd.index("--reasoning-format") + 1] == "auto"


def test_other_models_keep_the_server_switch(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCALCODE_INTERNAL_THINKING_MODE", raising=False)
    cmd = _cmd(tmp_path, "gemma-4-12b-it-UD-Q4_K_XL.gguf")
    assert '{"reasoning_effort":"low"}' not in cmd
