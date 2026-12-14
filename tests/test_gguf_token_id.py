"""gguf_header.token_id finds a vocabulary entry in a local GGUF (used to ban Inkling 2's thought marker)."""
import struct

from localcode.gguf_header import token_id


def _s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _gguf(tmp_path, tokens):
    kv = _s("general.architecture") + struct.pack("<I", 8) + _s("test")
    kv += _s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<IQ", 8, len(tokens)) + b"".join(_s(t) for t in tokens)
    p = tmp_path / "m.gguf"
    p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + kv)
    return p


def test_finds_the_exact_token(tmp_path):
    p = _gguf(tmp_path, ["a", "<|content_text|>", "<|content_thinking|>", "b"])
    assert token_id(p, "<|content_thinking|>") == 2
    assert token_id(p, "<|content_thinking") is None


def test_not_a_gguf_or_truncated_is_none(tmp_path):
    bad = tmp_path / "x.gguf"
    bad.write_bytes(b"nope")
    assert token_id(bad, "a") is None
    p = _gguf(tmp_path, ["a", "b"])
    p.write_bytes(p.read_bytes()[:-3])
    assert token_id(p, "b") is None
