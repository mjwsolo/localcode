import hashlib
import pytest
from localcode import qwen38_head as head


def test_extract_reads_only_header_and_head(tmp_path, monkeypatch):
    for key, value in dict(DATA_START=3, DONOR_SIZE=100, HEAD_START=96, HEAD_SIZE=6,
                           HEAD_SHA256=hashlib.sha256(b"okdata").hexdigest()).items():
        monkeypatch.setattr(head, key, value)
    monkeypatch.setattr(head, "_header", lambda metadata: b"ok")
    dest = tmp_path / "head.gguf"
    dest.write_bytes(b"old")
    for bad, error in [(b"cut", OSError), (b"oops", ValueError)]:
        with pytest.raises(error):
            head.extract(lambda a, b: b"hdr" if a == 0 else bad, dest)
        assert dest.read_bytes() == b"old"
        assert list(tmp_path.iterdir()) == [dest]
    ranges = []

    def fetch(start, end):
        ranges.append((start, end))
        return b"hdr" if start == 0 else b"data"

    head.extract(fetch, dest)
    assert ranges == [(0, 3), (96, 100)]
    assert dest.read_bytes() == b"okdata"
