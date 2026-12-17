"""Extract the Qwen 3.8 27B prediction layer without copying the backbone.

The Q4_K_XL donor is pinned in the catalog. Only the header and final 15
tensors are read. The output is a llama.cpp extra shard, not a draft model.
"""
from __future__ import annotations

import hashlib
import os
import struct
import tempfile
from pathlib import Path
from typing import Callable

from .gguf_header import parse

DONOR_SIZE = 17_659_407_264
DATA_START = 10_996_640
HEAD_START = 17_308_398_496
HEAD_SIZE = 351_009_792
HEAD_SHA256 = "058c15ad8e20a34af88ae0b5db0cea11ab3fb059b47eb2981419e909ed36e834"
OVERRIDES = "qwen35.block_count=int:65,qwen35.nextn_predict_layers=int:1"


def _string(s: str) -> bytes:
    data = s.encode()
    return struct.pack("<Q", len(data)) + data


def _header(metadata: bytes) -> bytes:
    h = parse(metadata, DONOR_SIZE)
    ts = sorted(h.tensors, key=lambda t: t.offset)
    block = ts[-15:]
    if (h.arch != "qwen35" or h.get("block_count") != 65 or h.get("nextn_predict_layers") != 1
            or h.data_start != DATA_START or len(ts) != 866
            or not all(t.name.startswith("blk.64.") for t in block)
            or block[0].offset + h.data_start != HEAD_START):
        raise ValueError("Unexpected Qwen 3.8 MTP tensor layout")
    out = struct.pack("<4sIQQ", b"GGUF", 3, len(block), 2)
    out += _string("general.architecture") + struct.pack("<I", 8) + _string(h.arch)
    out += _string("graft.head_layer") + struct.pack("<II", 4, 64)
    for t in block:
        out += _string(t.name) + struct.pack("<I", len(t.dims))
        out += struct.pack("<" + "Q" * len(t.dims), *t.dims)
        out += struct.pack("<IQ", t.type_id, t.offset - block[0].offset)
    return out + bytes(-len(out) % 32)


def extract(fetch: Callable[[int, int], bytes], dest: Path) -> None:
    """Read half-open byte ranges and atomically install only a verified head."""
    def read(start: int, end: int) -> bytes:
        data = fetch(start, end)
        if len(data) != end - start:
            raise OSError("Wrong Qwen 3.8 donor range length")
        return data

    header = _header(read(0, DATA_START))
    digest = hashlib.sha256(header)
    chunk = 4 << 20
    tmp = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False)
    path = Path(tmp.name)
    try:
        with tmp as f:
            f.write(header)
            for offset in range(HEAD_START, DONOR_SIZE, chunk):
                data = read(offset, min(DONOR_SIZE, offset + chunk))
                f.write(data)
                digest.update(data)
            if f.tell() != HEAD_SIZE or digest.hexdigest() != HEAD_SHA256:
                raise ValueError("Qwen 3.8 MTP checksum mismatch")
        os.replace(path, dest)
    finally:
        path.unlink(missing_ok=True)
