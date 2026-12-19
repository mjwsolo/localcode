"""The wheel includes both hardware variants, each with a verified payload."""
import runpy
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
builder = runpy.run_path(str(ROOT / "scripts/build_metallibs.py"))


def test_both_metal_bundles_are_compressed():
    files = list((ROOT / "src/localcode/bin").glob("ggml-metal-*.bundle"))
    assert len(files) == len(builder["VARIANTS"])
    for path in files:
        packed = path.read_bytes()
        magic, size, _ = builder["HEADER"].unpack_from(packed)
        assert magic == b"LCMETAL2" and len(packed) < size
        if sys.platform == "darwin":
            raw = builder["unpack_bundle"](packed)
            assert struct.unpack_from("<I", raw, 8)[0] == len(builder["kinds"]())
            # Built by a compiler whose libraries made real models answer correctly: one that had not been tried
            # made Gemma 4 and Qwen 3.6 answer nonsense, and every test without a model passed.
            assert builder["built_with"](raw) and builder["built_with"](raw) <= builder["GOOD_COMPILERS"]


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple libcompression")
def test_metal_bundle_corruption():
    raw = b"LCMETAL1" + bytes(4096)
    packed = builder["pack_bundle"](raw)
    assert builder["unpack_bundle"](packed) == raw
    for bad in (packed[:16], packed[:-12], packed[:16] + bytes(32) + packed[48:],
                packed[:8] + struct.pack("<Q", 2**40) + packed[16:]):
        with pytest.raises(ValueError):
            builder["unpack_bundle"](bad)
