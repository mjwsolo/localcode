"""Patch 0048: NemoChonk issues its streamed experts' reads before the mixer (llama-cpp-turboquant/PATCHES.md)."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches" / "0048-moe-stream-early-issue.patch"


def test_patch_is_recorded():
    text = PATCH.read_text()
    assert text.isascii()
    files = set(re.findall(r"^diff --git a/(\S+)", text, re.M))
    for f in ("src/llama-moe-stream.cpp", "src/llama-graph.cpp", "src/models/nemochonk.cpp",
              "ggml/src/ggml-metal/ggml-metal-context.m", "ggml/include/ggml.h"):
        assert f in files
    assert "GGML_TENSOR_FLAG_HOST_CALLBACK_ASYNC" in text and "llama_moe_stream_issue" in text
    assert PATCH.name in (ROOT / "llama-cpp-turboquant/PATCHES.md").read_text()


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_vendored_tree_carries_the_patch():
    r = subprocess.run(["git", "apply", "--check", "-R", "--directory=llama-cpp-turboquant", str(PATCH)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
