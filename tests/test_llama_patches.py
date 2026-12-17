"""The LoopRes patch (0040) is recorded, carried by the vendored server and guarded at the next bump."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / "patches"
LOOPRES = PATCHES / "0040-qwen35-loopres.patch"


def test_patch_numbers_are_unique():
    numbers = [p.name[:4] for p in PATCHES.glob("[0-9][0-9][0-9][0-9]-*.patch")]
    assert len(numbers) == len(set(numbers))


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_vendored_tree_carries_the_loopres_patch():
    # The vendored tree is upstream plus every patch, so 0040 must reverse-apply cleanly onto it.
    r = subprocess.run(["git", "apply", "--check", "-R", "--directory=llama-cpp-turboquant", str(LOOPRES)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_loopres_patch_touches_the_memory_and_graph_code():
    text = LOOPRES.read_text()
    files = set(re.findall(r"^diff --git a/(\S+)", text, re.M))
    for f in ("src/models/qwen35.cpp", "src/llama-kv-cache.cpp", "src/llama-memory-recurrent.cpp", "src/llama-hparams.h"):
        assert f in files
    assert "build_loopres_route" in text and "n_layer_mem()" in text
    assert text.isascii()


def test_bump_script_asserts_loopres_and_patches_md_documents_it():
    bump = (ROOT / "scripts/bump_upstream.sh").read_text()
    assert "build_loopres_route" in bump and "n_layer_mem()" in bump
    assert "0040-qwen35-loopres.patch" in (ROOT / "llama-cpp-turboquant/PATCHES.md").read_text()
