"""NemoChonk in the upstream `nemochonk` layout (patch 0048, ported from llama.cpp PR 35028 + the
single-file MTP loader of PR 35052): the patch is carried and guarded next to 0047 (`mistral5`), both
architectures are listed as loadable, and the runtime sizes the recurrent state and KV cache from the
standard GGUF keys."""
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from localcode.runtime import LocalCodeRuntimeGateway, RuntimeConfig

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches" / "0048-nemochonk.patch"
# NemoChonk Nano as published: 40 blocks, 8 of them NoPE MQA (one KV head), the rest Gated DeltaProduct
KV_HEADS = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
            0, 0, 0, 1, 0, 0, 0]


def _s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _u32(v: int) -> bytes:
    return struct.pack("<I", v)


def _arr(values: list[int]) -> bytes:
    return _u32(4) + struct.pack("<Q", len(values)) + b"".join(_u32(v) for v in values)


def _header(tmp_path, mtp=False) -> Path:
    heads = KV_HEADS + ([1] if mtp else [])
    kv = [
        (_s("general.architecture"), 8, _s("nemochonk")),
        (_s("nemochonk.block_count"), 4, _u32(len(heads))),
        (_s("nemochonk.embedding_length"), 4, _u32(3072)),
        (_s("nemochonk.attention.head_count"), 4, _u32(16)),
        (_s("nemochonk.attention.head_count_kv"), 9, _arr(heads)),
        (_s("nemochonk.attention.key_length"), 4, _u32(256)),
        (_s("nemochonk.attention.value_length"), 4, _u32(256)),
        (_s("nemochonk.ssm.conv_kernel"), 4, _u32(4)),
        (_s("nemochonk.ssm.group_count"), 4, _u32(24)),
        (_s("nemochonk.ssm.state_size"), 4, _u32(128)),
        (_s("nemochonk.ssm.time_step_rank"), 4, _u32(24)),
        (_s("nemochonk.ssm.inner_size"), 4, _u32(1536)),
        (_s("tokenizer.chat_template"), 8, _s("{{ messages }}")),
    ]
    if mtp:
        kv.append((_s("nemochonk.nextn_predict_layers"), 4, _u32(1)))
    body = b"".join(k + _u32(t) + v for k, t, v in kv)
    # the runtime counts an MTP head only when its tensors are in the file
    tensors = [_s("blk.40.nextn.eh_proj.weight") + _u32(2) + struct.pack("<QQ", 6144, 3072) + _u32(0)
               + struct.pack("<Q", 0)] if mtp else []
    p = tmp_path / ("nc-mtp.gguf" if mtp else "nc.gguf")
    p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + body + b"".join(tensors))
    return p


@pytest.mark.parametrize("mtp", [False, True])
def test_cache_and_state_come_from_the_standard_keys(tmp_path, mtp):
    g = LocalCodeRuntimeGateway(RuntimeConfig())
    meta = g._gguf_kv_meta(str(_header(tmp_path, mtp)))
    assert meta["architecture"] == "nemochonk"
    assert meta["n_mtp_layers"] == (1 if mtp else 0)
    # the 8 trunk attention blocks keep one 256-wide KV head each (the MTP block's cache is the draft context's)
    assert meta["layers"][:8] == [(1, 256, 256, False)] * 8
    # 32 GDP blocks: a 128x128 state per head and the conv tail of q, 3 keys and 3 values, f32
    per_block = 128 * 128 * 24 + 3 * (24 * 128 + 3 * (24 * 128 + 1536))
    assert meta["recurrent_state_bytes"] == 32 * per_block * 4
    assert meta["has_chat_template"] is True


def test_the_gguf_template_is_used_as_shipped(tmp_path):
    cmd = LocalCodeRuntimeGateway(RuntimeConfig()).llama_server_command(str(_header(tmp_path)), 8081)
    assert "--chat-template-file" not in cmd


def test_both_architectures_are_loadable():
    archs = json.loads((ROOT / "src/localcode/catalog/llama_support.json").read_text())["archs"]
    assert "nemochonk" in archs and "mistral5" in archs


def test_patch_is_recorded_and_guarded():
    text = PATCH.read_text()
    files = set(re.findall(r"^diff --git a/(\S+)", text, re.M))
    for f in ("src/models/nemochonk.cpp", "src/llama-model.cpp", "src/llama-arch.cpp", "src/llama-graph.cpp",
              "src/llama-context.cpp", "tools/mtmd/mtmd-image.cpp"):
        assert f in files
    assert text.isascii()
    # single-file MTP (PR 35052): the head loads from the target GGUF when it carries one
    assert "nextn_flags(ml)" in text
    bump = (ROOT / "scripts/bump_upstream.sh").read_text()
    assert "LLM_ARCH_NEMOCHONK" in bump and "src/models/nemochonk.cpp" in bump
    assert "0048-nemochonk.patch" in (ROOT / "llama-cpp-turboquant/PATCHES.md").read_text()


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
@pytest.mark.parametrize("name", ["0047-mistral5.patch", "0048-nemochonk.patch"])
def test_vendored_tree_carries_each_patch_on_its_own(name):
    # 0048 keeps off the lines 0047 edits, so either reverses alone and the two rebase independently
    r = subprocess.run(["git", "apply", "--check", "-R", "--directory=llama-cpp-turboquant", str(ROOT / "patches" / name)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
