"""NemoChonk Nano (Mistral 5): patch 0047 is carried and guarded, the catalog entry is pinned and never a
default, and the runtime sizes its cache from the block pattern, supplies the chat template and runs
its native MTP head with the measured draft length."""
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from localcode.runtime import LocalCodeRuntimeGateway, RuntimeConfig, mistral5_blocks

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches" / "0047-mistral5.patch"
PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def _s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _header(tmp_path, with_template=False) -> Path:
    kv = [
        (_s("general.architecture"), 8, _s("mistral5")),
        (_s("mistral5.hybrid_layer_pattern"), 8, _s(PATTERN)),
        (_s("mistral5.block_count"), 4, struct.pack("<I", 44)),
        (_s("mistral5.embedding_length"), 4, struct.pack("<I", 3072)),
        (_s("mistral5.attention.head_count"), 4, struct.pack("<I", 16)),
        (_s("mistral5.attention.head_count_kv"), 4, struct.pack("<I", 1)),
        (_s("mistral5.attention.key_length"), 4, struct.pack("<I", 256)),
        (_s("mistral5.attention.value_length"), 4, struct.pack("<I", 256)),
        (_s("mistral5.gdp.qk_head_count"), 4, struct.pack("<I", 24)),
        (_s("mistral5.gdp.v_head_count"), 4, struct.pack("<I", 24)),
        (_s("mistral5.gdp.qk_head_dim"), 4, struct.pack("<I", 128)),
        (_s("mistral5.gdp.v_head_dim"), 4, struct.pack("<I", 64)),
        (_s("mistral5.gdp.conv_kernel"), 4, struct.pack("<I", 4)),
        (_s("mistral5.gdp.num_householder"), 4, struct.pack("<I", 3)),
        (_s("mistral5.nextn_predict_layers"), 4, struct.pack("<I", 1)),
    ]
    if with_template:
        kv.append((_s("tokenizer.chat_template"), 8, _s("{{ messages }}")))
    body = b"".join(k + struct.pack("<I", t) + v for k, t, v in kv)
    # One tensor of the built-in MTP head, as the ds4 GGUF names it (mtp.<name>).
    tensors = _s("mtp.enorm.weight") + struct.pack("<I", 1) + struct.pack("<Q", 3072) + struct.pack("<I", 0) + struct.pack("<Q", 0)
    p = tmp_path / ("t.gguf" if with_template else "NemoChonk-Nano-test.gguf")
    p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv)) + body + tensors)
    return p


def test_block_pattern_parses_into_44_blocks():
    blocks = mistral5_blocks(PATTERN)
    assert len(blocks) == 44
    assert blocks.count("*") == 8 and blocks.count("M") == 32 and blocks.count("-") == 4
    assert mistral5_blocks("") == [] and mistral5_blocks("MXE") == []


def test_cache_and_state_come_from_the_pattern_and_mtp_is_on(tmp_path):
    g = LocalCodeRuntimeGateway(RuntimeConfig())
    meta = g._gguf_kv_meta(str(_header(tmp_path)))
    assert meta["architecture"] == "mistral5"
    # only the 8 attention blocks keep a cache, one 256-wide KV head each
    assert meta["layers"] == [(1, 256, 256, False)] * 8
    # 32 GDP blocks: a 128x128 state per value head plus the conv tail of q, k (x3) and v (x3), f32
    assert meta["recurrent_state_bytes"] == 32 * (128 * 128 * 24 + 3 * (24 * 128 * 4 + 24 * 64 * 3)) * 4
    # the built-in MTP head drives draft-mtp
    assert meta["n_mtp_layers"] == 1 and g._gguf_mtp_layers(str(_header(tmp_path))) == 1
    assert meta["has_chat_template"] is False


def test_server_command_supplies_the_packaged_template_only_when_the_gguf_has_none(tmp_path):
    g = LocalCodeRuntimeGateway(RuntimeConfig())
    bare = _header(tmp_path)
    cmd = g.llama_server_command(str(bare), 8081)
    template = Path(cmd[cmd.index("--chat-template-file") + 1])
    assert template.name == "mistral5.jinja" and template.is_file()
    text = template.read_text()
    assert "[MODEL_SETTINGS]" in text and "[TOOL_CALLS]" in text and "[ARGS]" in text and "[CALL_ID]" not in text
    with_template = _header(tmp_path, with_template=True)
    assert "--chat-template-file" not in g.llama_server_command(str(with_template), 8081)


def test_server_command_drafts_two_tokens_from_the_built_in_mtp_head(tmp_path):
    g = LocalCodeRuntimeGateway(RuntimeConfig())
    cmd = g.llama_server_command(str(_header(tmp_path)), 8081)
    # ngram-mod lowers measured speed on both fresh code and rewrites for Nano.
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "2"


def test_catalog_entry_is_pinned_and_never_a_default():
    from localcode import models_catalog as mc
    from localcode.fit import fit
    c = mc.by_key("nemochonk-nano")
    assert c.architecture == "mistral5" and c.revision == mc.NEMOCHONK_NANO_REVISION
    assert len(c.sha256) == 64 and c.size_bytes == 55168915968
    assert not mc._auto_recommendable(c) and not c.supports_vision
    for ram in (16, 24, 32, 48, 64, 96, 128):
        assert mc.recommend(ram).key != "nemochonk-nano"
    assert fit(mc.footprint_gb(c.size_gb, c), 64, c.filename) == "too_big"
    assert fit(mc.footprint_gb(c.size_gb, c), 96, c.filename) == "fits"
    assert "\u2014" not in mc.NEMOCHONK_NANO_NOTES


def test_patch_is_recorded_and_guarded():
    text = PATCH.read_text()
    files = set(re.findall(r"^diff --git a/(\S+)", text, re.M))
    for f in ("src/models/mistral5.cpp", "src/llama-model.cpp", "src/llama-vocab.cpp", "src/llama-arch.cpp"):
        assert f in files
    assert text.isascii()
    bump = (ROOT / "scripts/bump_upstream.sh").read_text()
    assert "LLM_ARCH_MISTRAL5" in bump and "bpe_ranks_from_ids" in bump
    assert "0047-mistral5.patch" in (ROOT / "llama-cpp-turboquant/PATCHES.md").read_text()


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_vendored_tree_carries_the_patch():
    r = subprocess.run(["git", "apply", "--check", "-R", "--directory=llama-cpp-turboquant", str(PATCH)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
