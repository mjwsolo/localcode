"""NemoChonk in the upstream `nemochonk` layout (llama.cpp PRs 35028 + 35052, upstream since the
2026-12-18 bump; patch 0048 carried them before): the vendored tree has it and the bump script guards
it next to 0047 (`mistral5`), both architectures are listed as loadable, and the runtime sizes the
recurrent state and KV cache from the standard GGUF keys."""
import json
import struct
from pathlib import Path

import pytest

from localcode.runtime import LocalCodeRuntimeGateway, RuntimeConfig

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "llama-cpp-turboquant"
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


def test_upstream_support_is_vendored_and_guarded():
    assert (VENDOR / "src/models/nemochonk.cpp").is_file()
    assert "LLM_ARCH_NEMOCHONK" in (VENDOR / "src/llama-model.cpp").read_text()
    # single-file MTP (PR 35052): the head loads from the target GGUF when it carries one
    assert "nextn_flags(ml)" in (VENDOR / "src/models/nemochonk.cpp").read_text()
    assert not (ROOT / "patches" / "0048-nemochonk.patch").exists()
    bump = (ROOT / "scripts/bump_upstream.sh").read_text()
    assert "LLM_ARCH_NEMOCHONK" in bump and "src/models/nemochonk.cpp" in bump
    assert "0048-nemochonk.patch" in (ROOT / "llama-cpp-turboquant/PATCHES.md").read_text()


def test_built_in_mtp_head_drafts_one_token_without_ngram(tmp_path):
    cmd = LocalCodeRuntimeGateway(RuntimeConfig()).llama_server_command(str(_header(tmp_path, True)), 8081)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "1"


def test_catalog_ships_unsloth_files_pinned_and_never_a_default():
    from localcode import models_catalog as mc
    from localcode.fit import fit
    group = next(g for g in mc.MODEL_GROUPS if g.key == "nemochonk-nano")
    assert group.hf_repo == mc.NEMOCHONK_NANO_REPO == "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"
    assert group.section == "official" and not group.community and group.architecture == "nemochonk"
    assert group.supports_vision
    expected = {
        "nemochonk-nano": ("NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", 53382844864, 53.4),
        "nemochonk-nano-q8": ("NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf", 58024759744, 58.0),
    }
    for key, (filename, size, gb) in expected.items():
        c = mc.by_key(key)
        assert (c.filename, c.size_bytes, c.size_gb) == (filename, size, gb)
        assert c.hf_repo == group.hf_repo and c.revision == mc.NEMOCHONK_NANO_REVISION and len(c.revision) == 40
        assert c.architecture == "nemochonk" and len(c.sha256) == 64
        assert c.supports_vision and c.mmproj_filename == "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
        assert sum(n for _, n in c.shards) == c.size_bytes and c.shards[0][0].endswith(c.filename)
        assert c.drafter is mc.DRAFTER_NEMOCHONK is group.drafter
        assert not mc._auto_recommendable(c)
        assert mc._catalog_group_for_filename(c.filename) is group
    # no community NemoChonk file is left in the catalog
    assert not [c for c in mc.CHOICES if "NemoChonk" in c.filename and c.hf_repo != group.hf_repo]
    for ram in (16, 24, 32, 48, 64, 96, 128):
        assert not mc.recommend(ram).key.startswith("nemochonk")
    q4 = mc.by_key("nemochonk-nano")
    assert fit(mc.footprint_gb(q4.size_gb, q4), 64, q4.filename) == "too_big"
    assert fit(mc.footprint_gb(q4.size_gb, q4), 96, q4.filename) == "fits"
    assert "\u2014" not in mc.NEMOCHONK_NANO_NOTES
