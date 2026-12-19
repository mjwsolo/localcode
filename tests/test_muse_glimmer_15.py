"""Muse Glimmer 1.5: Unsloth's files, its own drafter and projector, and the server support it needs."""
from pathlib import Path

from localcode import models_catalog as mc
from localcode.fit import fit
from localcode.ui import server_cmd

ROOT = Path(__file__).resolve().parents[1]
REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"


def test_catalog_entries_are_pinned_and_do_not_replace_1_0():
    group = next(g for g in mc.MODEL_GROUPS if g.key == "muse-glimmer-1.5-30b")
    assert group.hf_repo == REPO and group.section == "official" and group.supports_vision
    for key, size in (("muse-glimmer-1.5", 15686273120), ("muse-glimmer-1.5-q8", 29612982336)):
        c = mc.by_key(key)
        assert c.hf_repo == REPO and c.size_bytes == size and len(c.sha256) == 64 and len(c.revision) == 40
        assert c.drafter is mc.DRAFTER_MUSE_15 is group.drafter
        assert c.mmproj_filename == "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
        assert c.reasoning_control == "always" and not mc._auto_recommendable(c)
        assert mc._catalog_group_for_filename(c.filename) is group
    old = mc.by_key("muse-glimmer")
    assert old.drafter is mc.DRAFTER_MUSE and "1.5" not in old.filename + old.mmproj_filename
    q4 = mc.by_key("muse-glimmer-1.5")
    assert fit(mc.footprint_gb(q4.size_gb, q4), 48, q4.filename) == "fits"


def test_always_reasons_so_no_thinking_cut_is_sent(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCALCODE_INTERNAL_THINKING_MODE", raising=False)
    cmd = server_cmd.server_command(str(tmp_path / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"), 18999)
    assert "--reasoning" not in cmd and "--reasoning-budget" not in cmd


def test_bundled_server_knows_the_1_5_image_encoder():
    """The 1.5 projector type is upstream PR 35153, carried as patch 0050 until the pin moves past it."""
    assert (ROOT / "patches" / "0050-muse-glimmer-1.5-vision.patch").is_file()
    assert "muse-glimmer-1.5" in (ROOT / "llama-cpp-turboquant/tools/mtmd/mtmd-impl.h").read_text()
    assert b"muse-glimmer-1.5" in (ROOT / "src/localcode/bin/llama-server").read_bytes()
