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

    with pytest.raises(FileExistsError):
        head.extract(fetch, dest)
    assert dest.read_bytes() == b"old"
    dest.unlink()
    ranges.clear()
    head.extract(fetch, dest)
    assert ranges == [(0, 3), (96, 100)]
    assert dest.read_bytes() == b"okdata"


def test_attach_only_verified_trunk_with_room_for_all_context(tmp_path, monkeypatch):
    from localcode.config import RuntimeConfig
    from localcode import bootstrap

    model = tmp_path / head.TARGET
    model.write_bytes(b"model")
    shard = tmp_path / head.HEAD_FILE
    monkeypatch.setattr(head, "HEAD_SIZE", 4)
    monkeypatch.setattr(head, "TARGET_SIZE", 5)
    monkeypatch.setattr(head, "HEAD_SHA256", hashlib.sha256(b"head").hexdigest())
    monkeypatch.setattr(head, "TARGET_SHA256", hashlib.sha256(b"model").hexdigest())
    monkeypatch.setattr(bootstrap, "_verified_cache_path", lambda: tmp_path / "hash.json")
    cmd = ["--ctx-size", "131072"]
    meta = dict(architecture="qwen35", n_mtp_layers=0, n_layers=64, head_dim=256,
                value_head_dim=256, n_kv_heads=4)
    budget = 4 + 131072 * 4096
    cfg = RuntimeConfig()
    assert not head.attach(cmd, model, cfg, meta, budget)
    shard.write_bytes(b"fake")
    assert not head.attach(cmd, model, cfg, meta, budget)
    shard.write_bytes(b"head")
    assert not head.attach(cmd, model, cfg, meta, budget - 1)
    assert not head.attach(cmd, model, cfg, dict(meta, n_mtp_layers=1), budget)
    assert not head.attach(cmd, model, RuntimeConfig(llama_cpp_spec_type="none"), meta, budget)
    for flag in ("--shard", "--override-kv", "--spec-type", "--n-cpu-moe", "--model-draft"):
        assert not head.attach(cmd + [flag, "1"], model, cfg, meta, budget)
    assert cmd == ["--ctx-size", "131072"]
    assert head.attach(cmd, model, cfg, meta, budget)
    assert cmd[cmd.index("--shard") + 1] == str(shard)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp,ngram-mod"
    assert not head.attach(cmd, model, cfg, meta, budget)


def test_local_donor_upgrade(tmp_path, monkeypatch):
    from threading import Event
    from types import SimpleNamespace
    from localcode import bootstrap, config, models_catalog

    model = tmp_path / head.TARGET
    donor = tmp_path / models_catalog.by_key("qwen38").filename
    dest = tmp_path / head.HEAD_FILE
    cancel = Event()
    model.write_bytes(b"model")
    donor.write_bytes(b"hdr" + b"_" * 93 + b"data")
    for key, value in dict(TARGET_SIZE=5, TARGET_SHA256=hashlib.sha256(b"model").hexdigest(),
                           DATA_START=3, DONOR_SIZE=100, HEAD_START=96, HEAD_SIZE=6,
                           HEAD_SHA256=hashlib.sha256(b"okdata").hexdigest()).items():
        monkeypatch.setattr(head, key, value)
    monkeypatch.setattr(head, "_header", lambda metadata: b"ok")
    monkeypatch.setattr(bootstrap, "_verified_cache_path", lambda: tmp_path / "hash.json")
    monkeypatch.setattr(config, "load_config", lambda: SimpleNamespace(runtime=config.RuntimeConfig()))
    monkeypatch.setattr(head.shutil, "disk_usage", lambda _: SimpleNamespace(free=1 << 30))
    head.prepare_local(model, tmp_path, 128, [], cancel)
    assert not dest.exists()
    monkeypatch.setattr(head.shutil, "disk_usage", lambda _: SimpleNamespace(free=5 << 30))
    head.prepare_local(model, tmp_path, 128, [], cancel)
    assert dest.read_bytes() == b"okdata"
    dest.write_bytes(b"my head")
    head.prepare_local(model, tmp_path, 128, [], cancel)
    assert dest.read_bytes() == b"my head"
