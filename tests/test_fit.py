"""The one fit rule: files plus measured run-time memory inside the GPU working set."""
import pytest

from localcode import fit as F


@pytest.fixture(autouse=True)
def emulate(monkeypatch):
    # Use the documented fractions, never the host Mac's Metal value.
    monkeypatch.setenv("LOCALCODE_RAM_GB", "16")


def test_gpu_budget_fractions():
    # 16: Metal's own value on a 16 GB M4 (macOS 15.6), measured 2026-12-17; 24: the 2/3 fraction.
    assert F.gpu_budget_gib(16) == pytest.approx(12.0)
    assert F.gpu_budget_gib(24) == pytest.approx(16.0)
    assert F.gpu_budget_gib(36) == pytest.approx(24.0)
    assert F.gpu_budget_gib(64) == pytest.approx(48.0)


def test_budget_is_in_the_unit_of_file_sizes():
    """A 16 GB Mac has 16 GiB; its 12 GiB working set is 12.88e9 bytes. File sizes are
    bytes / 1e9, so the budget compares in decimal GB (it used to compare GiB with GB)."""
    assert F.gpu_budget_gb(16) == pytest.approx(12 * 1.073741824, abs=0.01)
    assert F.gpu_budget_gb(64) == pytest.approx(48 * 1.073741824)
    assert F.ram_in_gb(16) == pytest.approx(17.18, abs=0.01)
    # Gemma 4 12B Q4 + projector (8.02 GB) + 2.2 run time = 10.22 GB: measured to fit a 16 GB
    # Mac (9.9 of 10.67 GiB used). In GiB-vs-GB it read "tight".
    assert F.fit(8.02, 16, "gemma-4-12b-it-UD-Q4_K_XL.gguf") == "fits"
    # 12.6 GB of need is inside 12.88 GB, just not with the 0.5 GB margin.
    assert F.fit(10.4, 16, "gemma-4-12b-it-UD-Q4_K_XL.gguf") == "tight"
    assert F.free_gb(8.0, 16, "gemma-4-12b-it-UD-Q4_K_XL.gguf") == pytest.approx(17.18 - 10.2, abs=0.01)


@pytest.mark.parametrize("name,files,ram,want", [
    ("gemma-4-12b-it-UD-Q4_K_XL.gguf", 7.0, 16, "fits"),      # 9.2 GB measured
    ("Qwen3.8-27B-UD-IQ2_S.gguf", 8.7, 16, "too_big"),        # 13.0 GB measured
    ("Qwen3.8-27B-UD-IQ2_S.gguf", 8.7, 24, "fits"),
    ("Qwen3.6-35B-A3B-UD-IQ2_M.gguf", 11.6, 24, "fits"),      # 13.9 GB measured
    ("Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf", 39.7, 48, "too_big"),
    ("Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf", 39.7, 64, "fits"),
    # DeepSeek V4 Flash Q2_K_XL + projector: 2.0 GB measured beyond the files.
    ("DeepSeek-V4-Flash-Vision-Exp-UD-Q2_K_XL-00001-of-00003.gguf", 97.8, 96, "too_big"),
])
def test_measured_models(name, files, ram, want):
    assert F.fit(files, ram, name) == want


def test_unmeasured_models_use_a_conservative_default():
    assert F.runtime_overhead_gb("Some-Future-Model-Q4.gguf", 10.0) == pytest.approx(6.0)


def test_emulated_128_gb_mac_uses_metal_measured_working_set(monkeypatch):
    monkeypatch.setenv("LOCALCODE_RAM_GB", "128")
    assert F.gpu_budget_gib(128) == pytest.approx(107.52)
    assert F.gpu_budget_gib(96) == pytest.approx(72.0)


def test_deepseek_v4_flash_fits_a_128_gb_mac(monkeypatch):
    monkeypatch.setenv("LOCALCODE_RAM_GB", "128")
    name = "DeepSeek-V4-Flash-Vision-Exp-UD-Q2_K_XL-00001-of-00003.gguf"
    assert F.fit(96.83 + 0.93, 128, name) == "fits"
    assert F.fit(114.39 + 0.93, 128, name) == "too_big"   # UD-IQ3_S


def test_overhead_is_independent_of_quant_for_measured_models():
    for name, overhead in [("Qwen3.8-27B", 4.5), ("DeepSeek-V4.1-Flash-1214", 6.0)]:
        assert F.runtime_overhead_gb(name, 8) == F.runtime_overhead_gb(name, 120) == overhead


def test_qwen38_longer_context_includes_mtp_kv():
    model = "Qwen3.8-27B-UD-Q8_K_XL.gguf"
    assert F.fit(32.4, 48, model) == "tight"
    assert F.fit(32.4, 64, model) == "fits"
    assert F.free_gb(32.4, 48, model) == pytest.approx(F.ram_in_gb(48) - 32.4 - 4.5 - 32768*38912/1e9)
