"""Measured memory per model (localcode.mem_profile) and where it feeds the fit and the window."""
import stat
import textwrap
from pathlib import Path

import pytest

from localcode import fit as F
from localcode import mem_profile as M

MIB = 1 << 20


@pytest.fixture
def cache(tmp_path, monkeypatch):
    d = tmp_path / "profiles"
    monkeypatch.setattr(M, "_cache_dir", lambda: d)
    M._supported.cache_clear()
    return d


def fake_server(tmp_path: Path, rows_lo: str, rows_hi: str, *, supports: bool = True) -> Path:
    """A stand-in llama-server: answers `fit-params --help` and prints device rows per -c."""
    script = tmp_path / "llama-server"
    calls = tmp_path / "calls.txt"
    script.write_text(textwrap.dedent(f"""\
        #!/bin/sh
        echo "$@" >> "{calls}"
        if [ "$1" != "fit-params" ] || [ "{int(supports)}" = "0" ]; then echo "error: invalid argument: $1" >&2; exit 1; fi
        if [ "$2" = "--help" ]; then echo "-fitp, --fit-print [on|off]"; exit 0; fi
        echo "llama_model_loader: noise on stdout 1 2 3"
        case "$*" in
          *"-c {M.LO_CTX} "*) printf '%s\\n' "{rows_lo}" ;;
          *) printf '%s\\n' "{rows_hi}" ;;
        esac
        """))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_parse_rows_sums_every_device_and_ignores_other_lines():
    out = "MTL0 2402 2734 517\nHost 680 0 538\n1 2 3 4\nnot a row\nload: 3 parts\n"
    assert M.parse_rows(out) == (2402 + 2734 + 517 + 680 + 0 + 538, 2402 + 680)
    assert M.parse_rows("nothing here") is None


def test_affine_fit_keeps_the_sliding_window_intercept():
    # 1000 MiB of weights, a fixed 200 MiB local cache, 0.01 MiB per token.
    lo = (1000 + 200 + int(0.01 * 4096), 1000)
    hi = (1000 + 200 + int(0.01 * 131072), 1000)
    p = M.fit(lo, hi)
    assert p.per_token == pytest.approx(0.01 * MIB, rel=0.01)
    assert p.resident == pytest.approx(1200 * MIB, rel=0.01)
    assert p.model_bytes == 1000 * MIB
    assert p.runtime_bytes(65536) == pytest.approx((200 + 0.01 * 65536) * MIB, rel=0.01)


def test_negative_slope_is_a_broken_probe():
    assert M.fit((5000, 4000), (4900, 4000)) is None


def test_measure_probes_twice_then_reads_the_cache(tmp_path, cache):
    server = fake_server(tmp_path, "MTL0 4000 100 300", "MTL0 4000 3200 500")
    model = tmp_path / "Some-Model-Q4_K_M.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 64)
    args = ("--cache-type-k", "q8_0")
    p = M.measure(model, server, args)
    assert p is not None and p.per_token > 0
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert sum("-fitp on" in c for c in calls) == 2
    assert all("--cache-type-k q8_0" in c for c in calls if "-fitp" in c)
    assert M.measure(model, server, args) == p           # cached: no third probe
    assert sum("-fitp on" in c for c in (tmp_path / "calls.txt").read_text().splitlines()) == 2
    assert M.cached(model, server, args) == p
    assert M.latest(model.name) == p
    # Another file stamp (the model was replaced) is not the same measurement.
    model.write_bytes(b"GGUF" + b"\0" * 65)
    assert M.cached(model, server, args) is None


def test_a_binary_without_the_subcommand_runs_nothing(tmp_path, cache):
    server = fake_server(tmp_path, "", "", supports=False)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    assert not M.supported(server)
    assert M.measure(model, server) is None
    assert not any("-fitp" in c for c in (tmp_path / "calls.txt").read_text().splitlines())


def test_schema_change_discards_old_entries(tmp_path, cache):
    server = fake_server(tmp_path, "MTL0 1 1 1", "MTL0 1 2 1")
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    M.measure(model, server)
    entry = next(cache.glob("*.json"))
    entry.write_text(entry.read_text().replace(f'"schema": {M.SCHEMA}', '"schema": 0'))
    assert M.cached(model, server) is None


def test_cache_args_from_the_launch_command():
    cmd = ["llama-server", "-m", "x.gguf", "--cache-type-k", "q8_0", "--cache-type-v", "turbo4", "-b", "2048", "-ub", "512", "--jinja"]
    assert M.cache_args_from_cmd(cmd) == ("--cache-type-k", "q8_0", "--cache-type-v", "turbo4", "-b", "2048", "-ub", "512")


def test_fit_uses_the_measurement_for_an_unmeasured_family(monkeypatch):
    monkeypatch.setenv("LOCALCODE_RAM_GB", "16")
    name = "Brand-New-Model-Q4_K_M.gguf"
    # Default table: 3.0 GB + 30% of 8 GB = 5.4 GB beyond the files: too big for 16 GB.
    monkeypatch.setattr(M, "latest", lambda filename: None)
    assert F.fit(8.0, 16, name) == "too_big"
    # Measured: 1.0 GB at the window this Mac gives it, plus the sidecar allowance.
    monkeypatch.setattr(M, "latest", lambda filename: M.Profile(resident=int(8e9), per_token=0.0, model_bytes=int(8e9 - 1e9)))
    assert F.measured_overhead_gb(name, 16) == pytest.approx(1.0 + F.SIDECAR_RUNTIME_GB)
    assert F.fit(8.0, 16, name) == "fits"


def test_a_footprint_measured_family_only_gets_more_careful(monkeypatch):
    monkeypatch.setenv("LOCALCODE_RAM_GB", "16")
    name = "gemma-4-12b-it-UD-Q4_K_XL.gguf"
    monkeypatch.setattr(M, "latest", lambda filename: M.Profile(resident=0, per_token=0.0, model_bytes=0))
    assert F._launch_overhead_gb(name, 8.0, 16) == pytest.approx(2.2)       # the table, not 0.6
    big = M.Profile(resident=int(12e9), per_token=0.0, model_bytes=int(8e9))
    monkeypatch.setattr(M, "latest", lambda filename: big)
    assert F._launch_overhead_gb(name, 8.0, 16) == pytest.approx(4.0 + F.SIDECAR_RUNTIME_GB)


def test_measured_window_only_lowers_the_context(monkeypatch, tmp_path):
    from localcode.config import RuntimeConfig
    from localcode.runtime import LocalCodeRuntimeGateway
    from localcode.model_config import CTX_NO_CLAMP_SENTINEL, MIN_USABLE_CTX
    monkeypatch.setenv("LOCALCODE_RAM_GB", "16")
    g = LocalCodeRuntimeGateway(RuntimeConfig())
    model = tmp_path / "Brand-New-Model-Q4_K_M.gguf"
    model.write_bytes(b"GGUF")
    monkeypatch.setattr(M, "latest", lambda filename: None)
    assert g._measured_ctx_ceiling(str(model), 16) == CTX_NO_CLAMP_SENTINEL
    # 10 GB resident, 100 KB per token: about 22K tokens of room in a 12 GiB working set.
    monkeypatch.setattr(M, "latest", lambda filename: M.Profile(resident=int(10e9), per_token=100_000.0, model_bytes=int(9e9)))
    room = (F.gpu_budget_gb(16) - F.FIT_MARGIN_GB - F.SIDECAR_RUNTIME_GB) * 1e9 - 10e9
    expected = max(MIN_USABLE_CTX, int(room / 100_000) // 2048 * 2048)
    assert g._measured_ctx_ceiling(str(model), 16) == expected
    assert expected < g._ram_ctx_ceiling(16)
    # Experts on the CPU: the measurement does not describe that launch.
    g._offloaded_bytes = 1
    assert g._measured_ctx_ceiling(str(model), 16) == CTX_NO_CLAMP_SENTINEL


def test_metal_residency_guard_uses_the_gpu_working_set(monkeypatch):
    from localcode import memory_guard
    import subprocess as sp

    class R:
        stdout = str(16 * (1 << 30))
    monkeypatch.setattr(sp, "run", lambda *a, **k: R())
    seen = []
    monkeypatch.setattr(F, "gpu_budget_gib", lambda ram: seen.append(ram) or 12.0)
    assert memory_guard.should_disable_metal_residency("/nonexistent.gguf", 65536) is False
    assert seen == [16.0]
