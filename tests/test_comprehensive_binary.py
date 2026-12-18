"""Guard the bundled binaries (`llama-server`, `localcode-ui`) actually work when shipped.

Regression context: a rebuild once shipped a *dynamically linked* binary whose
`@rpath/libmtmd.0.dylib` etc. pointed at a local build dir that isn't in the
wheel — so the model server died with `dyld: Library not loaded` (E1001). The
`otool -L` self-containment check below catches exactly that class of bug and is
environment-independent, so it's the real guard.

macOS-only: the bundled binary is an Apple-Silicon static build; there is no
Linux build to exec on the Linux CI legs.
"""
from __future__ import annotations

import platform
import re
import os
import subprocess
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import localcode

pytestmark = pytest.mark.skipif(
    platform.system() != "Darwin",
    reason="bundled llama-server is an Apple-Silicon binary; no Linux build to exec",
)

BIN_DIR = Path(localcode.__file__).parent / "bin"
BINARIES = ["llama-server", "localcode-ui"]
# Every shipped binary must load on macOS 13 (Ventura) or newer: the oldest
# macOS that runs on every Apple-Silicon Mac we support. A binary built on a
# newer SDK without a deployment target silently ships a higher `minos` and
# fails with a dyld error on older machines (0.3.71 shipped llama-server with
# minos 26.0). This is a hard failure, not a skip.
MAX_MINOS = (13, 0)


def _binary_minos(path: Path) -> tuple[int, ...] | None:
    """The binary's minimum macOS (LC_BUILD_VERSION `minos`), e.g. (13, 0)."""
    out = subprocess.run(
        ["otool", "-l", str(path)], capture_output=True, text=True, timeout=30, check=False,
    ).stdout
    m = re.search(r"minos (\d+(?:\.\d+)*)", out)
    return tuple(int(x) for x in m.group(1).split(".")) if m else None


@pytest.fixture(scope="module", params=BINARIES)
def binary(request) -> Path:
    path = BIN_DIR / request.param
    if not path.is_file():
        pytest.skip(f"no bundled binary at {path} (dev checkout without it)")
    return path


def test_bundled_binary_is_arm64(binary: Path):
    out = subprocess.run(["file", str(binary)], capture_output=True, text=True, timeout=30, check=False).stdout
    assert "Mach-O 64-bit executable arm64" in out, out


def test_bundled_binary_is_self_contained(binary: Path):
    """No `@rpath` dylibs and no Homebrew/local paths — the binary must depend only
    on system frameworks so it runs on any Apple-Silicon Mac, not just the build
    host. This is the check that would have caught the E1001 shared-libs regression."""
    out = subprocess.run(
        ["otool", "-L", str(binary)], capture_output=True, text=True, timeout=30, check=False,
    ).stdout
    offenders = [
        ln.strip()
        for ln in out.splitlines()[1:]
        if "@rpath/" in ln or "/opt/homebrew" in ln or "/usr/local/" in ln
    ]
    assert not offenders, "bundled binary has non-system dependencies:\n" + "\n".join(offenders)


def test_bundled_binary_targets_macos_13(binary: Path):
    minos = _binary_minos(binary)
    assert minos is not None, "no LC_BUILD_VERSION minos found"
    assert minos <= MAX_MINOS, (
        f"{binary.name} requires macOS {'.'.join(map(str, minos))}; ship with "
        f"CMAKE_OSX_DEPLOYMENT_TARGET / a deployment target of {MAX_MINOS[0]}.{MAX_MINOS[1]}"
    )


# Paths that upstream toolchains bake into their artifacts (bun's own CI,
# cargo registries, zig's libcxx, GitHub's hosted tool cache). Not ours.
TOOLCHAIN_PATH_MARKERS = (
    "/.cargo/", "/.rustup/", "/_work/", "/work/_temp/", "buildkite", "/webkit-release/",
    "/opentui/", "/bun/bun/", "/target/aarch64-apple-darwin/", "/hostedtoolcache/",
)
CI_USER_NAMES = {"runner"}
_HOME_PATH = re.compile(r"/(?:Users|home)/([^/\s\"']+)/")


def test_bundled_binary_embeds_no_developer_path(binary: Path):
    """A build from a developer checkout leaks the developer's home path into
    the binary (__FILE__ in asserts; bundled JS keeps __dirname). Build with
    -ffile-prefix-map (llama-server) and from a neutral path
    (scripts/build_ui_binary.sh). A leak is a home path of a real user: the
    CI user name and upstream toolchain paths are ignored."""
    out = subprocess.run(["strings", "-n", "12", str(binary)], capture_output=True, text=True, timeout=120, check=False).stdout
    placeholders = {"X", "you", "me", "user", "name", "username"}
    leaks = set()
    for ln in out.splitlines():
        if any(m in ln for m in TOOLCHAIN_PATH_MARKERS):
            continue
        for name in _HOME_PATH.findall(ln):
            if name in CI_USER_NAMES or name in placeholders or len(name) < 2:
                continue
            leaks.add(ln.strip()[:160])
    assert not leaks, "developer paths embedded:\n" + "\n".join(sorted(leaks)[:5])


# Launching the server binary on a hosted macOS runner can take minutes, every
# time: the Metal backend probes a VM with no GPU and the unsigned 16 MB file is
# scanned on exec. That is runner cost, not a product defect, so the check that
# the binary runs at all gets a long budget; launch speed is asserted only on
# real hardware (below), where it is what users experience.
FIRST_LAUNCH_TIMEOUT_S = 600


def _version(path: Path, timeout: int = FIRST_LAUNCH_TIMEOUT_S) -> subprocess.CompletedProcess:
    return subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=timeout, check=False)


@pytest.mark.timeout(FIRST_LAUNCH_TIMEOUT_S + 30)
def test_bundled_binary_loads_and_runs(binary: Path):
    """`--version` exits 0 — i.e. dyld resolves every linked symbol."""
    proc = _version(binary)
    assert proc.returncode == 0, (
        f"bundled {binary.name} failed to run (rc={proc.returncode}).\n{proc.stderr[-800:]}"
    )


@pytest.mark.timeout(FIRST_LAUNCH_TIMEOUT_S + 30)
def test_ui_binary_version_matches_package():
    """The runtime footer shows the binary's version; it must be the same
    release as the wheel (X.Y.Z). Pre-release suffixes may differ so an alpha
    bump does not force a rebuild of the 98 MB binary."""
    path = BIN_DIR / "localcode-ui"
    if not path.is_file():
        pytest.skip("no bundled UI binary")
    # conftest loads src/ from this checkout even in an environment containing
    # an older installed distribution. Compare the bundled file to its own manifest.
    manifest = Path(__file__).resolve().parents[1] / "pyproject.toml"
    version = tomllib.loads(manifest.read_text())["project"]["version"]
    # Same major.minor: a Python-only patch release must not force a rebuild of
    # the 98 MB binary; a fork change bumps FORK_COMMIT and rebuilds anyway.
    want = re.match(r"\d+\.\d+", version).group(0)
    out = _version(path).stdout.strip()
    # The runtime prints "localcode vX.Y.Z".
    reported = re.fullmatch(r"(?:localcode v)?(\d+\.\d+\.\S+)", out)
    assert reported and reported.group(1).startswith(want + "."), f"UI binary reports {out!r}, package is {version!r}; rebuild with scripts/build_ui_binary.sh"


@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") == "true", reason="hosted macOS VMs launch the binary in minutes; speed is measured on real hardware")
def test_bundled_binary_second_launch_is_fast(binary: Path):
    """On real hardware a second `--version` answers in seconds: that is what
    users see at every launch."""
    _version(binary)
    proc = _version(binary, timeout=30)
    assert proc.returncode == 0, proc.stderr[-400:]


def test_turbo2_keys_fall_back_to_q8_0():
    """turbo2 is a value-only cache type; as the key type the launcher uses q8_0."""
    from localcode.config import RuntimeConfig
    from localcode.runtime import LocalCodeRuntimeGateway

    cfg = RuntimeConfig(kv_cache_type_k="turbo2", kv_cache_type_v="turbo2")
    cmd = LocalCodeRuntimeGateway(cfg).llama_server_command("/path/model.gguf", 8081)
    assert cmd[cmd.index("--cache-type-k") + 1] == "q8_0"
    assert cmd[cmd.index("--cache-type-v") + 1] == "turbo2"


def test_catalog_drafter_is_launched_only_when_its_file_is_complete(tmp_path, monkeypatch):
    """The drafter that ships with a model is passed as --model-draft with its
    spec type; a missing or truncated file means no speculation, never a
    failed launch. DFlash has a measured limit independent of MTP."""
    import os
    from localcode import models_catalog as mc
    from localcode.config import RuntimeConfig
    from localcode.runtime import LocalCodeRuntimeGateway

    monkeypatch.setattr(mc, "model_dir", lambda: tmp_path)
    g = LocalCodeRuntimeGateway(RuntimeConfig())
    gemma = mc.by_key("gemma-12b"); qwen = mc.by_key("qwen")
    cmd = g.llama_server_command(str(tmp_path / gemma.filename), 8081)
    assert "--spec-type" not in cmd and "--model-draft" not in cmd
    (tmp_path / gemma.drafter.filename).write_bytes(b"x" * 10)  # truncated
    cmd = g.llama_server_command(str(tmp_path / gemma.filename), 8081)
    assert "--model-draft" not in cmd
    # complete (size matches; the launcher does not hash at every launch)
    f = tmp_path / gemma.drafter.filename
    os.truncate(f, gemma.drafter.size_bytes)  # sparse file of the exact size
    cmd = g.llama_server_command(str(tmp_path / gemma.filename), 8081)
    assert cmd[cmd.index("--model-draft") + 1] == str(f)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp,ngram-mod"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "4"
    assert "--spec-ngram-mod-n-max" not in cmd  # keep the verified 64-token copy-draft default
    f = tmp_path / qwen.drafter.filename
    f.write_bytes(b"\0"); os.truncate(f, qwen.drafter.size_bytes)
    cmd = g.llama_server_command(str(tmp_path / qwen.filename), 8081)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dflash,ngram-mod"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "7"
    assert "--spec-ngram-mod-n-max" not in cmd
    qwen4 = mc.by_key("qwen4")
    f = tmp_path / qwen4.drafter.filename
    with f.open("wb") as out:
        out.truncate(qwen4.drafter.size_bytes)
    cmd = g.llama_server_command(str(tmp_path / qwen4.filename), 8081)
    assert cmd[cmd.index("--model-draft") + 1] == str(f)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp,ngram-mod"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "4"
    assert "--spec-ngram-mod-n-max" not in cmd
    # opt-out switches both kinds off
    g0 = LocalCodeRuntimeGateway(RuntimeConfig(llama_cpp_mtp_draft=0))
    assert "--model-draft" not in g0.llama_server_command(str(tmp_path / qwen.filename), 8081)
def _gateway_with_mtp_layers(n: int, **cfg):
    from localcode.config import RuntimeConfig
    from localcode.runtime import LocalCodeRuntimeGateway

    g = LocalCodeRuntimeGateway(RuntimeConfig(**cfg))
    g._gguf_meta_cache = {"/path/model.gguf": {
        "n_layers": 64, "n_kv_heads": 8, "head_dim": 128, "n_mtp_layers": n,
    }}
    return g


def test_mtp_head_in_gguf_enables_draft_mtp_by_default():
    """A GGUF with `nextn_predict_layers` > 0 (Qwen 3.8 27B) drafts from its
    own MTP head: lossless, no second model, ~2x decode on Apple Silicon."""
    cmd = _gateway_with_mtp_layers(1).llama_server_command("/path/model.gguf", 8081)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "4"
    assert "--draft-max" not in cmd  # removed upstream; the server rejects it


def test_no_mtp_head_means_no_speculation():
    cmd = _gateway_with_mtp_layers(0).llama_server_command("/path/model.gguf", 8081)
    assert "--spec-type" not in cmd
    assert "--spec-draft-n-max" not in cmd


def test_mtp_draft_can_be_switched_off():
    cmd = _gateway_with_mtp_layers(1, llama_cpp_mtp_draft=0).llama_server_command("/path/model.gguf", 8081)
    assert "--spec-type" not in cmd
    cmd = _gateway_with_mtp_layers(1, llama_cpp_spec_type="none").llama_server_command("/path/model.gguf", 8081)
    assert "--spec-type" not in cmd


def test_explicit_spec_type_and_draft_model_use_the_current_flag():
    cmd = _gateway_with_mtp_layers(1, llama_cpp_spec_type="ngram-mod", llama_cpp_draft_max=16
                                   ).llama_server_command("/path/model.gguf", 8081)
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert cmd[cmd.index("--spec-ngram-mod-n-max") + 1] == "16"
    assert "--draft-max" not in cmd
    cmd = _gateway_with_mtp_layers(0, llama_cpp_draft_model="/path/draft.gguf", llama_cpp_draft_max=8
                                   ).llama_server_command("/path/model.gguf", 8081)
    assert cmd[cmd.index("--model-draft") + 1] == "/path/draft.gguf"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "8"
    assert "--draft-max" not in cmd


def test_mtp_layers_read_from_a_real_gguf_header(tmp_path):
    """The metadata reader picks up `<arch>.nextn_predict_layers`."""
    import struct
    from localcode.config import RuntimeConfig
    from localcode.runtime import LocalCodeRuntimeGateway

    def _s(v: str) -> bytes:
        b = v.encode()
        return struct.pack("<Q", len(b)) + b

    def _u32(k: str, v: int) -> bytes:
        return _s(k) + struct.pack("<I", 4) + struct.pack("<I", v)

    kv = [
        _u32("qwen35.block_count", 64),
        _u32("qwen35.attention.head_count", 32),
        _u32("qwen35.attention.head_count_kv", 8),
        _u32("qwen35.attention.key_length", 128),
        _u32("qwen35.nextn_predict_layers", 1),
    ]
    def _tensor(name: str) -> bytes:
        return _s(name) + struct.pack("<I", 1) + struct.pack("<Q", 16) + struct.pack("<I", 0) + struct.pack("<Q", 0)

    def _gguf(name: str, tensors: list[str]):
        p = tmp_path / name
        p.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kv))
                      + b"".join(kv) + b"".join(_tensor(t) for t in tensors))
        return p

    p = _gguf("m.gguf", ["blk.0.attn_q.weight", "blk.64.nextn.eh_proj.weight"])
    g = LocalCodeRuntimeGateway(RuntimeConfig())
    assert g._gguf_mtp_layers(str(p)) == 1
    cmd = g.llama_server_command(str(p), 8081)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    # A re-packed file that keeps the count but dropped the head's tensors: no MTP (the server would abort).
    stripped = _gguf("stripped.gguf", ["blk.0.attn_q.weight", "blk.63.ffn_down.weight"])
    assert LocalCodeRuntimeGateway(RuntimeConfig())._gguf_mtp_layers(str(stripped)) == 0


def test_inkling_drafts_only_with_installed_dspark(tmp_path, monkeypatch):
    from localcode import models_catalog as mc
    from localcode.config import RuntimeConfig
    from localcode.runtime import LocalCodeRuntimeGateway

    monkeypatch.setattr(mc, "model_dir", lambda: tmp_path)
    model = mc.by_key("inkling-2-mini")
    group = next(g for g in mc.MODEL_GROUPS if g.key == model.key)
    assert model.drafter is group.drafter
    path = model.drafter.local_path
    target = str(tmp_path / model.filename)
    g = LocalCodeRuntimeGateway(RuntimeConfig(llama_cpp_mtp_draft=6))
    path.write_bytes(b"partial")
    assert "--model-draft" not in g.llama_server_command(target)
    with path.open("wb") as f:
        f.truncate(model.drafter.size_bytes)
    cmd = g.llama_server_command(target)
    assert cmd[cmd.index("--spec-type")+1] == "draft-dspark,ngram-mod"
    assert cmd[cmd.index("--spec-draft-n-max")+1] == "3"
    assert "--spec-ngram-mod-n-max" not in cmd
    assert cmd[cmd.index("--model-draft")+1] == str(path)
    disabled = LocalCodeRuntimeGateway(RuntimeConfig(llama_cpp_mtp_draft=0))
    assert "--model-draft" not in disabled.llama_server_command(target)


# CPU instructions the oldest supported chip (M1, ARMv8.5) lacks: int8 matrix
# multiply (smmla/ummla/usmmla) and BF16 (bfmmla/bfdot/bfcvt) arrived with M2,
# SME (smstart) with M4. A server built with GGML_NATIVE=ON on a newer Mac bakes
# them into the CPU kernels, and an M1 then dies with SIGILL whenever a layer or
# an expert runs on the CPU (0.6.0rc5/rc6 shipped 284 smmla).
_POST_M1_INSTRUCTIONS = ("smmla", "ummla", "usmmla", "bfmmla", "bfdot", "bfcvt", "smstart")


def test_llama_server_runs_on_m1():
    binary = BIN_DIR / "llama-server"
    out = subprocess.run(["otool", "-tv", str(binary)], capture_output=True, text=True, check=True).stdout
    found = {op: len(re.findall(rf"\t{op}(?:\t|$)", out, re.M)) for op in _POST_M1_INSTRUCTIONS}
    found = {op: n for op, n in found.items() if n}
    assert not found, f"llama-server uses instructions an M1 lacks: {found} (build with -DGGML_NATIVE=OFF)"
