"""Shared pytest fixtures for the LocalCode test suite."""
from __future__ import annotations

import os
import subprocess
import socket
import errno
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Ensure src is importable
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# The supervisor resolves its run directory (logs, auth, warm-up captures) at
# import time. Point it at a throwaway directory before anything imports it, so
# tests never write into the user's real supervisor.log.
if "LOCALCODE_AGENT_RUN_DIR" not in os.environ:
    import tempfile
    os.environ["LOCALCODE_AGENT_RUN_DIR"] = tempfile.mkdtemp(prefix="localcode-test-run-")

# Saved chat states (localcode.prompt_cache) go to a throwaway folder too, never the user's data dir.
import tempfile as _tempfile
import localcode.prompt_cache as _prompt_cache
_prompt_cache.real_cache_root = _prompt_cache.cache_root
_prompt_cache_dir = Path(_tempfile.mkdtemp(prefix="localcode-test-prompt-cache-"))
_prompt_cache.cache_root = lambda: _prompt_cache_dir

# Memory measurements (localcode.mem_profile) too: a measurement on the developer's Mac must not
# change the fit verdicts the tests expect.
import localcode.mem_profile as _mem_profile
_mem_profile_dir = Path(_tempfile.mkdtemp(prefix="localcode-test-mem-profile-"))
_mem_profile._cache_dir = lambda: _mem_profile_dir

from localcode.config import (
    AppConfig,
    LoggingConfig,
    RuntimeConfig,
    SafetyConfig,
    UIConfig,
)
from localcode.runtime import LocalCodeRuntimeGateway


@pytest.fixture
def tmp_repo(tmp_path: Path) -> Path:
    """Create a temporary git repository with a few Python files."""
    repo = tmp_path / "test_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, capture_output=True, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@test.com"],
        cwd=repo, capture_output=True, check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=repo, capture_output=True, check=True,
    )
    # Create some files
    (repo / "main.py").write_text("def hello():\n    return 'world'\n")
    (repo / "utils.py").write_text("import os\n\ndef get_cwd():\n    return os.getcwd()\n")
    (repo / "sub").mkdir()
    (repo / "sub" / "module.py").write_text("class Foo:\n    pass\n")
    # Initial commit
    subprocess.run(["git", "add", "."], cwd=repo, capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=repo, capture_output=True, check=True,
    )
    return repo


_DOWNLOAD_TARGETS = {"_download_worker", "_resume_worker", "_select_worker", "_run_download", "_warmup_worker"}


@pytest.fixture(autouse=True)
def _no_real_projector_downloads(monkeypatch, request):
    """Image support now downloads with a vision model: no test may fetch a real projector from Hugging Face. A test
    of download_mmproj itself (with its own fake transport) opts out with @pytest.mark.projector_download."""
    if request.node.get_closest_marker("projector_download"):
        return
    from localcode import bootstrap
    monkeypatch.setattr(bootstrap, "download_mmproj", lambda choice, on_progress=None, cancel_event=None: (False, "no downloads in tests"))


@pytest.fixture(autouse=True)
def _plain_disk_space(monkeypatch, request):
    """Free-space checks read macOS's purgeable-inclusive figure; tests that fake
    shutil.disk_usage must see exactly the number they set."""
    if request.node.get_closest_marker("real_disk_space"):
        return
    from localcode import disk_space
    monkeypatch.setattr(disk_space, "_important_usage", lambda path: None)


@pytest.fixture(autouse=True)
def _no_installed_plugins(monkeypatch, tmp_path_factory):
    """Plugins (/plugins) are per machine: a Mac with computer use installed must not change what
    the agent config tests see. Tests start with none installed; tests/test_addons.py installs its own."""
    from localcode import addons
    empty = tmp_path_factory.mktemp("plugins")
    monkeypatch.setattr(addons, "addons_dir", lambda: empty)


@pytest.fixture(autouse=True)
def _join_download_threads():
    """Wait for download/select worker threads a test started.

    Those workers are daemon threads that call bootstrap download helpers. One
    that outlives its test can reach a later test's monkeypatched
    ``bootstrap._download_parallel`` and record a download that test never
    asked for. Joining them at teardown keeps every test's patches its own.
    """
    import threading

    before = set(threading.enumerate())
    yield
    for t in threading.enumerate():
        target = getattr(t, "_target", None)
        if t in before or t is threading.current_thread() or target is None:
            continue
        if getattr(target, "__name__", "") in _DOWNLOAD_TARGETS:
            t.join(timeout=15)


@pytest.fixture
def mock_config(tmp_path: Path) -> AppConfig:
    """Return an AppConfig with sensible test defaults, using a temp LOCALCODE_HOME."""
    gem_home = tmp_path / "gem_home"
    gem_home.mkdir()
    os.environ["LOCALCODE_HOME"] = str(gem_home)
    config = AppConfig(
        runtime=RuntimeConfig(
            provider="llama_cpp",
            base_url="http://localhost:9999",
            profile="e4b",
            model="test-model",
            mode="fast",
            temperature=0.1,
            max_context_chars=8000,
            llama_cpp_binary="/usr/local/bin/llama-server",
            kv_cache_type_k="q8_0",
            kv_cache_type_v="turbo4",
            laptop_26b_runtime_mode="speed",
        ),
        ui=UIConfig(),
        safety=SafetyConfig(),
        logging=LoggingConfig(),
    )
    yield config
    os.environ.pop("LOCALCODE_HOME", None)


@pytest.fixture
def mock_runtime(mock_config: AppConfig) -> LocalCodeRuntimeGateway:
    """Return a LocalCodeRuntimeGateway that does not need a real server.

    HTTP calls are replaced with a MagicMock so no network I/O occurs.
    """
    gw = LocalCodeRuntimeGateway(mock_config.runtime)
    gw._client = MagicMock()
    return gw


@pytest.fixture
def loopback_listener():
    """Require real loopback I/O; never swallow application/test failures."""
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            probe.listen(1)
    except OSError as error:
        if error.errno not in (errno.EPERM, errno.EACCES):
            raise
        if os.environ.get("LOCALCODE_REQUIRE_INTEGRATION") == "1":
            pytest.fail("this runner denies loopback listeners; integration coverage is required")
        pytest.skip("runner denies loopback listeners (EPERM/EACCES); requires unrestricted integration run")


@pytest.fixture
def process_inspection():
    """Check the process-inspection capability before starting child processes."""
    try:
        probe = subprocess.run(["ps", "-o", "pid=", "-p", str(os.getpid())],
                               capture_output=True, text=True, check=False)
    except PermissionError:
        probe = None
    if probe is not None and probe.returncode == 0:
        return
    if probe is not None and not any(reason in probe.stderr.lower() for reason in ("operation not permitted", "permission denied")):
        pytest.fail(f"process inspection probe failed: {probe.stderr}")
    if os.environ.get("LOCALCODE_REQUIRE_INTEGRATION") == "1":
        pytest.fail("process inspection is unavailable; integration coverage is required")
    pytest.skip("runner denies process inspection; requires unrestricted integration run")


@pytest.fixture(autouse=True)
def _read_the_chip_again():
    """The chip is read once per process; a test that fakes another Mac must not meet or leave a kept one."""
    from localcode.chip import _this_chip
    _this_chip.cache_clear()
    yield
    _this_chip.cache_clear()
