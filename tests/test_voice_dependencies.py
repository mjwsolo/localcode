"""Keep the native voice stack out of default installs, including on macOS."""
from pathlib import Path

from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def test_voice_dependencies_are_opt_in():
    manifest = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(manifest.read_text())["project"]
    core = {Requirement(spec).name for spec in project["dependencies"]}
    extra = {Requirement(spec).name for spec in project["optional-dependencies"]["voice"]}
    assert {"pywhispercpp", "sounddevice", "numpy", "piper-tts"} <= extra
    assert not core.intersection(extra | {"onnxruntime"})
