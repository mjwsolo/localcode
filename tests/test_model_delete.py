from pathlib import Path
from types import SimpleNamespace

from localcode.ui import supervisor as S


def make(tmp_path, current="other"):
    sup = S.Supervisor.__new__(S.Supervisor)
    sup.models_dir = tmp_path / "models"
    sup.models_dir.mkdir()
    sup.current = current
    sup.proc = SimpleNamespace(poll=lambda: None)
    sup.downloading = lambda filename=None: False
    sup._model_file_cache = None
    return sup


def files(sup, names):
    for n in names:
        (sup.models_dir / n).write_bytes(b"x" * 1000)
    sup._installed_models = lambda: {names[0]: sup.models_dir / names[0]}


def test_dry_run_sizes_every_part_and_deletes_nothing(tmp_path):
    sup = make(tmp_path)
    parts = ["M-Q4-00001-of-00002.gguf", "M-Q4-00002-of-00002.gguf"]
    files(sup, parts)
    assert sup.delete_model(parts[0], dry=True)["ok"]
    assert all((sup.models_dir / n).exists() for n in parts)
    assert sup.delete_model(parts[0])["ok"]
    assert not any((sup.models_dir / n).exists() for n in parts)


def test_the_loaded_model_is_refused(tmp_path):
    sup = make(tmp_path, current="M-Q4")
    files(sup, ["M-Q4.gguf"])
    assert "is loaded" in sup.delete_model("M-Q4.gguf")["error"]
    assert (sup.models_dir / "M-Q4.gguf").exists()


def test_another_apps_file_is_never_deleted(tmp_path):
    sup = make(tmp_path)
    other = tmp_path / "lmstudio"
    other.mkdir()
    (other / "M-Q4.gguf").write_bytes(b"x")
    (sup.models_dir / "M-Q4.gguf").symlink_to(other / "M-Q4.gguf")
    sup._installed_models = lambda: {"M-Q4.gguf": sup.models_dir / "M-Q4.gguf"}
    assert "another app" in sup.delete_model("M-Q4.gguf")["error"]
    assert (other / "M-Q4.gguf").exists()
