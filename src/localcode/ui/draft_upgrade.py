"""Backfill only pinned drafters for previously verified local catalogue weights."""
import os
import shutil
from pathlib import Path

from localcode import bootstrap, disk_space
from localcode.config import load_config
from localcode.models_catalog import CHOICES, ModelChoice, by_filename
from localcode.placement import layout_for_file, plan


def eligible(gguf: Path, directory: Path, ram_gb: float) -> ModelChoice | None:
    if os.getenv("HF_HUB_OFFLINE") or os.getenv("TRANSFORMERS_OFFLINE") or gguf.is_symlink():
        return None
    choice = by_filename(gguf.name)
    if not choice or not any(choice is item for item in CHOICES) or not choice.sha256:
        return None
    d = choice.drafter
    if not d or len(d.revision) != 40 or not d.sha256 or not d.size_bytes:
        return None
    if gguf.parent.resolve() != directory.resolve() or d.local_path.parent.resolve() != directory.resolve():
        return None
    if d.local_path.exists() or d.local_path.is_symlink() or not bootstrap.verified_receipt(gguf, choice.sha256):
        return None
    cfg = load_config().runtime
    if (cfg.llama_cpp_spec_type or cfg.llama_cpp_mtp_draft <= 0 or cfg.llama_cpp_draft_model
            or cfg.llama_cpp_lookup_cache):
        return None
    if disk_space.free_bytes(directory) < d.size_bytes + (2 << 30):
        return None
    layout = layout_for_file(gguf)
    if layout is None:
        return None
    placement = plan(layout, ram_gb, gguf.name, extras_gb=choice.mmproj_size_gb, drafter_gb=d.size_bytes / 1e9)
    if placement.where != "gpu" or not placement.drafter or placement.fit != "fits":
        return None
    return choice


def install(drafter, dest: Path, cancel) -> None:
    """Use a fixed directory even if the user switches folders during the transfer."""
    from localcode.transfer import download

    url = f"https://huggingface.co/{drafter.hf_repo}/resolve/{drafter.revision}/{drafter.hf_filename}"
    staged = dest.with_name(f".{dest.name}.upgrade")
    if cancel.is_set() or dest.exists() or staged.is_symlink():
        return
    download(url, staged, workers=2, cancel=cancel, expected_size=drafter.size_bytes)
    try:
        if staged.stat().st_size != drafter.size_bytes or bootstrap._sha256_file(staged) != drafter.sha256:
            raise ValueError("Drafter integrity check failed")
        if not cancel.is_set():
            os.link(staged, dest)  # Atomic, never overwrite a file that arrived during the transfer.
    finally:
        staged.unlink(missing_ok=True)
