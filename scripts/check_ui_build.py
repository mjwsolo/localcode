"""Check that the bundled UI binary was built from the pinned fork commit and patches.

scripts/build_ui_binary.sh records src/localcode/ui/UI_BUILD.json after every
build: the fork commit, the sha256 of each patch in patches/ui, and the sha256
of the binaries it installed. CI runs this script without rebuilding: a change
to FORK_COMMIT or patches/ui without a rebuild, or a binary swapped without
going through the build script, fails here.

    python scripts/check_ui_build.py           # verify (CI)
    python scripts/check_ui_build.py --write   # record (the build script)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARIES = ("localcode-ui", "localcode-web.bin")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def current(root: Path = ROOT) -> dict:
    """What the checked-in tree says the binary should have been built from, and the binaries."""
    patches = root / "patches/ui"
    bin_dir = root / "src/localcode/bin"
    return {
        "fork_commit": (root / "src/localcode/ui/FORK_COMMIT").read_text().strip(),
        "patches": {p.name: _sha256(p) for p in sorted(patches.glob("*.patch"))} if patches.is_dir() else {},
        "binaries": {name: _sha256(bin_dir / name) for name in BINARIES if (bin_dir / name).is_file()},
    }


def problems(recorded: dict, now: dict) -> list[str]:
    out = []
    if recorded.get("fork_commit") != now["fork_commit"]:
        out.append(f"FORK_COMMIT is {now['fork_commit']} but the binary was built from {recorded.get('fork_commit')}")
    old, new = recorded.get("patches") or {}, now["patches"]
    for name in sorted(set(old) | set(new)):
        if name not in new:
            out.append(f"patches/ui/{name} was in the build but is gone")
        elif name not in old:
            out.append(f"patches/ui/{name} is not in the built binary")
        elif old[name] != new[name]:
            out.append(f"patches/ui/{name} changed since the binary was built")
    for name in BINARIES:
        want, have = (recorded.get("binaries") or {}).get(name), now["binaries"].get(name)
        if want != have:
            out.append(f"src/localcode/bin/{name} is not the binary the build recorded")
    return out


def main(argv: list[str], root: Path = ROOT) -> int:
    manifest = root / "src/localcode/ui/UI_BUILD.json"
    now = current(root)
    if argv[:1] == ["--write"]:
        manifest.write_text(json.dumps(now, indent=2, sort_keys=True) + "\n")
        print(f"recorded {manifest.relative_to(root)}")
        return 0
    try:
        recorded = json.loads(manifest.read_text())
    except (OSError, ValueError):
        print(f"{manifest.relative_to(root)} is missing or unreadable; rebuild with scripts/build_ui_binary.sh",
              file=sys.stderr)
        return 1
    found = problems(recorded, now)
    for line in found:
        print(f"UI build mismatch: {line}", file=sys.stderr)
    if found:
        print("Rebuild the UI with scripts/build_ui_binary.sh and commit the binary with UI_BUILD.json.",
              file=sys.stderr)
        return 1
    print("bundled UI binary matches FORK_COMMIT and patches/ui")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
