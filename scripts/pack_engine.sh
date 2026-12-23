#!/usr/bin/env bash
# Pack a built engine (the folder with engine/, server/, install/ and python/) into the archive /settings downloads,
# and print the values for engine.RELEASE. The same folder always gives the same archive.
#
#   scripts/pack_engine.sh <engine folder> <version> <output.tar.gz>
set -euo pipefail
[ $# = 3 ] || { sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
exec python3 - "$@" <<'PY'
import gzip, hashlib, pathlib, re, sys, tarfile
src, version, out = pathlib.Path(sys.argv[1]).resolve(), sys.argv[2], pathlib.Path(sys.argv[3])
# What the engine never runs: Python's own tools and tests, headers and Tk.
SKIP = re.compile(r"(^|/)(__pycache__|\.DS_Store)(/|$)|\.pyc$|^python/(include|share)(/|$)|^python/lib/(tcl|tk|itcl|thread|pkgconfig)"
                  r"|^python/lib/python3\.\d+/(idlelib|tkinter|turtledemo|ensurepip|test|lib2to3|config-[^/]*)(/|$)"
                  r"|^python/lib/python3\.\d+/site-packages/pip(-[^/]*)?(/|$)|^python/lib/python3\.\d+/site-packages/numpy/.*/tests(/|$)")
files = sorted(p for p in src.rglob("*") if (p.is_file() or p.is_symlink()) and not SKIP.search(str(p.relative_to(src))))
for p in files:
    if p.is_symlink():
        if not p.resolve().is_relative_to(src):
            sys.exit(f"{p.relative_to(src)} links outside the folder")
    elif m := re.search(rb"/Users/(?!runner/)[A-Za-z0-9_.-]+/[^\0\s\"']{0,80}", p.read_bytes()):
        sys.exit(f"{p.relative_to(src)} holds a personal path: {m[0][:60]!r}")
with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz, \
        tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
    for p in files:
        info = tar.gettarinfo(p, f"localcode_engine/{p.relative_to(src)}")
        if info.islnk():
            info.type, info.linkname, info.size = tarfile.REGTYPE, "", p.stat().st_size
        info.uid = info.gid = 0; info.uname = info.gname = ""; info.mtime = 0; info.pax_headers = {}
        info.mode = 0o755 if p.stat().st_mode & 0o100 else 0o644
        if info.isreg():
            with open(p, "rb") as f: tar.addfile(info, f)
        else:
            tar.addfile(info)
data = out.read_bytes()
print(f'RELEASE = Release("{version}", "https://github.com/mjwsolo/localcode/releases/download/engine-{version}/{out.name}", {len(data):_},\n'
      f'                  "{hashlib.sha256(data).hexdigest()}")')
PY
