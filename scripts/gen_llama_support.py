#!/usr/bin/env python3
"""Write src/localcode/catalog/llama_support.json from the vendored llama.cpp tree.

Community models (Hugging Face repos outside the catalog) are checked against
this file before anything is downloaded:
  archs         every architecture name the bundled llama-server can load
  ggml_types    GGUF tensor type id -> name (to read a file's tensor types)
  metal_matmul  tensor types the Metal backend can multiply on the GPU; a
                weight type outside this list runs on the CPU (about 5x slower)

Run after every llama.cpp bump; tests/test_community_models.py fails when the
committed file no longer matches the tree.

    python3 scripts/gen_llama_support.py           # write
    python3 scripts/gen_llama_support.py --check   # exit 1 when out of date
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREE = ROOT / "llama-cpp-turboquant"
OUT = ROOT / "src/localcode/catalog/llama_support.json"


def build() -> dict:
    arch_src = (TREE / "src/llama-arch.cpp").read_text()
    names = arch_src[arch_src.index("LLM_ARCH_NAMES"):]
    names = names[: names.index("};")]
    archs = sorted({m for m in re.findall(r'\{\s*LLM_ARCH_\w+\s*,\s*"([^"]+)"\s*\}', names)} - {"clip", "(unknown)"})

    header = (TREE / "ggml/include/ggml.h").read_text()
    enum = header[header.index("enum ggml_type {"):]
    enum = enum[: enum.index("GGML_TYPE_COUNT")]
    types = {int(v): n for n, v in re.findall(r"^\s*GGML_TYPE_(\w+)\s*=\s*(\d+)", enum, re.M)}

    kernels = "".join(p.read_text() for p in sorted((TREE / "ggml/src/ggml-metal/kernels").glob("*.metal")))
    lower = {n.lower(): n for n in types.values()}
    metal = sorted({lower[t.lower()] for t in re.findall(r"kernel_mul_mv_([A-Za-z0-9_]+?)_f32\b", kernels) if t.lower() in lower})

    return {"archs": archs, "ggml_types": {str(k): v for k, v in sorted(types.items())}, "metal_matmul": metal}


def render(data: dict) -> str:
    return json.dumps(data, indent=1, sort_keys=True) + "\n"


def main() -> int:
    text = render(build())
    if "--check" in sys.argv:
        if not OUT.is_file() or OUT.read_text() != text:
            print(f"{OUT.relative_to(ROOT)} is out of date: run scripts/gen_llama_support.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
