"""Read a GGUF file's header (metadata and tensor list) from its first bytes.

Community models are checked before they are downloaded: the header says which
architecture the file needs, how big its layers and attention are, its chat
template, and every tensor's quant type. A range request for the start of the
file is enough; the weights are never fetched.

The header comes from someone else's repo, so every count and length is
bounded before it is trusted. A malformed header raises ``GGUFError`` instead
of allocating gigabytes or looping, and a header that claims tensors outside
the file is refused (that is the shape of past llama.cpp loader bugs).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Callable

MAGIC = b"GGUF"
MAX_KV = 100_000            # real files: a few dozen keys
MAX_TENSORS = 200_000       # real files: a few thousand
MAX_STRING = 16 << 20       # the longest strings are chat templates (tens of KB)
MAX_ARRAY = 4_000_000       # vocabularies run to ~260K entries
MAX_DIMS = 8
KEEP_ARRAY = 64             # arrays longer than this are counted, not kept

# GGUF value types
_U8, _I8, _U16, _I16, _U32, _I32, _F32, _BOOL, _STR, _ARR, _U64, _I64, _F64 = range(13)
_FIXED = {_U8: "<B", _I8: "<b", _U16: "<H", _I16: "<h", _U32: "<I", _I32: "<i",
          _F32: "<f", _BOOL: "<?", _U64: "<Q", _I64: "<q", _F64: "<d"}


class GGUFError(ValueError):
    """The bytes are not a GGUF header we can trust."""


class NeedMore(Exception):
    """The header runs past the bytes fetched so far."""

    def __init__(self, need: int):
        super().__init__(need)
        self.need = need


@dataclass
class Tensor:
    name: str
    dims: tuple[int, ...]
    type_id: int
    offset: int


@dataclass
class Header:
    version: int
    metadata: dict = field(default_factory=dict)
    tensors: list[Tensor] = field(default_factory=list)
    data_start: int = 0            # where tensor data begins (aligned)

    @property
    def arch(self) -> str:
        return str(self.metadata.get("general.architecture", ""))

    def get(self, suffix: str, default=None):
        """An architecture-scoped key: ``get("block_count")`` reads ``<arch>.block_count``."""
        return self.metadata.get(f"{self.arch}.{suffix}", default)

    @property
    def chat_template(self) -> str:
        return str(self.metadata.get("tokenizer.chat_template", "") or "")


class _Reader:
    def __init__(self, buf: bytes):
        self.buf, self.pos = buf, 0

    def take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.buf):
            raise NeedMore(end)
        out = self.buf[self.pos:end]
        self.pos = end
        return out

    def skip(self, n: int) -> None:
        end = self.pos + n
        if end > len(self.buf):
            raise NeedMore(end)
        self.pos = end

    def fixed(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.fixed("<Q")
        if n > MAX_STRING:
            raise GGUFError(f"string of {n} bytes")
        return self.take(n).decode("utf-8", errors="replace")

    def skip_string(self) -> None:
        n = self.fixed("<Q")
        if n > MAX_STRING:
            raise GGUFError(f"string of {n} bytes")
        self.skip(n)

    def value(self, vtype: int):
        if vtype in _FIXED:
            return self.fixed(_FIXED[vtype])
        if vtype == _STR:
            return self.string()
        if vtype == _ARR:
            itype, count = self.fixed("<I"), self.fixed("<Q")
            if count > MAX_ARRAY:
                raise GGUFError(f"array of {count} items")
            if itype == _ARR:
                raise GGUFError("nested arrays")
            if count > KEEP_ARRAY:
                if itype in _FIXED:
                    self.skip(count * struct.calcsize(_FIXED[itype]))
                elif itype == _STR:
                    for _ in range(count):
                        self.skip_string()
                else:
                    raise GGUFError(f"array item type {itype}")
                return {"array_len": count}
            return [self.value(itype) for _ in range(count)]
        raise GGUFError(f"value type {vtype}")


def parse(buf: bytes, file_size: int | None = None) -> Header:
    """Parse a header from ``buf`` (the start of the file). Raises ``NeedMore``
    with the byte count required when ``buf`` is too short."""
    r = _Reader(buf)
    if r.take(4) != MAGIC:
        raise GGUFError("not a GGUF file")
    version = r.fixed("<I")
    if version not in (2, 3):
        raise GGUFError(f"GGUF version {version}")
    n_tensors, n_kv = r.fixed("<Q"), r.fixed("<Q")
    if n_kv > MAX_KV or n_tensors > MAX_TENSORS:
        raise GGUFError(f"{n_kv} keys / {n_tensors} tensors")
    h = Header(version=version)
    for _ in range(n_kv):
        key = r.string()
        h.metadata[key] = r.value(r.fixed("<I"))
    for _ in range(n_tensors):
        name = r.string()
        nd = r.fixed("<I")
        if nd == 0 or nd > MAX_DIMS:
            raise GGUFError(f"tensor {name!r} has {nd} dims")
        dims = tuple(r.fixed("<Q") for _ in range(nd))
        if any(d == 0 or d > 1 << 40 for d in dims):
            raise GGUFError(f"tensor {name!r} dims {dims}")
        h.tensors.append(Tensor(name, dims, r.fixed("<I"), r.fixed("<Q")))
    align = h.metadata.get("general.alignment", 32)
    if not isinstance(align, int) or align <= 0 or align & (align - 1) or align > 1 << 16:
        raise GGUFError(f"alignment {align}")
    h.data_start = (r.pos + align - 1) // align * align
    if file_size is not None:
        for t in h.tensors:
            if h.data_start + t.offset >= file_size:
                raise GGUFError(f"tensor {t.name!r} starts past the end of the file")
    return h


def read_header(fetch: Callable[[int, int], bytes], file_size: int | None = None,
                first: int = 8 << 20, limit: int = 96 << 20) -> Header:
    """Parse a header from a byte source. ``fetch(start, end)`` returns
    ``bytes[start:end]`` of the file (an HTTP range request for a remote
    file). Fetches more, up to ``limit`` bytes, while the header runs on."""
    buf = fetch(0, first)
    while True:
        try:
            return parse(buf, file_size)
        except NeedMore as more:
            if len(buf) >= limit or (file_size is not None and len(buf) >= file_size):
                raise GGUFError(f"header is longer than {len(buf)} bytes") from None
            want = min(limit, max(more.need, len(buf) * 2))
            extra = fetch(len(buf), want)
            if not extra:
                raise GGUFError("file ended inside the header") from None
            buf += extra


def token_id(path, text: str, limit: int = 96 << 20) -> int | None:
    """The id of the vocabulary entry spelled exactly ``text`` in a local GGUF, or None.

    Walks the same bounded header as ``parse`` but reads the one array it needs,
    tokenizer.ggml.tokens, instead of skipping it."""
    from pathlib import Path
    try:
        with open(Path(path), "rb") as f:
            buf = f.read(limit)
    except OSError:
        return None
    r = _Reader(buf)
    try:
        if r.take(4) != MAGIC or r.fixed("<I") not in (2, 3):
            return None
        r.fixed("<Q")
        n_kv = r.fixed("<Q")
        if n_kv > MAX_KV:
            return None
        for _ in range(n_kv):
            key, vtype = r.string(), r.fixed("<I")
            if key != "tokenizer.ggml.tokens" or vtype != _ARR:
                r.value(vtype)
                continue
            itype, count = r.fixed("<I"), r.fixed("<Q")
            if itype != _STR or count > MAX_ARRAY:
                return None
            want = text.encode()
            for i in range(count):
                n = r.fixed("<Q")
                if n > MAX_STRING:
                    return None
                if r.take(n) == want:
                    return i
            return None
    except (NeedMore, GGUFError, struct.error):
        return None
    return None
