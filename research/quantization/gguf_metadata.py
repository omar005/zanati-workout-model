"""Bounded, read-only GGUF v3 metadata inspection; never reads tensor data."""
from __future__ import annotations
import os
import math
from pathlib import Path
import struct

MAX_PREFIX = 64 * 1024 ** 2
FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}


def read_metadata(path):
    with Path(path).open("rb") as stream:
        limit = min(MAX_PREFIX, os.fstat(stream.fileno()).st_size)
        def read(n):
            if n < 0 or stream.tell() + n > limit:
                raise ValueError("GGUF metadata exceeds the bounded prefix")
            result = stream.read(n)
            if len(result) != n:
                raise ValueError("Truncated GGUF metadata")
            return result
        def number(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]
        def skip(n):
            if n < 0 or stream.tell() + n > limit:
                raise ValueError("GGUF value exceeds the bounded prefix")
            stream.seek(n, 1)
        def string(retain=False, maximum=262144):
            n = number("Q")
            if retain:
                if n > maximum:
                    raise ValueError("GGUF metadata string exceeds bound")
                return read(n).decode("utf-8")
            skip(n)
        def value(kind, retain=False, depth=0):
            if depth > 3:
                raise ValueError("Nested GGUF arrays exceed bound")
            if kind in FORMATS:
                result = number(FORMATS[kind])
                if isinstance(result, float) and not math.isfinite(result):
                    raise ValueError("Nonfinite GGUF scalar")
                if kind == 7:
                    if result not in (0, 1):
                        raise ValueError("Invalid GGUF boolean")
                    result = bool(result)
                return result if retain else None
            if kind == 8:
                return string(retain)
            if kind == 9:
                inner, n = number("I"), number("Q")
                if n > 1000000:
                    raise ValueError("GGUF array count exceeds bound")
                if inner not in FORMATS and inner not in (8, 9):
                    raise ValueError("Unsupported GGUF array value type")
                if inner in FORMATS:
                    skip(n * struct.calcsize("<" + FORMATS[inner]))
                else:
                    for _ in range(n): value(inner, False, depth + 1)
                return None
            raise ValueError("Unsupported GGUF value type")
        if read(4) != b"GGUF" or number("I") != 3:
            raise ValueError("Expected little-endian GGUF v3")
        tensors, count = number("Q"), number("Q")
        if not 0 < count <= 100000:
            raise ValueError("Invalid GGUF metadata count")
        selected, seen = {}, set()
        for _ in range(count):
            key = string(True, 1024)
            if not key or key in seen:
                raise ValueError("Empty or duplicate GGUF metadata key")
            seen.add(key)
            kind = number("I")
            retain = kind != 9 and (key.startswith(("general.", "tokenizer.")) or
                any(part in key for part in ("block_count", "context_length", "embedding_length", ".attention.", ".ssm.")))
            item = value(kind, retain)
            if retain: selected[key] = item
        return {"tensor_count": tensors, "metadata_entries": count,
                "metadata_end_offset": stream.tell(), "metadata": selected}
