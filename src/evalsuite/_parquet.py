"""A Parquet reader written for EvalSuite (no pyarrow), enough to read benchmark datasets.

Reads the file layout in the Apache Parquet specification (https://parquet.apache.org/docs/file-format/):

- metadata in the Thrift compact protocol;
- data pages v1 and v2 and dictionary pages;
- encodings PLAIN, PLAIN_DICTIONARY / RLE_DICTIONARY, RLE / bit-packed hybrid (levels and booleans),
  DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY and BYTE_STREAM_SPLIT;
- compression: none, Snappy (decoded here), gzip (``zlib``), and zstd where the standard library has it
  (Python 3.14+); LZ4, LZO and Brotli are reported as unsupported;
- nested columns (lists, structs, maps) re-assembled from repetition and definition levels (the Dremel record
  shredding, in reverse); strings decoded as UTF-8.

``read_parquet(data)`` returns the rows as a list of dicts. It is checked against pyarrow in the test suite.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

__all__ = ["ParquetError", "read_parquet", "snappy_decompress"]


class ParquetError(ValueError):
    """The bytes are not a Parquet file this reader can decode."""


# ----------------------------------------------------------------------------------------- Thrift compact


class _Thrift:
    """Decoder for the Thrift compact protocol: structs come back as {field id: value}."""

    def __init__(self, buf: bytes, pos: int = 0) -> None:
        self.b = buf
        self.p = pos
        self.depth = 0
        self.budget = 4 * (len(buf) - pos) + 1024  # values decoded; zero-byte values (booleans) cannot loop

    def _room(self, n: int) -> int:
        """``n`` items or bytes can follow only if at least that many bytes are left (a hostile length would
        otherwise loop or allocate without end)."""
        if n < 0 or n > len(self.b) - self.p:
            raise ParquetError("corrupt Thrift metadata (a length runs past the end of the file)")
        return n

    def byte(self) -> int:
        v = self.b[self.p]
        self.p += 1
        return v

    def varint(self) -> int:
        shift = out = 0
        while True:
            c = self.byte()
            out |= (c & 0x7F) << shift
            if not c & 0x80:
                return out
            shift += 7
            if shift > 63:
                raise ParquetError("corrupt Thrift metadata (varint longer than 64 bits)")

    def zigzag(self) -> int:
        v = self.varint()
        return (v >> 1) ^ -(v & 1)

    def binary(self) -> bytes:
        n = self._room(self.varint())
        v = self.b[self.p : self.p + n]
        self.p += n
        return bytes(v)

    def value(self, t: int) -> Any:
        self.budget -= 1
        if self.budget < 0:
            raise ParquetError("corrupt Thrift metadata (more values than the bytes can hold)")
        if t == 1:
            return True
        if t == 2:
            return False
        if t == 3:
            v = self.byte()
            return v - 256 if v > 127 else v
        if t in (4, 5, 6):
            return self.zigzag()
        if t == 7:
            v = struct.unpack_from("<d", self.b, self.p)[0]
            self.p += 8
            return v
        if t == 8:
            return self.binary()
        if t in (9, 10):
            return self.list()
        if t == 11:
            n = self._room(self.varint())
            if n == 0:
                return {}
            kv = self.byte()
            return {self.value(kv >> 4): self.value(kv & 0x0F) for _ in range(n)}
        if t == 12:
            return self.struct()
        raise ParquetError(f"unknown Thrift type {t}")

    def list(self) -> list[Any]:
        h = self.byte()
        n = h >> 4
        if n == 15:
            n = self.varint()
        n = self._room(n)  # every element takes at least one byte
        et = h & 0x0F
        if et in (1, 2):  # booleans in lists are one byte each
            return [self.byte() == 1 for _ in range(n)]
        return [self.value(et) for _ in range(n)]

    def struct(self) -> dict[int, Any]:
        self.depth += 1
        if self.depth > 64:
            raise ParquetError("corrupt Thrift metadata (structs nested more than 64 deep)")
        out: dict[int, Any] = {}
        last = 0
        while True:
            h = self.byte()
            if h == 0:
                self.depth -= 1
                return out
            delta = h >> 4
            t = h & 0x0F
            fid = last + delta if delta else self.zigzag()
            out[fid] = self.value(t)
            last = fid


# --------------------------------------------------------------------------------------------- snappy


def snappy_decompress(src: bytes) -> bytes:
    """Decode a raw Snappy block (Google's format: a varint length, then literals and back-references)."""
    t = _Thrift(src)
    n = t.varint()
    if n > MAX_PAGE_BYTES:
        raise ParquetError(f"Snappy block declares {n:,} bytes, more than the {MAX_PAGE_BYTES:,}-byte limit")
    out = bytearray()
    p = t.p
    end = len(src)
    while p < end:
        tag = src[p]
        p += 1
        kind = tag & 3
        if kind == 0:  # literal
            ln = tag >> 2
            if ln >= 60:
                nb = ln - 59
                ln = int.from_bytes(src[p : p + nb], "little")
                p += nb
            ln += 1
            out += src[p : p + ln]
            p += ln
            continue
        if kind == 1:
            ln = 4 + ((tag >> 2) & 7)
            off = ((tag >> 5) << 8) | src[p]
            p += 1
        elif kind == 2:
            ln = (tag >> 2) + 1
            off = src[p] | (src[p + 1] << 8)
            p += 2
        else:
            ln = (tag >> 2) + 1
            off = int.from_bytes(src[p : p + 4], "little")
            p += 4
        if off == 0 or off > len(out):
            raise ParquetError("corrupt Snappy data")
        start = len(out) - off
        if off >= ln:
            out += out[start : start + ln]
        else:  # overlapping copy: the last ``off`` bytes repeat
            chunk = bytes(out[start:])
            reps, rest = divmod(ln, off)
            out += chunk * reps + chunk[:rest]
        if len(out) > n:
            raise ParquetError("corrupt Snappy data (more output than declared)")
    if len(out) != n:
        raise ParquetError("corrupt Snappy data (length mismatch)")
    return bytes(out)


#: Largest page (after decompression) the reader accepts; the header's declared size is checked against it, and
#: decompression stops there, so a small "compression bomb" cannot exhaust memory.
MAX_PAGE_BYTES = 1 << 30


def _decompress(codec: int, data: bytes, size: int) -> bytes:
    if codec == 0:
        return data
    if not 0 <= size <= MAX_PAGE_BYTES:
        raise ParquetError(f"page declares {size:,} uncompressed bytes (limit {MAX_PAGE_BYTES:,})")
    if codec == 1:
        return snappy_decompress(data)
    if codec == 2:
        d = zlib.decompressobj(47)  # gzip or zlib header
        out = d.decompress(data, size + 1)
        if len(out) > size or d.unconsumed_tail:
            raise ParquetError("gzip page is larger than its header says")
        return out
    if codec == 6:
        try:
            from compression import zstd  # type: ignore[import-not-found, unused-ignore]  # Python 3.14+
        except ImportError:
            raise ParquetError("This file uses zstd compression, which needs Python 3.14 or newer.") from None
        out = zstd.ZstdDecompressor().decompress(data, max_length=size + 1)
        if len(out) > size:
            raise ParquetError("zstd page is larger than its header says")
        return bytes(out)
    names = {3: "LZO", 4: "Brotli", 5: "LZ4", 7: "LZ4_RAW"}
    raise ParquetError(f"{names.get(codec, codec)} compression is not supported.")


# ------------------------------------------------------------------------------------------ encodings


def _uleb(buf: bytes, p: int) -> tuple[int, int]:
    shift = out = 0
    while True:
        c = buf[p]
        p += 1
        out |= (c & 0x7F) << shift
        if not c & 0x80:
            return out, p
        shift += 7


def _unpack_bits(buf: bytes, p: int, count: int, width: int) -> np.ndarray:
    """``count`` little-endian bit-packed unsigned integers of ``width`` bits starting at byte ``p``."""
    if width == 0:
        return np.zeros(count, dtype=np.int64)
    nbytes = (count * width + 7) // 8
    bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=nbytes, offset=p), bitorder="little")
    grid = bits[: count * width].reshape(count, width).astype(np.int64)
    return (grid << np.arange(width, dtype=np.int64)).sum(axis=1)


def _rle_hybrid(buf: bytes, p: int, end: int, width: int, count: int) -> np.ndarray:
    """The RLE / bit-packed hybrid (levels, dictionary indices, booleans)."""
    out: list[np.ndarray] = []
    got = 0
    vbytes = (width + 7) // 8
    while got < count and p < end:
        header, p = _uleb(buf, p)
        if header & 1:
            n = (header >> 1) * 8
            if (n * width + 7) // 8 > len(buf) - p:
                raise ParquetError("corrupt RLE data (bit-packed run past the end of the page)")
            vals = _unpack_bits(buf, p, n, width)
            p += (n * width + 7) // 8
        else:
            n = min(header >> 1, count - got)  # a run never needs more than what is left to read
            v = int.from_bytes(buf[p : p + vbytes], "little")
            p += vbytes
            vals = np.full(n, v, dtype=np.int64)
        out.append(vals)
        got += len(vals)
    res = np.concatenate(out) if out else np.zeros(0, dtype=np.int64)
    if len(res) < count:
        raise ParquetError("truncated RLE data")
    return res[:count]


def _delta_binary(buf: bytes, p: int, limit: int) -> tuple[np.ndarray, int]:
    block, p = _uleb(buf, p)
    mini, p = _uleb(buf, p)
    total, p = _uleb(buf, p)
    if total > limit or block > 1 << 16 or mini > block:
        raise ParquetError("corrupt DELTA_BINARY_PACKED header (more values or a larger block than allowed)")
    first, p = _uleb(buf, p)
    first = (first >> 1) ^ -(first & 1)
    per_mini = block // mini if mini else 0
    if total > 8 * (len(buf) - p) + 1 and per_mini == 0:  # no miniblocks to hold the values
        raise ParquetError("corrupt DELTA_BINARY_PACKED header")
    if total > 1 and (per_mini == 0 or mini == 0):
        raise ParquetError("corrupt DELTA_BINARY_PACKED header (empty blocks)")
    vals = [first]
    while len(vals) < total:
        md, p = _uleb(buf, p)
        min_delta = (md >> 1) ^ -(md & 1)
        widths = buf[p : p + mini]
        if len(widths) < mini:
            raise ParquetError("corrupt DELTA_BINARY_PACKED data (truncated)")
        p += mini
        for w in widths:
            if len(vals) >= total:
                break
            deltas = _unpack_bits(buf, p, per_mini, w) + min_delta
            p += (per_mini * w + 7) // 8
            take = min(per_mini, total - len(vals))
            for d in deltas[:take].tolist():
                vals.append(vals[-1] + d)
    # the remaining miniblocks of the last block are padding: skip them
    return np.asarray(vals[:total], dtype=np.int64), p


def _skip_delta_tail(buf: bytes, p: int) -> int:
    return p


_PLAIN_DTYPE = {1: "<i4", 2: "<i8", 4: "<f4", 5: "<f8"}


def _plain(buf: bytes, p: int, end: int, ptype: int, count: int, type_length: int) -> list[Any]:
    if not isinstance(count, int) or count < 0:
        raise ParquetError("corrupt value count")
    width = {0: 0, 1: 4, 2: 8, 3: 12, 4: 4, 5: 8, 6: 4, 7: type_length}.get(ptype, 0)
    if (count * width if ptype != 0 else (count + 7) // 8) > end - p:  # cannot hold that many values
        raise ParquetError("corrupt PLAIN data (more values than the page holds)")
    if ptype in _PLAIN_DTYPE:
        dt = np.dtype(_PLAIN_DTYPE[ptype])
        return list(np.frombuffer(buf, dtype=dt, count=count, offset=p).tolist())
    if ptype == 0:
        return [bool(x) for x in _unpack_bits(buf, p, count, 1).tolist()]
    if ptype == 6:
        out = []
        for _ in range(count):
            n = int.from_bytes(buf[p : p + 4], "little")
            p += 4
            if p + n > end:
                raise ParquetError("corrupt PLAIN data (a string runs past the end of the page)")
            out.append(bytes(buf[p : p + n]))
            p += n
        return out
    if ptype == 7:
        if type_length <= 0:
            raise ParquetError("corrupt schema (fixed-length type without a length)")
        return [bytes(buf[p + i * type_length : p + (i + 1) * type_length]) for i in range(count)]
    if ptype == 3:  # INT96 (legacy timestamps): 12 raw bytes each
        return [bytes(buf[p + i * 12 : p + (i + 1) * 12]) for i in range(count)]
    raise ParquetError(f"unknown physical type {ptype}")


def _decode_values(
    enc: int, buf: bytes, p: int, end: int, ptype: int, count: int, tlen: int, dictionary: Optional[list[Any]]
) -> list[Any]:
    if count == 0:
        return []
    if enc == 0:
        return _plain(buf, p, end, ptype, count, tlen)
    if enc in (2, 8):
        if dictionary is None:
            raise ParquetError("dictionary-encoded page without a dictionary")
        width = buf[p]
        idx = _rle_hybrid(buf, p + 1, end, width, count)
        return [dictionary[i] for i in idx.tolist()]
    if enc == 3 and ptype == 0:  # RLE booleans: 4-byte length prefix
        return [bool(x) for x in _rle_hybrid(buf, p + 4, end, 1, count).tolist()]
    if enc == 5:
        vals, _ = _delta_binary(buf, p, count)
        return list(vals[:count].tolist())
    if enc == 6:
        lens, q = _delta_binary(buf, p, count)
        out = []
        for n in lens[:count].tolist():
            out.append(bytes(buf[q : q + n]))
            q += n
        return out
    if enc == 7:
        prefix, q = _delta_binary(buf, p, count)
        lens, q = _delta_binary(buf, q, count)
        out = []
        prev = b""
        for pl, sl in zip(prefix[:count].tolist(), lens[:count].tolist()):
            cur = prev[:pl] + bytes(buf[q : q + sl])
            q += sl
            out.append(cur)
            prev = cur
        return out
    if enc == 9:  # BYTE_STREAM_SPLIT: byte k of every value, then byte k + 1, ...
        bss = {1: 4, 2: 8, 4: 4, 5: 8, 7: tlen}.get(ptype)
        if bss is None:
            raise ParquetError("BYTE_STREAM_SPLIT on an unsupported type")
        raw = np.frombuffer(buf, dtype=np.uint8, count=count * bss, offset=p).reshape(bss, count).T.copy()
        if ptype == 7:
            return [bytes(r) for r in raw]
        return list(np.frombuffer(raw.tobytes(), dtype=np.dtype(_PLAIN_DTYPE[ptype])).tolist())
    raise ParquetError(f"encoding {enc} is not supported")


# -------------------------------------------------------------------------------------------- schema


@dataclass
class _Node:
    name: str
    repetition: int  # 0 required, 1 optional, 2 repeated
    ptype: Optional[int] = None  # physical type for leaves
    type_length: int = 0
    converted: Optional[int] = None
    logical: Optional[dict[int, Any]] = None
    children: list[_Node] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return not self.children and self.ptype is not None

    @property
    def is_string(self) -> bool:
        return self.converted in (0, 4, 19) or bool(self.logical and any(k in self.logical for k in (1, 4, 12)))

    @property
    def is_list(self) -> bool:
        return self.converted == 3 or bool(self.logical and 3 in self.logical)

    @property
    def is_map(self) -> bool:
        return self.converted in (1, 2) or bool(self.logical and 2 in self.logical)


def _schema(elems: list[dict[int, Any]]) -> _Node:
    pos = 0

    def build() -> _Node:
        nonlocal pos
        e = elems[pos]
        pos += 1
        node = _Node(
            name=e.get(4, b"").decode("utf-8"),
            repetition=e.get(3, 0),
            ptype=e.get(1),
            type_length=e.get(2, 0) or 0,
            converted=e.get(6),
            logical=e.get(10),
        )
        for _ in range(e.get(5, 0) or 0):
            node.children.append(build())
        return node

    root = build()
    root.repetition = 0
    return root


def _leaf_paths(root: _Node) -> list[list[_Node]]:
    out: list[list[_Node]] = []

    def walk(n: _Node, path: list[_Node]) -> None:
        if n.is_leaf:
            out.append(path)
            return
        for c in n.children:
            walk(c, [*path, c])

    for c in root.children:
        walk(c, [c])
    return out


# ------------------------------------------------------------------------------------------ assembly


def _assemble(path: list[_Node], reps: np.ndarray, defs: np.ndarray, values: list[Any]) -> list[Any]:
    """One leaf column's values re-nested per record (groups as dicts, repeated nodes as lists)."""
    k = len(path)
    defl, repl = [], []
    d = r = 0
    for n in path:
        if n.repetition != 0:
            d += 1
        if n.repetition == 2:
            r += 1
        defl.append(d)
        repl.append(r)
    rep_node = {repl[i]: i for i, n in enumerate(path) if n.repetition == 2}
    max_def = defl[-1]
    lists: list[Optional[list[Any]]] = [None] * k
    records: list[Any] = []
    vi = 0
    dl = 0
    val: Any = None

    def make(i: int) -> Any:
        n = path[i]
        if dl < defl[i]:
            if n.repetition == 2:
                lst: list[Any] = []
                lists[i] = lst
                return lst
            return None
        if n.repetition == 2:
            lst = [elem(i)]
            lists[i] = lst
            return lst
        return elem(i)

    def elem(i: int) -> Any:
        if i == k - 1:
            return val
        return {path[i + 1].name: make(i + 1)}

    for rl, dl_ in zip(reps.tolist(), defs.tolist()):
        dl = dl_
        if dl == max_def:
            val = values[vi]
            vi += 1
        else:
            val = None
        if rl == 0:
            records.append(make(0))
        else:
            i = rep_node[rl]
            target = lists[i]
            if target is None:  # pragma: no cover - malformed levels
                raise ParquetError("repetition level without an open list")
            target.append(elem(i))
    return records


def _merge(a: Any, b: Any) -> Any:
    if isinstance(a, dict) and isinstance(b, dict):
        out = dict(a)
        for kk, vv in b.items():
            out[kk] = _merge(out[kk], vv) if kk in out else vv
        return out
    if isinstance(a, list) and isinstance(b, list):
        return [_merge(x, y) for x, y in zip(a, b)]
    return a if a is not None else b


def _finish(node: _Node, v: Any) -> Any:
    """Apply LIST / MAP annotations and string decoding, turning the raw nesting into plain Python values."""
    if v is None:
        return None
    if node.is_leaf:
        if node.repetition == 2 and isinstance(v, list):
            return [_scalar(node, x) for x in v]
        return _scalar(node, v)
    if node.repetition == 2 and isinstance(v, list):
        return [_finish_group(node, x) for x in v]
    return _finish_group(node, v)


def _finish_group(node: _Node, v: Any) -> Any:
    if v is None:
        return None
    if node.is_list and len(node.children) == 1:
        rep = node.children[0]
        items = v.get(rep.name, []) if isinstance(v, dict) else []
        if rep.is_leaf:
            return [_scalar(rep, x) for x in items]
        if len(rep.children) == 1:  # list > element
            el = rep.children[0]
            return [_finish(el, x.get(el.name) if isinstance(x, dict) else None) for x in items]
        return [_finish_group(rep, x) for x in items]  # legacy: repeated struct elements
    if node.is_map and len(node.children) == 1:
        kv = node.children[0]
        items = v.get(kv.name, []) if isinstance(v, dict) else []
        names = {c.name: c for c in kv.children}
        kn = names.get("key") or kv.children[0]
        vn = names.get("value") or (kv.children[1] if len(kv.children) > 1 else None)
        return {
            _finish(kn, x.get(kn.name)): (_finish(vn, x.get(vn.name)) if vn is not None else None)
            for x in items
            if isinstance(x, dict)
        }
    if isinstance(v, dict):
        return {c.name: _finish(c, v.get(c.name)) for c in node.children}
    return v


def _scalar(node: _Node, v: Any) -> Any:
    if v is not None and node.is_string and isinstance(v, (bytes, bytearray)):
        return bytes(v).decode("utf-8", "replace")
    return v


# ------------------------------------------------------------------------------------------- reading


#: Most values one data page may declare (writers use pages of thousands to a million values).
MAX_PAGE_VALUES = 1 << 24


def _page_values(n: Any, left: int) -> int:
    if not isinstance(n, int) or n < 0 or n > MAX_PAGE_VALUES or n > left:
        raise ParquetError("corrupt data page header (value count out of range)")
    return n


def _column_chunk(buf: bytes, meta: dict[int, Any], path: list[_Node]) -> tuple[np.ndarray, np.ndarray, list[Any]]:
    leaf = path[-1]
    max_def = sum(1 for n in path if n.repetition != 0)
    max_rep = sum(1 for n in path if n.repetition == 2)
    codec = meta.get(4, 0)
    total = meta.get(5, 0)
    start = meta.get(11) if meta.get(11) is not None else meta.get(9)
    if start is None:
        raise ParquetError("column chunk without a data page offset")
    start = min(start, meta.get(9, start))
    p = start
    end = start + meta.get(7, 0)
    dictionary: Optional[list[Any]] = None
    reps: list[np.ndarray] = []
    defs: list[np.ndarray] = []
    vals: list[Any] = []
    seen = 0
    rw = max_rep.bit_length()
    dw = max_def.bit_length()
    while seen < total and p < end:
        t = _Thrift(buf, p)
        ph = t.struct()
        p = t.p
        csize = ph.get(3, 0)
        usize = ph.get(2, 0)
        if not isinstance(csize, int) or not isinstance(usize, int) or csize < 0 or p + csize > len(buf):
            raise ParquetError("corrupt page header (page size out of range)")
        page = buf[p : p + csize]
        p += csize
        ptype = ph.get(1)
        if ptype == 2:  # dictionary page
            data = _decompress(codec, page, usize)
            dh = ph.get(7, {})
            dictionary = _plain(data, 0, len(data), leaf.ptype or 0, dh.get(1, 0), leaf.type_length)
            continue
        if ptype == 0:  # data page v1: levels and values all compressed together
            dh = ph.get(5, {})
            n = _page_values(dh.get(1, 0), total - seen)
            data = _decompress(codec, page, usize)
            q = 0
            if max_rep:
                ln = int.from_bytes(data[q : q + 4], "little")
                r_ = _rle_hybrid(data, q + 4, q + 4 + ln, rw, n)
                q += 4 + ln
            else:
                r_ = np.zeros(n, dtype=np.int64)
            if max_def:
                ln = int.from_bytes(data[q : q + 4], "little")
                d_ = _rle_hybrid(data, q + 4, q + 4 + ln, dw, n)
                q += 4 + ln
            else:
                d_ = np.full(n, max_def, dtype=np.int64)
            nvals = int(np.count_nonzero(d_ == max_def))
            vals += _decode_values(
                dh.get(2, 0), data, q, len(data), leaf.ptype or 0, nvals, leaf.type_length, dictionary
            )
        elif ptype == 3:  # data page v2: levels uncompressed, values (optionally) compressed
            dh = ph.get(8, {})
            n = _page_values(dh.get(1, 0), total - seen)
            dlen, rlen = dh.get(5, 0), dh.get(6, 0)
            r_ = _rle_hybrid(page, 0, rlen, rw, n) if max_rep else np.zeros(n, dtype=np.int64)
            d_ = _rle_hybrid(page, rlen, rlen + dlen, dw, n) if max_def else np.full(n, max_def, dtype=np.int64)
            body = page[rlen + dlen :]
            if dh.get(7, True):
                body = _decompress(codec, body, usize - rlen - dlen)
            nvals = int(np.count_nonzero(d_ == max_def))
            vals += _decode_values(
                dh.get(4, 0), body, 0, len(body), leaf.ptype or 0, nvals, leaf.type_length, dictionary
            )
        else:
            continue  # index pages and unknown pages are skipped
        reps.append(r_)
        defs.append(d_)
        seen += n
    rr = np.concatenate(reps) if reps else np.zeros(0, dtype=np.int64)
    dd = np.concatenate(defs) if defs else np.zeros(0, dtype=np.int64)
    return rr, dd, vals


def read_parquet(data: bytes, columns: Optional[list[str]] = None) -> list[dict[str, Any]]:
    """Every row of a Parquet file (bytes) as a dict, optionally only the given top-level ``columns``.

    The file is treated as untrusted: lengths, counts and sizes are checked against what the file can hold,
    decompression stops at the declared page size, and any inconsistency raises :class:`ParquetError`."""
    try:
        return _read(bytes(data), columns)
    except ParquetError:
        raise
    except (IndexError, KeyError, ValueError, TypeError, struct.error, OverflowError, RecursionError,
            UnicodeDecodeError, zlib.error, AttributeError) as exc:  # fmt: skip
        raise ParquetError(f"corrupt Parquet file ({type(exc).__name__}: {str(exc)[:120]})") from None


def _read(buf: bytes, columns: Optional[list[str]]) -> list[dict[str, Any]]:
    if len(buf) < 12 or buf[:4] != b"PAR1" or buf[-4:] != b"PAR1":
        raise ParquetError("not a Parquet file (missing PAR1 magic)")
    flen = int.from_bytes(buf[-8:-4], "little")
    if flen > len(buf) - 12:
        raise ParquetError("corrupt Parquet footer (metadata longer than the file)")
    if buf[-8 - flen - 4 : -8 - flen] == b"PARE":  # pragma: no cover - encrypted footer
        raise ParquetError("encrypted Parquet files are not supported")
    meta = _Thrift(buf, len(buf) - 8 - flen).struct()
    root = _schema(meta.get(2, []))
    top = {c.name: c for c in root.children}
    want = list(top) if columns is None else [c for c in columns if c in top]
    paths = [p for p in _leaf_paths(root) if p[0].name in want]
    rows: list[dict[str, Any]] = []
    for rg in meta.get(4, []):
        nrows = rg.get(3, 0)
        by_col: dict[str, Any] = {}
        chunks = rg.get(1, [])
        meta_by_path = {tuple(x.decode("utf-8") for x in c.get(3, {}).get(3, [])): c.get(3, {}) for c in chunks}
        for path in paths:
            key = tuple(n.name for n in path)
            cm = meta_by_path.get(key)
            if cm is None:
                raise ParquetError(f"column {'.'.join(key)} has no data in a row group")
            reps, defs, vals = _column_chunk(buf, cm, path)
            rec = _assemble(path, reps, defs, vals)
            name = path[0].name
            by_col[name] = rec if name not in by_col else [_merge(a, b) for a, b in zip(by_col[name], rec)]
        if not isinstance(nrows, int) or nrows < 0 or any(len(v) != nrows for v in by_col.values()):
            raise ParquetError("corrupt Parquet row group (row count does not match the column data)")
        for i in range(nrows):
            rows.append({c: _finish(top[c], by_col[c][i]) if c in by_col else None for c in want})
    return rows
