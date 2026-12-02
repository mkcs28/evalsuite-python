"""A minimal column table and CSV / TSV / JSON / JSON-lines reader, used when pandas is not installed.

Only what ``auto_report`` and the command line need: column names, ``table[name]`` and ``table[[names]]``,
``to_numpy``, ``isna``, ``astype(str)``, ``loc[mask]`` and ``len``. Column types are inferred as pandas'
``read_csv`` does for ordinary files: integers (floats when a value is missing), floats, booleans, otherwise
strings, with pandas' default missing-value markers. With pandas installed, pandas reads the file instead.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Iterable, Sequence
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import NDArray

__all__ = ["Table", "read_table"]

NA_VALUES = frozenset(
    [
        "",
        "#N/A",
        "#N/A N/A",
        "#NA",
        "-1.#IND",
        "-1.#QNAN",
        "-NaN",
        "-nan",
        "1.#IND",
        "1.#QNAN",
        "<NA>",
        "N/A",
        "NA",
        "NULL",
        "NaN",
        "None",
        "n/a",
        "nan",
        "null",
    ]
)
_TRUE = frozenset(["True", "TRUE", "true"])
_FALSE = frozenset(["False", "FALSE", "false"])


def _infer(raw: Sequence[Optional[str]]) -> NDArray[Any]:
    """One text column to a typed array, as pandas infers it."""
    vals = [None if v is None or v in NA_VALUES else v for v in raw]
    present = [v for v in vals if v is not None]
    missing = len(present) < len(vals)
    if not present:
        return np.full(len(vals), np.nan)
    try:
        ints = [int(v) for v in present]
        if not missing:
            return np.asarray(ints, dtype=np.int64)
        return np.asarray([math.nan if v is None else float(int(v)) for v in vals], dtype=np.float64)
    except (ValueError, OverflowError):
        pass
    try:
        [float(v) for v in present]
        return np.asarray([math.nan if v is None else float(v) for v in vals], dtype=np.float64)
    except ValueError:
        pass
    if all(v in _TRUE or v in _FALSE for v in present):
        if not missing:
            return np.asarray([v in _TRUE for v in present], dtype=bool)
        return np.asarray([math.nan if v is None else (v in _TRUE) for v in vals], dtype=object)
    return np.asarray([math.nan if v is None else v for v in vals], dtype=object)


def _from_values(raw: Sequence[Any]) -> NDArray[Any]:
    """A column of already-typed (JSON) values to an array."""
    vals = [math.nan if v is None else v for v in raw]
    if all(isinstance(v, bool) for v in vals):
        return np.asarray(vals, dtype=bool)
    if all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
        return np.asarray(vals, dtype=np.int64)
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        return np.asarray(vals, dtype=np.float64)
    return np.asarray(vals, dtype=object)


def _isna(a: NDArray[Any]) -> NDArray[np.bool_]:
    if a.dtype.kind == "f":
        return np.isnan(a)
    if a.dtype.kind == "O":
        return np.asarray([v is None or (isinstance(v, float) and math.isnan(v)) for v in a.tolist()], dtype=bool)
    return np.zeros(a.shape[0], dtype=bool)


class Column:
    """One column: ``to_numpy``, ``astype``, ``isna``, ``dtype``."""

    def __init__(self, data: NDArray[Any]) -> None:
        self._a = data

    @property
    def dtype(self) -> Any:
        return self._a.dtype

    def to_numpy(self, dtype: Any = None) -> NDArray[Any]:
        return self._a.astype(dtype) if dtype is not None else self._a.copy()

    def astype(self, dtype: Any) -> Column:
        if dtype is str:
            return Column(np.asarray([str(v) for v in self._a.tolist()], dtype=object))
        return Column(self._a.astype(dtype))

    def isna(self) -> Column:
        return Column(_isna(self._a))

    def __len__(self) -> int:
        return int(self._a.shape[0])


class _Mask:
    def __init__(self, data: NDArray[np.bool_]) -> None:
        self._a = data

    def any(self, axis: int = 0) -> Column:
        return Column(self._a.any(axis=axis))


class _Loc:
    def __init__(self, table: Table) -> None:
        self._t = table

    def __getitem__(self, mask: Any) -> Table:
        m = np.asarray(mask)
        return Table({k: v[m] for k, v in self._t._cols.items()})


class Table:
    """Ordered columns of equal length."""

    def __init__(self, columns: dict[str, NDArray[Any]]) -> None:
        self._cols = {str(k): np.asarray(v) for k, v in columns.items()}
        lens = {v.shape[0] for v in self._cols.values()}
        if len(lens) > 1:
            raise ValueError("All columns must have the same length.")

    @property
    def columns(self) -> list[str]:
        return list(self._cols)

    def __len__(self) -> int:
        return int(next(iter(self._cols.values())).shape[0]) if self._cols else 0

    def __getitem__(self, key: Union[str, list[str]]) -> Any:
        if isinstance(key, list):
            return Table({k: self._cols[k] for k in key})
        return Column(self._cols[key])

    def to_numpy(self, dtype: Any = None) -> NDArray[Any]:
        arr = np.column_stack([self._cols[k] for k in self._cols]) if self._cols else np.zeros((0, 0))
        return arr.astype(dtype) if dtype is not None else arr

    def isna(self) -> _Mask:
        return _Mask(np.column_stack([_isna(v) for v in self._cols.values()]))

    @property
    def loc(self) -> _Loc:
        return _Loc(self)

    def reset_index(self, drop: bool = True) -> Table:
        return self


def _rows_to_table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> Table:
    cols: list[list[Optional[str]]] = [[] for _ in header]
    for r in rows:
        if not r or (len(r) == 1 and r[0] == ""):
            continue  # blank lines are skipped, as pandas does
        for i in range(len(header)):
            cols[i].append(r[i] if i < len(r) else None)
    return Table({h: _infer(c) for h, c in zip(header, cols)})


def read_table(path_or_buffer: Any, *, sep: str = ",", kind: str = "csv") -> Table:
    """Read a CSV / TSV (``kind="csv"``), JSON records or columns (``"json"``) or JSON lines (``"jsonl"``)."""
    if kind in ("json", "jsonl"):
        text = _read_text(path_or_buffer)
        recs: Any = (
            [json.loads(line) for line in text.splitlines() if line.strip()]
            if kind == "jsonl"
            else json.loads(text)
        )
        if isinstance(recs, dict):
            return Table(
                {k: _from_values(list(v.values()) if isinstance(v, dict) else list(v)) for k, v in recs.items()}
            )
        keys: list[str] = []
        for r in recs:
            for k in r:
                if k not in keys:
                    keys.append(k)
        return Table({k: _from_values([r.get(k) for r in recs]) for k in keys})
    reader = csv.reader(io.StringIO(_read_text(path_or_buffer)), delimiter=sep)
    header = next(reader, None)
    if header is None:
        raise ValueError("No columns to parse from file")
    return _rows_to_table(header, reader)


def _read_text(path_or_buffer: Any) -> str:
    if hasattr(path_or_buffer, "read"):
        return str(path_or_buffer.read())
    with open(path_or_buffer, newline="", encoding="utf-8") as fh:
        return fh.read()
