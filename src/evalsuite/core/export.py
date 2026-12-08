"""Shared HTML, CSV and file-saving helpers for every result type."""

from __future__ import annotations

import csv
import html
import io
import os
from collections.abc import Callable, Sequence
from typing import Any, Optional, Union

from .exceptions import InputValidationError

__all__ = ["csv_text", "html_document", "html_table", "save_as"]

PathLike = Union[str, "os.PathLike[str]"]

_CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;margin:2rem;color:#1f2328}
h1{font-size:1.25rem;margin:0 0 .25rem}p.meta{color:#59636e;margin:0 0 1rem;font-size:.875rem}
table.evalsuite{border-collapse:collapse;margin:0 0 1.5rem;font-variant-numeric:tabular-nums}
table.evalsuite caption{text-align:left;font-weight:600;padding:0 0 .5rem}
table.evalsuite th,table.evalsuite td{padding:.35rem .75rem;border-bottom:1px solid #d1d9e0}
table.evalsuite thead th{border-bottom:2px solid #1f2328;text-align:left}
table.evalsuite td.num,table.evalsuite th.num{text-align:right}
table.evalsuite tr.avg td{background:#f6f8fa}table.evalsuite .best{font-weight:700}
"""


def html_table(
    header: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    caption: Optional[str] = None,
    numeric: Optional[Sequence[bool]] = None,
    row_classes: Optional[Sequence[str]] = None,
    bold: Optional[set[tuple[int, int]]] = None,
) -> str:
    """An escaped HTML table with class ``evalsuite``. ``bold`` marks (row, column) cells."""
    numeric = list(numeric) if numeric is not None else [i > 0 for i in range(len(header))]
    out = ['<table class="evalsuite">']
    if caption:
        out.append(f"<caption>{html.escape(caption)}</caption>")
    out.append(
        "<thead><tr>"
        + "".join(
            f'<th{" class=num" if numeric[i] else ""} scope="col">{html.escape(str(h))}</th>'.replace(
                " class=num", ' class="num"'
            )
            for i, h in enumerate(header)
        )
        + "</tr></thead><tbody>"
    )
    for r, row in enumerate(rows):
        cls = f' class="{html.escape(row_classes[r])}"' if row_classes and row_classes[r] else ""
        cells = []
        for c, value in enumerate(row):
            classes = [n for n, on in (("num", numeric[c]), ("best", bool(bold and (r, c) in bold))) if on]
            attr = f' class="{" ".join(classes)}"' if classes else ""
            tag = "th" if c == 0 else "td"
            scope = ' scope="row"' if c == 0 else ""
            cells.append(f"<{tag}{attr}{scope}>{html.escape(str(value))}</{tag}>")
        out.append(f"<tr{cls}>" + "".join(cells) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def html_document(title: str, body: str, meta: Optional[str] = None) -> str:
    """A standalone, dependency-free HTML page (inline CSS, no scripts)."""
    meta_html = f'<p class="meta">{html.escape(meta)}</p>' if meta else ""
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n"
        f"<h1>{html.escape(title)}</h1>\n{meta_html}\n{body}\n</body>\n</html>\n"
    )


def csv_text(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """RFC 4180 CSV. Floats keep full precision; NaN is written as an empty field."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow(["" if isinstance(v, float) and v != v else v for v in row])
    return buf.getvalue()


def file_path(path: Any, name: str = "path") -> str:
    """``path`` as a string; an :class:`InputValidationError` for anything that is not a file path (a number
    would otherwise be taken as an open file descriptor)."""
    if not isinstance(path, (str, os.PathLike)):
        raise InputValidationError(f"{name} must be a file path (a string); got {type(path).__name__}.")
    p = os.fspath(path)
    if not isinstance(p, str) or not p:
        raise InputValidationError(f"{name} must be a non-empty file path.")
    return p


def save_as(path: PathLike, writers: dict[str, Callable[[], str]]) -> str:
    """Write the format chosen by the file extension; returns the path written."""
    p = file_path(path)
    ext = os.path.splitext(p)[1].lower().lstrip(".")
    aliases = {"tex": "latex", "md": "markdown", "htm": "html", "txt": "text"}
    fmt = aliases.get(ext, ext)
    if fmt not in writers:
        exts = ", ".join(sorted({"." + e for e in (*writers, *aliases) if aliases.get(e, e) in writers}))
        raise InputValidationError(f"Cannot save as '.{ext}'. Supported extensions: {exts}.")
    with open(p, "w", encoding="utf-8", newline="") as fh:
        fh.write(writers[fmt]())
    return p


def write_text(text: str, path: Optional[PathLike]) -> str:
    """Write ``text`` to ``path`` (UTF-8, no newline translation) when a path is given; return the text."""
    if path is not None:
        with open(file_path(path), "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
    return text


class ReportMixin:
    """The output methods every report shares, built on the report's own ``summary()``, ``to_dict()`` and
    (for :meth:`save`) ``to_csv()``, ``to_markdown()``, ``to_latex()`` and ``to_html()``."""

    __slots__ = ()

    def __repr__(self) -> str:
        return str(self.summary())  # type: ignore[attr-defined]

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())  # type: ignore[attr-defined]

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        import json

        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)  # type: ignore[attr-defined]


class SavingReportMixin(ReportMixin):
    """:class:`ReportMixin` plus :meth:`save` in the six standard formats."""

    __slots__ = ()

    def save(self, path: PathLike) -> str:
        """Write the report to ``path``; the format follows the extension (.json, .csv, .md, .tex, .html, .txt)."""
        return save_as(
            path,
            {
                "json": self.to_json,
                "csv": self.to_csv,  # type: ignore[attr-defined]
                "markdown": self.to_markdown,  # type: ignore[attr-defined]
                "latex": self.to_latex,  # type: ignore[attr-defined]
                "html": self.to_html,  # type: ignore[attr-defined]
                "text": self.summary,  # type: ignore[attr-defined]
            },
        )


class NanJsonMixin:
    """``to_json()`` from the report's own ``to_dict()``, keeping NaN as ``NaN``."""

    __slots__ = ()

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        import json

        return json.dumps(self.to_dict(), indent=indent)  # type: ignore[attr-defined]


class MarkdownHtmlMixin:
    """``to_html()`` rendered from the report's own ``to_markdown()`` tables."""

    __slots__ = ()

    def to_html(self, *, digits: int = 3) -> str:
        """The Markdown tables as an HTML fragment (escaped), e.g. for :func:`evalsuite.html_report`."""
        from ..html_report import _markdown_tables

        return _markdown_tables(self.to_markdown(digits=digits))  # type: ignore[attr-defined]


def json_lines(text: str) -> list[Any]:
    """The records of JSON-lines text (blank lines skipped). Uses ``orjson`` when it is installed (about 3×
    faster on large model-output files) and Python's ``json`` otherwise; lines ``orjson`` reads differently
    (``NaN``, integers beyond 64 bits) are parsed by ``json``, so the records are the same either way."""
    import json

    try:
        import orjson  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    import re

    long_number = re.compile(
        r"\d{19}"
    ).search  # orjson reads integers beyond 64 bits as floats: leave those to json
    out: list[Any] = []
    for line in text.splitlines():
        if line.strip():
            if long_number(line):
                out.append(json.loads(line))
                continue
            try:
                out.append(orjson.loads(line))
            except orjson.JSONDecodeError:
                out.append(json.loads(line))
    return out
