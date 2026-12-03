"""One self-contained HTML file for a whole evaluation: tables, intervals, plots and narrative, to attach to a
paper, a pull request or an e-mail.

>>> page = es.html_report(
...     {"Test set": result, "Leaderboard": board, "Fairness": fairness, "Calibration": es.plot.calibration(...)},
...     title="Sepsis model v3 evaluation", path="report.html",
... )

Each section can be any EvalSuite result (``evaluate``, ``compare``, ``leaderboard``, ``report_card``,
``fairness_report``, ``judge_report``, ``rag_report``, sample-size plans, metric results), a Matplotlib figure
(embedded as a PNG), or text (paragraphs; Markdown tables are rendered as tables). The file has inline CSS, no
scripts and no external requests, so it opens anywhere and is safe to share; all text is escaped.
"""

from __future__ import annotations

import base64
import datetime as _dt
import html
import io
import platform
from collections.abc import Mapping, Sequence
from typing import Any, Optional, Union

from .core.exceptions import InputValidationError

__all__ = ["html_report"]

_EXTRA_CSS = """
section{margin:0 0 2rem}h2{font-size:1.05rem;border-bottom:1px solid #d1d9e0;padding-bottom:.25rem}
table{border-collapse:collapse;margin:0 0 1rem;font-variant-numeric:tabular-nums}
td,th{padding:.3rem .7rem;border-bottom:1px solid #e6e9ed;text-align:left}thead th{border-bottom:2px solid #1f2328}
pre{background:#f6f8fa;padding:.75rem;overflow-x:auto;font-size:.85rem}img{max-width:100%;height:auto}
.toc a{margin-right:1rem}footer{color:#59636e;font-size:.8rem;margin-top:3rem}
@media (prefers-color-scheme:dark){body{background:#0d1117;color:#e6edf3}pre{background:#161b22}
td,th{border-color:#30363d}thead th{border-color:#e6edf3}}
"""


def _markdown_tables(text: str) -> str:
    """Paragraphs and pipe tables of a Markdown string as HTML (everything escaped)."""
    out: list[str] = []
    for block in text.strip().split("\n\n"):
        lines = [x for x in block.splitlines() if x.strip()]
        if lines and all(x.strip().startswith("|") for x in lines):
            body = [x for x in lines if not set(x.replace("|", "").strip()) <= set("-: ")]
            cells = [[html.escape(c.strip()) for c in x.strip().strip("|").split("|")] for x in body]
            head = "".join(f"<th>{c}</th>" for c in cells[0])
            rows = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in cells[1:])
            out.append(f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>")
        elif lines and lines[0].startswith("#"):
            level = min(len(lines[0]) - len(lines[0].lstrip("#")) + 2, 6)
            out.append(f"<h{level}>{html.escape(lines[0].lstrip('#').strip())}</h{level}>")
            if len(lines) > 1:
                out.append(_markdown_tables("\n".join(lines[1:])))
        elif lines and all(x.lstrip().startswith(("- ", "* ")) for x in lines):
            items = "".join(f"<li>{html.escape(x.lstrip()[2:])}</li>" for x in lines)
            out.append(f"<ul>{items}</ul>")
        elif lines:
            out.append(f"<p>{html.escape(' '.join(lines))}</p>")
    return "\n".join(out)


def _figure(fig: Any) -> Optional[str]:
    savefig = getattr(fig, "savefig", None)
    if savefig is None and hasattr(fig, "figure") and hasattr(fig.figure, "savefig"):  # an Axes
        savefig = fig.figure.savefig
    if savefig is None:
        return None
    buf = io.BytesIO()
    savefig(buf, format="png", dpi=144, bbox_inches="tight")
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<img alt="figure" src="data:image/png;base64,{data}">'


def _render(item: Any) -> str:
    if item is None:
        return ""
    if isinstance(item, str):
        return _markdown_tables(item)
    img = _figure(item)
    if img is not None:
        return img
    if isinstance(item, (list, tuple)):
        return "\n".join(_render(x) for x in item)
    # results with their own HTML: prefer a table without page chrome
    for attr in ("to_html",):
        fn = getattr(item, attr, None)
        if callable(fn):
            try:
                return str(fn())
            except TypeError:
                pass
    for attr in ("to_markdown",):
        fn = getattr(item, attr, None)
        if callable(fn):
            return _markdown_tables(str(fn()))
    summary = getattr(item, "summary", None)
    text = summary() if callable(summary) else repr(item)
    return f"<pre>{html.escape(str(text))}</pre>"


def html_report(
    sections: Union[Mapping[str, Any], Sequence[Any]],
    *,
    title: str = "Evaluation report",
    intro: Optional[str] = None,
    path: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> str:
    """Build the report and return the HTML (also written to ``path`` when given). ``sections`` maps headings to
    content, or is a list (headings are then taken from each result's kind). ``intro`` is Markdown text placed
    under the title; ``metadata`` adds rows to the provenance footer (data set, model version, ...)."""
    from .version import __version__

    if isinstance(sections, Mapping):
        items = [(str(k), v) for k, v in sections.items()]
    elif isinstance(sections, Sequence) and not isinstance(sections, str):
        items = [
            (type(v).__name__.replace("Result", "").replace("Report", " report") or "Section", v) for v in sections
        ]
    else:
        raise InputValidationError("sections must be a mapping of heading → content or a list of results.")
    if not items:
        raise InputValidationError("html_report needs at least one section.")
    body = [f"<h1>{html.escape(title)}</h1>"]
    if intro:
        body.append(_markdown_tables(intro))
    if len(items) > 2:
        links = "".join(f'<a href="#s{i}">{html.escape(h)}</a>' for i, (h, _) in enumerate(items))
        body.append(f'<nav class="toc">{links}</nav>')
    for i, (heading, content) in enumerate(items):
        body.append(f'<section id="s{i}"><h2>{html.escape(heading)}</h2>\n{_render(content)}</section>')
    now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta = {"Generated": now, "EvalSuite": __version__, "Python": platform.python_version(), **(metadata or {})}
    foot = " · ".join(f"{html.escape(str(k))}: {html.escape(str(v))}" for k, v in meta.items())
    body.append(f"<footer>{foot}</footer>")
    from .core.export import _CSS

    page = (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n<style>{_CSS}{_EXTRA_CSS}</style>\n</head>\n<body>\n"
        + "\n".join(body)
        + "\n</body>\n</html>\n"
    )
    if path is not None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(page)
    return page


_INTERACTIVE_JS = r"""
(function(){
  var defs = __DEFS__;
  var root = document.documentElement;
  try { var t = localStorage.getItem("es-theme"); if (t) root.setAttribute("data-theme", t); } catch (e) {}
  var bar = document.createElement("div"); bar.className = "es-bar";
  var heads = Array.prototype.slice.call(document.querySelectorAll("h2"));
  var sel = document.createElement("select"); sel.setAttribute("aria-label", "Jump to section");
  sel.innerHTML = "<option value=''>Jump to section…</option>";
  heads.forEach(function(h, i){ h.id = h.id || ("s" + i); var o = document.createElement("option");
    o.value = h.id; o.textContent = h.textContent; sel.appendChild(o); });
  sel.onchange = function(){
    if (sel.value) document.getElementById(sel.value).scrollIntoView({behavior: "smooth"}); };
  var q = document.createElement("input"); q.type = "search"; q.placeholder = "Filter rows…";
  q.setAttribute("aria-label", "Filter table rows");
  q.oninput = function(){ var v = q.value.toLowerCase();
    document.querySelectorAll("table tbody tr").forEach(function(tr){
      tr.style.display = !v || tr.textContent.toLowerCase().indexOf(v) >= 0 ? "" : "none"; }); };
  var btn = document.createElement("button"); btn.type = "button"; btn.textContent = "Light / dark";
  btn.onclick = function(){ var cur = root.getAttribute("data-theme") ||
      (window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    var next = cur === "dark" ? "light" : "dark"; root.setAttribute("data-theme", next);
    try { localStorage.setItem("es-theme", next); } catch (e) {} };
  if (heads.length > 1) bar.appendChild(sel); bar.appendChild(q); bar.appendChild(btn);
  var h1 = document.querySelector("h1"); (h1 || document.body.firstChild).insertAdjacentElement("afterend", bar);
  document.querySelectorAll("table").forEach(function(tb){
    var ths = tb.querySelectorAll("thead th"); if (!ths.length) ths = tb.querySelectorAll("tr:first-child th");
    ths.forEach(function(th, col){ th.classList.add("es-sort"); th.title = "Sort";
      th.onclick = function(){ var body = tb.tBodies[0]; if (!body) return;
        var asc = th.getAttribute("data-dir") !== "asc";
        ths.forEach(function(x){ x.removeAttribute("data-dir"); });
        th.setAttribute("data-dir", asc ? "asc" : "desc");
        var rows = Array.prototype.slice.call(body.rows);
        var key = function(r){ var c = r.cells[col]; var t = c ? c.textContent.trim() : "";
          var n = parseFloat(t.replace(/[^0-9eE+\-.]/g, "")); return isNaN(n) ? t.toLowerCase() : n; };
        rows.sort(function(a, b){ var x = key(a), y = key(b);
          return (x < y ? -1 : x > y ? 1 : 0) * (asc ? 1 : -1); });
        rows.forEach(function(r){ body.appendChild(r); }); }; }); });
  document.querySelectorAll("td:first-child, th[scope=row]").forEach(function(td){
    var k = td.textContent.trim(); var d = defs[k] || defs[k.toLowerCase()];
    if (d) { td.title = d; td.classList.add("es-def"); } });
})();
"""

_INTERACTIVE_CSS = (
    ".es-bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0 16px;position:sticky;top:0;"
    "padding:8px 0;background:inherit;z-index:2}.es-bar select,.es-bar input,.es-bar button{font:inherit;"
    "padding:5px 8px;border-radius:6px;border:1px solid #8884;background:transparent;color:inherit}"
    ".es-bar input{flex:1;min-width:140px}.es-sort{cursor:pointer;user-select:none}"
    ".es-sort[data-dir=asc]::after{content:' ▲';font-size:.75em}.es-sort[data-dir=desc]::after{content:' ▼';"
    "font-size:.75em}.es-def{text-decoration:underline dotted;text-underline-offset:3px;cursor:help}"
    ":root[data-theme=dark] body{background:#141416;color:#ececf0}:root[data-theme=dark] a{color:#8ea2ff}"
    ":root[data-theme=dark] th,:root[data-theme=dark] td{border-color:#2b2b31}"
    ":root[data-theme=light] body{background:#fff;color:#1d1d1f}"
    "table{display:block;overflow-x:auto;max-width:100%}"
)


def make_interactive(page: str) -> str:
    """Add sortable tables, a row filter, a section menu, metric definitions on hover and a light / dark
    switch to an EvalSuite HTML page. The page stays one self-contained file (a small inline script)."""
    import json as _json

    from .core.registry import _REGISTRY, _load_all

    if not isinstance(page, str):
        raise InputValidationError(
            f"page must be an HTML string (an EvalSuite report); got {type(page).__name__}."
        )

    _load_all()
    defs: dict[str, str] = {}
    for key, info in _REGISTRY.items():
        defs.setdefault(info.name, info.definition)
        defs.setdefault(key.split(".")[-1], info.definition)
    script = _INTERACTIVE_JS.replace("__DEFS__", _json.dumps(defs).replace("</", "<\\/"))
    extra = f"<style>{_INTERACTIVE_CSS}</style>"
    # the outer document's head comes first and its body closes last (sections may embed whole documents)
    i = page.find("<head>")
    page = page[: i + 6] + extra + page[i + 6 :] if i >= 0 else extra + page
    tail = f"<script>{script}</script>"
    j = page.rfind("</body>")
    return page[:j] + tail + page[j:] if j >= 0 else page + tail
