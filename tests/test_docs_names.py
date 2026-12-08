"""Every ``es.`` / ``evalsuite.`` name the docs mention exists, and every Python sketch in them parses."""

import ast
import importlib
import re
from pathlib import Path

import pytest

import evalsuite as es

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]


def _resolve(path: str) -> bool:
    obj = es
    for part in path.split("."):
        if hasattr(obj, part):
            obj = getattr(obj, part)
            continue
        try:
            obj = importlib.import_module(f"{obj.__name__}.{part}")
        except Exception:
            return False
    return True


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_names_exist_and_sketches_parse(doc):
    text = doc.read_text(encoding="utf-8")
    missing = sorted(
        {
            m.group(1).rstrip(".")
            for m in re.finditer(r"(?<![\w/.])(?:es|evalsuite)\.([a-z_][\w.]*)", text)
            if not m.group(1).rstrip(".").endswith(("md", "py", "toml", "h"))
        }
        - {"metrics"}  # the WebAssembly binding's own es.metrics() (rust/evalsuite-wasm)
    )
    assert [n for n in missing if not _resolve(n)] == []
    for block in re.findall(r"```python\n(.*?)```", text, flags=re.S):
        ast.parse(block)


def test_metric_catalogue_page_is_current():
    import subprocess
    import sys

    script = ROOT / "scripts" / "gen_metric_docs.py"
    assert subprocess.run([sys.executable, str(script), "--check"], check=False).returncode == 0  # noqa: S603
