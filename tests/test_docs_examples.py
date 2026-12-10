"""The examples on the getting-started and task pages run (so the docs cannot drift from the code)."""

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = [DOCS / "getting-started.md", *sorted((DOCS / "tasks").glob("*.md"))]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_examples_run(page, capsys):
    code = "\n".join(re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.S))
    assert code, f"{page.name} has no examples"
    exec(compile(code, str(page), "exec"), {"__name__": "__docs__"})  # noqa: S102 - our own docs
    capsys.readouterr()
