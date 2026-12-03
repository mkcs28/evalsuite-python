"""Fill the conda-forge recipe's version and sdist sha256.

    python scripts/conda_recipe.py --sdist dist/evalsuite_python-2.1.3.tar.gz      # from a local sdist
    python scripts/conda_recipe.py --pypi 2.1.3                                   # from PyPI's published hash

Writes the filled recipe to ``--out`` (default: rewrites ``conda/recipe.yaml`` in place). The release workflow
runs it on the sdist it uploads to PyPI and attaches the result to the GitHub release, so the recipe for a
release always carries that release's hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

RECIPE = Path(__file__).resolve().parent.parent / "conda" / "recipe.yaml"


def from_sdist(path: Path) -> tuple[str, str]:
    m = re.fullmatch(r"evalsuite_python-(.+)\.tar\.gz", path.name)
    if not m:
        sys.exit(f"not an evalsuite-python sdist: {path.name}")
    return m.group(1), hashlib.sha256(path.read_bytes()).hexdigest()


def from_pypi(version: str) -> tuple[str, str]:
    url = f"https://pypi.org/pypi/evalsuite-python/{version}/json"
    with urllib.request.urlopen(url, timeout=60) as resp:
        files = json.load(resp)["urls"]
    for f in files:
        if f["packagetype"] == "sdist":
            return version, str(f["digests"]["sha256"])
    sys.exit(f"evalsuite-python {version} has no sdist on PyPI")


def fill(text: str, version: str, sha256: str) -> str:
    text, n1 = re.subn(r'(?m)^(\s*version:\s*)"[^"]*"', rf'\g<1>"{version}"', text, count=1)
    text, n2 = re.subn(r"(?m)^(\s*sha256:\s*)\S+", rf"\g<1>{sha256}", text, count=1)
    if n1 != 1 or n2 != 1:
        sys.exit("recipe.yaml has no version / sha256 line to fill")
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sdist", type=Path)
    src.add_argument("--pypi", metavar="VERSION")
    ap.add_argument("--recipe", type=Path, default=RECIPE)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    version, sha = from_sdist(args.sdist) if args.sdist else from_pypi(args.pypi)
    out = args.out or args.recipe
    out.write_text(fill(args.recipe.read_text(), version, sha))
    print(f"{out}: version {version}, sha256 {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
