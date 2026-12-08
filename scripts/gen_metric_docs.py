"""Write docs/metrics.md, the metric catalogue, from src/evalsuite/data/metrics.json (the same data that
``evalsuite.explain`` and ``metric_info`` read), so the pages and the package never disagree.

    python scripts/gen_metric_docs.py          # write
    python scripts/gen_metric_docs.py --check  # exit 1 when docs/metrics.md is out of date
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "evalsuite" / "data" / "metrics.json"
OUT = ROOT / "docs" / "metrics.md"
DIRECTION = {True: "higher is better", False: "lower is better", None: "no better direction"}


def render() -> str:
    docs = json.loads(DATA.read_text(encoding="utf-8"))
    groups: dict[str, list[str]] = defaultdict(list)
    for mid in docs:
        groups[mid.split(".")[0]].append(mid)
    out = [
        "# Metric catalogue",
        "",
        f"All {len(docs)} built-in metrics, generated from `evalsuite/data/metrics.json` (the data behind "
        "`evalsuite.explain()` and `evalsuite.metric_info()`).",
        "",
    ]
    for cat in sorted(groups):
        out += [f"## {cat}", ""]
        for mid in sorted(groups[cat]):
            d = docs[mid]
            out += [f"### {d['name']} (`{mid}`)", "", d["definition"], ""]
            out.append(f"- Formula: `{d['formula']}`")
            out.append(f"- Range: {d['range']}; {DIRECTION[d.get('higher_is_better', True)]}")
            out.append(f"- Task: {d['task']}")
            if d.get("input_requirements"):
                out.append("- Needs: " + ", ".join(f"`{x}`" for x in d["input_requirements"]))
            for ref in d.get("references", []):
                out.append(f"- Reference: {ref}")
            out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    text = render()
    if "--check" in sys.argv:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        sys.exit(0 if current == text else 1)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
