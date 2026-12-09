"""The public API of EvalSuite, as a reviewable snapshot (tests/api_snapshot.json).

Every name in ``evalsuite.__all__``: its kind and, for functions and classes, the signature (parameter names,
kinds and defaults) and the public methods of classes. ``tests/test_api_lock.py`` fails when a public name or
parameter disappears or changes; adding new names or new optional parameters only needs a refresh:

    python scripts/api_snapshot.py            # rewrite the snapshot after an intended change
"""

from __future__ import annotations

import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "tests" / "api_snapshot.json"
_ADDR = re.compile(r" at 0x[0-9a-fA-F]+")


def _params(obj: Any) -> list[list[str]] | None:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    out = []
    for p in sig.parameters.values():
        default = "" if p.default is inspect.Parameter.empty else _ADDR.sub("", repr(p.default))
        out.append([p.name, p.kind.name, default])
    return out


def snapshot() -> dict[str, Any]:
    import evalsuite as es

    api: dict[str, Any] = {}
    for name in sorted(es.__all__):
        obj = getattr(es, name)
        if inspect.isclass(obj):
            methods = {
                m: _params(getattr(obj, m))
                for m in sorted(vars(obj))
                if not m.startswith("_") and callable(getattr(obj, m, None))
            }
            fields = sorted(getattr(obj, "__dataclass_fields__", {}))
            api[name] = {"kind": "class", "init": _params(obj), "methods": methods, "fields": fields}
        elif callable(obj):
            api[name] = {"kind": "function", "params": _params(obj)}
        else:
            api[name] = {"kind": type(obj).__name__}
    return api


if __name__ == "__main__":
    SNAPSHOT.write_text(json.dumps(snapshot(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {SNAPSHOT.relative_to(ROOT)}")
    sys.exit(0)
