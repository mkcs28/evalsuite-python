"""The public API is locked: a public name, parameter, default, method or field may not disappear or change
without a deliberate refresh of tests/api_snapshot.json (python scripts/api_snapshot.py), which shows up in review.
New names and new optional (keyword) parameters are allowed and only need the refresh."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _current():
    spec = importlib.util.spec_from_file_location("api_snapshot", ROOT / "scripts" / "api_snapshot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.snapshot()


def _compatible(old, new):
    """Every old parameter is still there, in the same order and of the same kind and default; anything added
    after them is optional."""
    if old is None or new is None:
        return old == new
    names = [p[0] for p in new]
    for p in old:
        if p not in new:
            return False
    extra = [p for p in new if p not in old]
    return all(p[2] != "" or p[1] in ("VAR_POSITIONAL", "VAR_KEYWORD") for p in extra) and [
        n for n in names if n in {p[0] for p in old}
    ] == [p[0] for p in old]


def test_public_api_is_unchanged():
    locked = json.loads((ROOT / "tests" / "api_snapshot.json").read_text(encoding="utf-8"))
    now = _current()
    problems = []
    for name, old in locked.items():
        new = now.get(name)
        if new is None:
            problems.append(f"{name}: removed from evalsuite.__all__")
        elif old["kind"] != new["kind"]:
            problems.append(f"{name}: was a {old['kind']}, now a {new['kind']}")
        elif old["kind"] == "function" and not _compatible(old["params"], new["params"]):
            problems.append(f"{name}: parameters changed {old['params']} -> {new['params']}")
        elif old["kind"] == "class":
            if not _compatible(old["init"], new["init"]):
                problems.append(f"{name}(): constructor changed")
            for m, sig in old["methods"].items():
                if m not in new["methods"]:
                    problems.append(f"{name}.{m}: removed")
                elif not _compatible(sig, new["methods"][m]):
                    problems.append(f"{name}.{m}: parameters changed")
            missing = sorted(set(old["fields"]) - set(new["fields"]))
            if missing:
                problems.append(f"{name}: fields removed {missing}")
    assert not problems, "Public API changed (refresh tests/api_snapshot.json only if intended):\n" + "\n".join(
        problems
    )
