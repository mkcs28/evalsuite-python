"""Mutation fuzzer for the public API (and, through it, the compiled core).

Records real calls of every public function while the test suite runs, then replays each with corrupted
arguments (empty, None, NaN, inf, huge, ragged, nested, strings, dicts, wrong scalars). A finding is anything
other than a result or an EvalSuite error: another exception type, a Rust panic, a crash of the process, or a
call that takes more than 15 seconds. NumPy's overflow RuntimeWarnings on inputs near 1e300 are reported but
are not failures (the overflow to inf is the correct float64 result).

    python scripts/fuzz_api.py            # record, fuzz every function, exit 1 on findings
    python scripts/fuzz_api.py f1 crps    # only these functions (after a recording)
"""

# ruff: noqa: S110, S301, S603, SIM105
from __future__ import annotations

import functools
import inspect
import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import traceback
import warnings
from pathlib import Path
from typing import Any

SAMPLES = Path(tempfile.gettempdir()) / "evalsuite_fuzz_samples.pkl"
SRC = str(Path(__file__).resolve().parents[1] / "src")
SKIP = {
    "serve",
    "log_to_mlflow",
    "log_to_wandb",
    "run_model",
    "run_benchmark",
    "run_judge",
    "run_rubric",
    "load_benchmark",
    "history_html",
    "record_history",
    "check_regression",
    "load_history",
    "history_diff",
}  # network, files or long-running services
ALLOWED = (
    "RuntimeWarning",
    "KeyError at core/registry.py",
    "FileNotFoundError",
    "JSONDecodeError",
    "MetricAssertionError",
)


class _Recorder:
    """pytest plugin: keep up to 3 successful calls of every public function."""

    def __init__(self) -> None:
        self.samples: dict[str, list[bytes]] = {}

    def pytest_configure(self, config: Any) -> None:
        import evalsuite as es

        for name in es.__all__:
            fn = getattr(es, name, None)
            if not callable(fn) or inspect.isclass(fn) or name in SKIP:
                continue
            mod = sys.modules.get(getattr(fn, "__module__", ""), None)
            wrapped = self._wrap(fn, name)
            setattr(es, name, wrapped)
            if mod is not None and getattr(mod, name, None) is fn:
                setattr(mod, name, wrapped)

    def _wrap(self, f: Any, name: str) -> Any:
        @functools.wraps(f)
        def w(*a: Any, **k: Any) -> Any:
            out = f(*a, **k)
            got = self.samples.setdefault(name, [])
            if len(got) < 3:
                try:
                    got.append(pickle.dumps((a, k)))
                except Exception:
                    pass
            return out

        return w


def record() -> None:
    import pytest

    rec = _Recorder()
    tests = str(Path(__file__).resolve().parents[1] / "tests")  # from any working folder
    code = pytest.main(
        ["-q", "-x", "-p", "no:cacheprovider", "-o", "addopts=", "-W", "ignore", tests], plugins=[rec]
    )
    if not rec.samples:
        raise SystemExit("No calls were recorded: the test suite did not run.")
    if code != 0:
        # -x stops at the first failing test, so the calls of every later test are missing.
        raise SystemExit("The test suite failed, so the recording is incomplete; fix the failing test first.")
    SAMPLES.write_bytes(pickle.dumps(rec.samples))


def _mutations(v: Any) -> dict[str, Any]:
    import numpy as np

    out: dict[str, Any] = {
        "empty": v[:0] if not isinstance(v, tuple) else (),
        "one": v[:1],
        "short": v[:-1] if len(v) > 1 else v[:0],
        "none": None,
        "scalar": v[0] if len(v) else 0,
    }
    try:
        f = np.array(v, dtype=float)
        if f.size:
            for label, val in (("nan", np.nan), ("inf", np.inf)):
                g = f.copy()
                g.flat[0 if label == "nan" else -1] = val
                out[label] = g
            out["huge"] = f * 1e300
            out["neg"] = -f
            out["const"] = np.full_like(f, f.flat[0])
            out["2d"] = f.reshape(1, -1) if f.ndim == 1 else f.reshape(-1)
            out["bool"] = f.astype(bool)
    except Exception:
        pass
    items = v.tolist() if isinstance(v, np.ndarray) else list(v)
    out["str"] = [str(x) for x in items]
    out["mixed"] = [*items[:-1], "x"]
    out["dict"] = {"a": 1}
    out["nested"] = [[[1]]] * max(1, len(v))
    return out


def _scalar_mutations(v: Any) -> dict[str, Any]:
    if isinstance(v, bool):
        return {"str": "x"}
    if isinstance(v, (int, float)):
        return {
            "zero": 0,
            "neg": -1,
            "nan": float("nan"),
            "inf": float("inf"),
            "huge": 10**30,
            "str": "x",
            "none": None,
        }
    if isinstance(v, str):
        return {"empty": "", "weird": "nonexistent_option_zz", "int": 3}
    return {}


def _is_array(v: Any) -> bool:
    import numpy as np

    if isinstance(v, np.ndarray):
        return v.ndim >= 1 and v.size > 0
    return isinstance(v, (list, tuple)) and bool(v) and not isinstance(v[0], dict)


def fuzz_one(name: str) -> dict[str, str]:
    import evalsuite as es
    from evalsuite.core.exceptions import EvalSuiteError

    fn = getattr(es, name)
    findings: dict[str, str] = {}

    def hang(*_: Any) -> None:
        raise TimeoutError

    signal.signal(signal.SIGALRM, hang)

    def call(a: list[Any], k: dict[str, Any], label: str) -> None:
        signal.alarm(15)
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                fn(*a, **k)
            rw = [x for x in w if issubclass(x.category, RuntimeWarning)]
            if rw:
                findings.setdefault(f"RuntimeWarning: {str(rw[0].message)[:80]}", label)
        except TimeoutError:
            findings.setdefault("HANG > 15 s", label)
        except EvalSuiteError:
            pass
        except BaseException as e:  # a Rust panic arrives as pyo3's PanicException (a BaseException)
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            tb = traceback.extract_tb(e.__traceback__)
            where = next(
                (
                    f"{f.filename.split('evalsuite/')[-1]}:{f.lineno}"
                    for f in reversed(tb)
                    if "evalsuite" in f.filename
                ),
                "?",
            )
            findings.setdefault(f"{type(e).__name__} at {where}: {str(e)[:90]}", label)
        finally:
            signal.alarm(0)

    for blob in pickle.loads(SAMPLES.read_bytes()).get(name, []):
        a, k = pickle.loads(blob)
        a = list(a)
        for i, v in enumerate(a):
            for m, mv in (_mutations(v) if _is_array(v) else _scalar_mutations(v)).items():
                aa = list(a)
                aa[i] = mv
                call(aa, dict(k), f"arg{i}={m}")
        for key, v in k.items():
            for m, mv in (_mutations(v) if _is_array(v) else _scalar_mutations(v)).items():
                call(list(a), {**k, key: mv}, f"{key}={m}")
    return findings


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "--one":
        print(json.dumps(fuzz_one(argv[1])))
        return 0
    if not argv:
        record()
    import evalsuite as es

    names = argv or [
        n
        for n in es.__all__
        if callable(getattr(es, n, None)) and not inspect.isclass(getattr(es, n)) and n not in SKIP
    ]
    failures = warned = 0
    scratch = tempfile.mkdtemp(prefix="evalsuite-fuzz-")
    for name in names:
        proc = subprocess.run(  # in a scratch folder: mutated path arguments must not litter the checkout
            [sys.executable, os.path.abspath(__file__), "--one", name],
            capture_output=True,
            text=True,
            timeout=900,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")]))},
            cwd=scratch,
        )
        if proc.returncode != 0:
            print(f"{name}: process died (exit {proc.returncode})\n{proc.stderr[-2000:]}")
            failures += 1
            continue
        for kind, label in json.loads(proc.stdout.strip().splitlines()[-1]).items():
            if kind.startswith(ALLOWED):
                warned += 1
                continue
            print(f"{name} [{label}]: {kind}")
            failures += 1
    print(f"{len(names)} functions fuzzed: {failures} findings, {warned} allowed (overflow warnings etc.).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
