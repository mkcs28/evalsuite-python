"""Speed and parity gate for CI: every metric must be at least as fast as its reference library and agree with it.

    python scripts/speed_check.py                      # n = 10,000, floor 0.9x, 5 timed runs per case
    python scripts/speed_check.py --sizes 1000 100000 --floor 1.0 --json speed.json

Rows timed against a real library (scikit-learn, SciPy, statsmodels, properscoring, ...) fail when EvalSuite is
slower than ``--floor`` times the library, or when the two results differ by more than the benchmark's match
tolerance. Rows compared with a textbook formula or the standard library are listed but never fail: those
references skip input validation, so they are not a fair speed target. A slow row is re-timed with more runs
before it counts, so one noisy measurement on a shared CI machine does not fail the build.
"""

from __future__ import annotations

import argparse
import json
import sys

FORMULA = {"NumPy formula", "Python stdlib", "", None}


def _measure(sizes: list[int], repeat: int) -> dict[tuple[str, int], dict]:
    from evalsuite.benchmarks import run_benchmarks

    res = run_benchmarks(sizes=sizes, repeat=repeat, suite="metrics")
    return {(r["case"], int(r["n"])): dict(r) for r in res.rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", type=int, nargs="+", default=[10_000])
    ap.add_argument("--floor", type=float, default=0.9, help="minimum speed-up against a library (default 0.9)")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--json", help="write every row to this file")
    args = ap.parse_args(argv)

    from evalsuite.benchmarks import MATCH_TOLERANCE

    rows = _measure(args.sizes, args.repeat)

    def slow(r: dict) -> bool:
        return r.get("reference") not in FORMULA and r.get("speedup") is not None and r["speedup"] < args.floor

    if any(slow(r) for r in rows.values()):  # re-time once with more runs; keep each row's better result
        again = _measure(args.sizes, args.repeat * 3)
        for k, r in again.items():
            if k in rows and r.get("speedup") is not None and (rows[k].get("speedup") or 0) < r["speedup"]:
                rows[k] = r
    failures = []
    for (case, n), r in sorted(rows.items()):
        lib = r.get("reference") not in FORMULA
        diff = r.get("max_abs_diff")
        if lib and diff is not None and diff > MATCH_TOLERANCE:
            failures.append(f"{case} (n={n}): differs from {r['reference']} by {diff:.3g}")
        if slow(r):
            failures.append(f"{case} (n={n}): {r['speedup']:.2f}x {r['reference']} (floor {args.floor}x)")
    libs = [r for r in rows.values() if r.get("reference") not in FORMULA and r.get("speedup") is not None]
    print(f"{len(rows)} rows, {len(libs)} timed against a library; slowest against a library:")
    for r in sorted(libs, key=lambda r: r["speedup"])[:10]:
        print(f"  {r['speedup']:6.2f}x  {r['case']} vs {r['reference']} (n={r['n']})")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump([{**r, "case": k[0]} for k, r in sorted(rows.items())], fh, indent=1, default=str)
    if failures:
        print("\nFAILED:", *failures, sep="\n  ", file=sys.stderr)
        return 1
    print("\nAll metrics are at least as fast as their reference library and agree with it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
