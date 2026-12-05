"""``evalsuite``: evaluate, compare, report, plot and benchmark from the command line.

Examples::

    evalsuite evaluate predictions.csv --y-true label --y-pred pred --y-prob prob
    evalsuite report predictions.csv --y-true label --y-pred pred --format markdown
    evalsuite compare predictions.csv --y-true label --pred lr=pred_lr --pred rf=pred_rf \\
        --prob lr=p_lr --prob rf=p_rf
    evalsuite plot roc predictions.csv --y-true label --y-prob prob --output roc.png
    evalsuite metrics --category regression
    evalsuite info classification.mcc
    evalsuite benchmark --quick
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from typing import Any, Optional

from ..core.exceptions import EvalSuiteError
from ..version import __version__

FORMATS = ("text", "json", "csv", "markdown", "latex", "html")
_EXT = {
    ".json": "json",
    ".csv": "csv",
    ".md": "markdown",
    ".tex": "latex",
    ".html": "html",
    ".htm": "html",
    ".txt": "text",
}


class CLIError(Exception):
    """A user-facing error: printed without a traceback, exit code 2."""


# ---- input ---------------------------------------------------------------------------------------
def read_table(path: str) -> Any:
    try:
        import pandas as pd
    except ImportError:  # EvalSuite's own reader
        return _read_without_pandas(path)
    if path == "-":
        return pd.read_csv(sys.stdin)
    if not os.path.exists(path):
        raise CLIError(f"File not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".tsv", ".tab"):
            return pd.read_csv(path, sep="\t")
        if ext == ".parquet":
            return pd.read_parquet(path)
        if ext in (".json", ".jsonl"):
            return pd.read_json(path, lines=ext == ".jsonl")
        return pd.read_csv(path)
    except ImportError as exc:
        raise CLIError(f"Reading {ext} files needs an extra package: {exc}") from exc
    except Exception as exc:
        raise CLIError(f"Could not read {path}: {exc}") from exc


def _read_without_pandas(path: str) -> Any:
    from .._table import read_table as own

    if path == "-":
        return own(sys.stdin)
    if not os.path.exists(path):
        raise CLIError(f"File not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".parquet":
        raise CLIError("Reading Parquet files needs pandas (pip install pandas pyarrow).")
    try:
        if ext in (".json", ".jsonl"):
            return own(path, kind=ext[1:])
        return own(path, sep="\t" if ext in (".tsv", ".tab") else ",")
    except Exception as exc:
        raise CLIError(f"Could not read {path}: {exc}") from exc


def column(df: Any, name: str, role: str) -> Any:
    if name not in df.columns:
        raise CLIError(
            f"Column '{name}' ({role}) not found. Columns in the file: {', '.join(map(str, df.columns))}."
        )
    return df[name].to_numpy()


def columns(df: Any, names: Sequence[str], role: str) -> Any:
    import numpy as np

    cols = [column(df, n, role) for n in names]
    return cols[0] if len(cols) == 1 else np.column_stack(cols)


def pairs(items: Optional[Sequence[str]], flag: str) -> dict[str, list[str]]:
    """``name=col`` or ``name=col1,col2,col3`` (multiclass probabilities) -> {name: [cols]}."""
    out: dict[str, list[str]] = {}
    for item in items or []:
        name, sep, cols = item.partition("=")
        if not sep or not name or not cols:
            raise CLIError(f"{flag} expects NAME=COLUMN (or NAME=COL1,COL2,... for multiclass); got '{item}'.")
        out[name] = [c for c in cols.split(",") if c]
    return out


def metric_list(text: Optional[str]) -> Optional[list[str]]:
    return [m.strip() for m in text.split(",") if m.strip()] if text else None


def label_value(text: Optional[str]) -> Any:
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return text


# ---- output --------------------------------------------------------------------------------------
def render(obj: Any, fmt: str, digits: int) -> str:
    if fmt == "text":
        return obj.summary(digits=digits) if hasattr(obj, "summary") else str(obj)
    if fmt == "json":
        return str(obj.to_json())
    if fmt == "csv":
        return str(obj.to_csv())
    if fmt == "markdown":
        return str(obj.to_markdown(digits=digits))
    if fmt == "latex":
        return str(obj.to_latex(digits=digits))
    return str(obj.to_html(digits=digits, full=True))


def emit(obj: Any, args: argparse.Namespace) -> None:
    fmt = args.format
    if fmt is None:
        fmt = _EXT.get(os.path.splitext(args.output)[1].lower(), "text") if args.output else "text"
    text = render(obj, fmt, args.digits)
    if not text.endswith("\n"):
        text += "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        print(f"Wrote {fmt} to {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(text)


def add_output(p: argparse.ArgumentParser, digits: int = 4) -> None:
    p.add_argument(
        "--format",
        "-f",
        choices=FORMATS,
        default=None,
        help="output format (default: from --output extension, else text)",
    )
    p.add_argument("--output", "-o", help="write to this file instead of standard output")
    p.add_argument("--digits", type=int, default=digits, help=f"decimal places (default {digits})")


def add_targets(p: argparse.ArgumentParser, pred_required: bool = False) -> None:
    p.add_argument(
        "file", help="CSV/TSV/Parquet/JSON file with one row per observation ('-' reads CSV from stdin)"
    )
    p.add_argument("--y-true", required=True, metavar="COL", help="column with the true labels or values")
    p.add_argument(
        "--y-pred", required=pred_required, metavar="COL", help="column with predicted labels or values"
    )
    p.add_argument(
        "--y-prob",
        nargs="+",
        metavar="COL",
        help="probability column(s): one for P(positive), or one per class in label order",
    )
    p.add_argument("--weight", metavar="COL", help="column with sample weights")


# ---- commands ------------------------------------------------------------------------------------
def cmd_evaluate(args: argparse.Namespace) -> int:
    import evalsuite as es

    df = read_table(args.file)
    if not args.y_pred and not args.y_prob:
        raise CLIError("Give --y-pred, --y-prob, or both.")
    result = es.evaluate(
        column(df, args.y_true, "--y-true"),
        column(df, args.y_pred, "--y-pred") if args.y_pred else None,
        y_prob=columns(df, args.y_prob, "--y-prob") if args.y_prob else None,
        task=args.task,
        metrics=metric_list(args.metrics),
        average=args.average,
        pos_label=label_value(args.pos_label),
        sample_weight=column(df, args.weight, "--weight") if args.weight else None,
        baseline_pred=column(df, args.baseline_pred, "--baseline-pred") if args.baseline_pred else None,
        baseline_prob=columns(df, args.baseline_prob, "--baseline-prob") if args.baseline_prob else None,
        clusters=column(df, args.clusters, "--clusters") if args.clusters else None,
        ci=False if args.ci == "none" else args.ci,
    )
    emit(result, args)
    if args.fail_on_regression:
        worse = []
        for m in result.metrics.values():
            p = m.params
            if "baseline_p_adjusted" not in p or p["baseline_p_adjusted"] >= 0.05:
                continue
            ids = [x for x in es.list_metrics() if x.split(".")[-1] == m.metric]
            info = es.metric_info(ids[0]) if ids else None
            higher = True if info is None or info.higher_is_better is None else bool(info.higher_is_better)
            diff = p["baseline_difference"]
            if (diff < 0) if higher else (diff > 0):
                worse.append(f"{m.name} {diff:+.4f} (p={p['baseline_p_adjusted']:.3g})")
        if worse:
            print("Significant regressions against the baseline: " + "; ".join(worse), file=sys.stderr)
            return 1
    status = 0
    if args.check_history:
        from ..workflow import check_regression

        out = check_regression(result, model=args.check_history, dataset=args.dataset, path=args.history)
        if out["baseline"] is None:
            print(f"No recorded evaluation of {args.check_history!r} yet; nothing to compare.", file=sys.stderr)
        elif out["regressed"]:
            rows = "; ".join(f"{r['metric']} {r['previous']:.4g} → {r['current']:.4g}" for r in out["regressed"])
            print("Regressions against the recorded history: " + rows, file=sys.stderr)
            status = 1
    if args.record:
        from ..workflow import record_history

        record_history(result, model=args.record, dataset=args.dataset, path=args.history)
        print(f"Recorded {args.record!r} ({args.dataset}) in the history.", file=sys.stderr)
    return status


def cmd_report(args: argparse.Namespace) -> int:
    import evalsuite as es

    if (
        not (args.y_true and args.y_pred)
        or args.y_prob
        or args.groups
        or (args.output and args.output.endswith(".html"))
    ):
        if args.file == "-":
            raise CLIError("The automatic report needs a file path, not standard input.")
        if args.dry_run:
            from ..auto_report import detect_columns

            df = read_table(args.file)
            found = detect_columns([str(c) for c in df.columns])
            chosen = {
                "target": args.y_true or found["target"],
                "pred": args.y_pred or found["pred"],
                "prob": args.y_prob or found["prob"],
                "groups": args.groups or found["groups"],
                "clusters": args.clusters or found["clusters"],
            }
            print(f"{args.file}: {len(df)} rows, {len(df.columns)} columns")
            given = {"target": args.y_true, "pred": args.y_pred, "prob": args.y_prob}
            for role, col in chosen.items():
                src = "given" if given.get(role) or (role == "groups" and args.groups) else "detected"
                print(f"  {role:<9} {col if col else '—'}" + (f"  ({src})" if col else ""))
            if not chosen["target"]:
                print("  No outcome column found: pass --target COL.")
            return 0
        rep = es.auto_report(
            args.file,
            target=args.y_true,
            pred=args.y_pred,
            prob=args.y_prob[0] if args.y_prob and len(args.y_prob) == 1 else args.y_prob,
            groups=args.groups,
            clusters=args.clusters,
            task=args.task,
            threshold=args.threshold,
            path=args.output,
            title=args.title,
        )
        print(rep.summary())
        return 0
    df = read_table(args.file)
    report = es.classification_report(
        column(df, args.y_true, "--y-true"),
        column(df, args.y_pred, "--y-pred"),
        sample_weight=column(df, args.weight, "--weight") if args.weight else None,
    )
    emit(report, args)
    return 0


def cmd_diagnostic(args: argparse.Namespace) -> int:
    import evalsuite as es

    df = read_table(args.file)
    report = es.diagnostic_report(
        column(df, args.y_true, "--y-true"),
        column(df, args.y_pred, "--y-pred"),
        pos_label=label_value(args.pos_label),
        level=args.level,
    )
    emit(report, args)
    return 0


def cmd_calibration(args: argparse.Namespace) -> int:
    import evalsuite as es

    df = read_table(args.file)
    if not args.y_prob or len(args.y_prob) != 1:
        raise CLIError("calibration needs exactly one --y-prob column (predicted risk of the positive class).")
    report = es.calibration_report(
        column(df, args.y_true, "--y-true"),
        column(df, args.y_prob[0], "--y-prob"),
        n_bins=args.bins,
        strategy=args.strategy,
        n_groups=args.groups,
        pos_label=label_value(args.pos_label),
    )
    emit(report, args)
    return 0


def read_masks(path: str, name: str) -> Any:
    """Masks from .npy / .npz (first array, or the array named like the file stem) or a folder of image
    files (PNG, TIFF, ...; read with Pillow, sorted by file name)."""
    import numpy as np

    if not os.path.exists(path):
        raise CLIError(f"{name}: no such file or folder: {path}")
    if os.path.isdir(path):
        try:
            from PIL import Image
        except ImportError as exc:
            raise CLIError(f"{name}: reading image folders needs Pillow (pip install pillow).") from exc
        files = sorted(
            f for f in os.listdir(path) if f.lower().endswith((".png", ".tif", ".tiff", ".bmp", ".gif", ".jpg"))
        )
        if not files:
            raise CLIError(f"{name}: no image files in {path}.")
        return [np.asarray(Image.open(os.path.join(path, f))) for f in files]
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        return np.load(path, allow_pickle=False)
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if not data.files:
                raise CLIError(f"{name}: {path} contains no arrays.")
            return data[data.files[0]]
    raise CLIError(f"{name}: use a .npy or .npz file, or a folder of mask images.")


def cmd_segmentation(args: argparse.Namespace) -> int:
    import evalsuite as es

    spacing = tuple(float(x) for x in args.spacing.split(",")) if args.spacing else None
    report = es.segmentation_report(
        read_masks(args.y_true, "y_true"),
        read_masks(args.y_pred, "y_pred"),
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
        spacing=spacing,
        aggregate=args.aggregate,
        include_background=not args.no_background,
    )
    emit(report, args)
    if args.plot:
        _save_figure(lambda ax: es.plot.per_class(_report_iou(report), ax=ax), args.plot)
    return 0


def _report_iou(report: Any) -> Any:
    import numpy as np

    from ..core.result import MetricResult

    return MetricResult(
        "iou", "IoU", np.array([r["iou"] for r in report.rows]), labels=tuple(r["name"] for r in report.rows)
    )


def cmd_detection(args: argparse.Namespace) -> int:
    import evalsuite as es

    y_true, y_pred = es.from_coco(args.ground_truth, args.results)
    report = es.detection_report(y_true, y_pred, box_format="xywh", max_detections=args.max_detections)
    emit(report, args)
    if args.plot:
        _save_figure(
            lambda ax: es.plot.detection_pr(y_true, y_pred, ax=ax, box_format="xywh", iou_threshold=0.5), args.plot
        )
    return 0


def cmd_text(args: argparse.Namespace) -> int:
    import evalsuite as es

    df = read_table(args.file)
    preds = [str(v) for v in column(df, args.prediction, "--prediction")]
    ref_cols = [column(df, c, "--reference") for c in args.reference]
    refs = [[str(col[i]) for col in ref_cols if not _missing(col[i])] for i in range(len(preds))]
    if any(not r for r in refs):
        raise CLIError("Every row needs at least one non-empty reference.")
    report = es.text_report(refs, preds, metrics=metric_list(args.metrics))
    emit(report, args)
    return 0


def cmd_leaderboard(args: argparse.Namespace) -> int:
    import evalsuite as es

    runs = (
        {k: v[0] for k, v in pairs(args.run, "--run").items()}
        if args.run
        else {os.path.splitext(os.path.basename(f))[0]: f for f in args.files}
    )
    if not runs:
        raise CLIError("Give each model's outputs: files (named after the file) or --run NAME=FILE.")
    corpus = None
    if args.train_corpus:
        with open(args.train_corpus, encoding="utf-8") as fh:
            corpus = fh.read().split("\n\n")
    lb = es.leaderboard(
        runs,
        scorer=args.scorer,
        benchmark=args.benchmark,
        references=args.references,
        level=args.level,
        alpha=args.alpha,
        train_corpus=corpus,
        random_state=args.seed,
    )
    emit(lb, args)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    import json

    import evalsuite as es

    params: dict[str, Any] = {}
    if args.temperature is not None:
        params["temperature"] = args.temperature
    if args.max_tokens is not None:
        params["max_tokens"] = args.max_tokens
    models = (
        {k: v[0] for k, v in pairs(args.model, "--model").items()}
        if any("=" in m for m in args.model)
        else args.model
    )
    board = es.run_benchmark(
        args.benchmark,
        models,
        limit=args.limit,
        split=args.split,
        system=args.system,
        cache=not args.no_cache,
        concurrency=args.concurrency,
        base_url=args.base_url,
        random_state=args.seed,
        **params,
    )
    if args.save_runs:
        os.makedirs(args.save_runs, exist_ok=True)
        for name, recs in board.runs.items():
            safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
            with open(os.path.join(args.save_runs, f"{safe}.jsonl"), "w", encoding="utf-8") as fh:
                fh.writelines(json.dumps(r, default=str) + "\n" for r in recs)
    emit(board, args)
    return 0


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and v != v) or (isinstance(v, str) and not v.strip())


def cmd_compare(args: argparse.Namespace) -> int:
    import evalsuite as es

    from ..auto_report import detect_columns, detect_models

    df = read_table(args.file)
    names = [str(c) for c in df.columns]
    if not args.pred and not args.prob:  # detect pred_<model> / prob_<model> columns
        found = detect_models(names)
        if found["pred"] and found["prob"] and set(found["prob"]) != set(found["pred"]):
            print("Only some models have probability columns; comparing on predictions.", file=sys.stderr)
            found["prob"] = {}
        args.pred = [f"{m}={c}" for m, c in found["pred"].items()] or None
        args.prob = [f"{m}={c}" for m, c in found["prob"].items()] or None
        if args.pred or args.prob:
            shown = ", ".join(f"{m} ({c})" for d in found.values() for m, c in d.items())
            print(f"Detected models: {shown}", file=sys.stderr)
    if not args.y_true:
        args.y_true = detect_columns(names)["target"]
        if not args.y_true:
            raise CLIError("Could not find the outcome column; name it with --y-true.")
        print(f"Detected outcome column: {args.y_true}", file=sys.stderr)
    preds = {k: columns(df, v, "--pred") for k, v in pairs(args.pred, "--pred").items()}
    probs = {k: columns(df, v, "--prob") for k, v in pairs(args.prob, "--prob").items()}
    if len(set(preds) | set(probs)) < 2:
        raise CLIError(
            "compare needs at least two models: --pred NAME=COL (and/or --prob NAME=COL), twice or more."
        )
    result = es.compare(
        column(df, args.y_true, "--y-true"),
        preds or None,
        probabilities=probs or None,
        metrics=metric_list(args.metrics),
        baseline=args.baseline,
        level=args.level,
        alpha=args.alpha,
        n_resamples=args.resamples,
        correction=args.correction,
        random_state=args.seed,
    )
    emit(result, args)
    if args.plot:
        _save_figure(lambda ax: es.plot.comparison(result, ax=ax), args.plot)
    return 0


def _save_figure(draw: Any, path: str) -> None:
    from ..plot import _plt

    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 4.4), layout="constrained")
    draw(ax)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Wrote figure to {path}", file=sys.stderr)


def cmd_plot(args: argparse.Namespace) -> int:
    import evalsuite as es

    df = read_table(args.file)
    y = column(df, args.y_true, "--y-true")
    kind = args.kind
    if kind in ("roc", "pr", "calibration", "decision"):
        if not args.y_prob:
            raise CLIError(f"'{kind}' needs --y-prob.")
        prob = columns(df, args.y_prob, "--y-prob")
        fn: Any = {
            "roc": es.plot.roc,
            "pr": es.plot.pr,
            "calibration": es.plot.calibration,
            "decision": es.plot.decision_curve,
        }[kind]
        _save_figure(lambda ax: fn(y, prob, ax=ax), args.output)
    else:
        if not args.y_pred:
            raise CLIError(f"'{kind}' needs --y-pred.")
        pred = column(df, args.y_pred, "--y-pred")
        if kind == "confusion":
            _save_figure(
                lambda ax: es.plot.confusion_matrix(y, pred, ax=ax, normalize=args.normalize), args.output
            )
        else:
            _save_figure(
                lambda ax: es.plot.residuals(
                    y, pred, ax=ax, kind="predicted" if kind == "predicted" else "residuals"
                ),
                args.output,
            )
    return 0


def cmd_metrics(args: argparse.Namespace) -> int:
    import evalsuite as es

    for mid in es.list_metrics(args.category):
        info = es.metric_info(mid)
        print(f"{mid:<45} {info.name}")
    return 0


def cmd_upgrade(args: argparse.Namespace) -> int:
    from .._update import check_for_update, upgrade

    info = check_for_update()
    if info.latest is None and not args.force:
        print(f"evalsuite-python {info.installed}: PyPI could not be reached; upgrading anyway.", file=sys.stderr)
    elif not info.update_available and not args.force:
        print(f"evalsuite-python {info.installed} is the latest release.")
        return 0
    elif info.latest is not None:
        print(f"Upgrading evalsuite-python {info.installed} -> {info.latest} ...")
    if args.check:
        return 0
    return upgrade()


def cmd_cache(args: argparse.Namespace) -> int:
    from ..cache import _human, cache_info, clear_cache

    if args.action == "info":
        print(cache_info().summary())
        return 0
    everything = args.older_than is None and args.max_size is None
    if everything and not (args.yes or args.dry_run):
        info = cache_info()
        if not info.entries:
            print(f"The cache is already empty ({info.path}).")
            return 0
        answer = input(
            f"Delete all {len(info.entries)} cache entries ({_human(info.size_bytes)}) in {info.path}? [y/N] "
        )
        if answer.strip().lower() not in ("y", "yes"):
            print("Nothing deleted.")
            return 1
    out = clear_cache(older_than=args.older_than, max_size=args.max_size, dry_run=args.dry_run)
    verb = "Would free" if args.dry_run else "Freed"
    k = len(out["removed"])
    print(f"{verb} {_human(out['freed_bytes'])} ({k} entr{'y' if k == 1 else 'ies'}) in {out['path']}.")
    for name in out["removed"][:20]:
        print(f"  {name}")
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    from ..workflow import check_regression, load_history

    entries = load_history(model=args.model, dataset=args.dataset, path=args.file)
    if args.action == "list":
        if not entries:
            print("No evaluations recorded yet (es.record_history(result, model=...)).")
            return 0
        for e in entries[-args.last :]:
            shown = {k: v for k, v in e["metrics"].items() if not k.endswith(("_ci_low", "_ci_high"))}
            vals = ", ".join(f"{k}={v:.4g}" for k, v in list(shown.items())[:6])
            print(f"{e['time']}  {e['model']:<16} {e['dataset']:<14} {vals}")
        return 0
    if args.action == "html":
        from ..workflow import history_html

        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(history_html(entries))
        print(f"Wrote {len(entries)} evaluations to {args.output}")
        return 0
    if args.action == "diff":
        from ..workflow import history_diff

        try:
            a, b = entries[args.entries[0]], entries[args.entries[1]]
        except IndexError:
            raise CLIError(f"There are only {len(entries)} recorded evaluations.") from None
        print(history_diff(a, b))
        return 0
    if len(entries) < 2:
        print("Need at least two recorded evaluations to check for a regression.")
        return 0

    class _Latest:
        def __init__(self, m: dict) -> None:  # type: ignore[type-arg]
            self.metrics = {
                k: {"value": v, "low": m.get(f"{k}_ci_low"), "high": m.get(f"{k}_ci_high")}
                for k, v in m.items()
                if not k.endswith(("_ci_low", "_ci_high"))
            }

    out = check_regression(_Latest(entries[-1]["metrics"]), baseline=entries[-2], tolerance=args.tolerance)
    for r in out["regressed"]:
        print(f"REGRESSION {r['metric']}: {r['previous']:.4g} → {r['current']:.4g}", file=sys.stderr)
    for r in out["improved"]:
        print(f"improved   {r['metric']}: {r['previous']:.4g} → {r['current']:.4g}")
    return 1 if out["regressed"] else 0


def cmd_serve(args: argparse.Namespace) -> int:
    from ..workflow import serve

    serve(args.host, args.port, token=args.token, timeout=args.timeout)
    return 0


def cmd_version(args: argparse.Namespace) -> int:
    from .._update import check_for_update

    info = check_for_update() if args.check else None
    line = f"evalsuite-python {__version__}"
    if info is not None:
        if info.latest is None:
            line += " (could not reach PyPI)"
        elif info.update_available:
            line += f" (latest: {info.latest}; upgrade with: evalsuite upgrade)"
        else:
            line += " (latest)"
    print(line)
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    import evalsuite as es

    try:
        info = es.metric_info(args.metric)
    except KeyError as exc:
        raise CLIError(str(exc).strip("'\"")) from exc
    better = {True: "higher is better", False: "lower is better", None: "closer to 0 is better"}
    print(f"{info.name}  ({info.id})\n")
    print(f"Definition:  {info.definition}")
    print(f"Formula:     {info.formula}")
    print(f"Range:       {info.range} ({better[info.higher_is_better]})")
    print(f"Task:        {info.task}")
    print(f"Needs:       {', '.join(info.input_requirements)}")
    print(f"Python:      es.{info.id.split('.')[-1]}(...)")
    print("References:")
    for ref in info.references:
        print(f"  - {ref}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from ..benchmarks import run_benchmarks

    sizes = (1_000, 10_000) if args.quick else tuple(args.sizes)
    result = run_benchmarks(
        sizes=sizes,
        repeat=args.repeat,
        compare_sklearn=not args.no_sklearn,
        random_state=args.seed,
        suite=args.suite,
    )
    emit(result, args)
    return 0


# ---- parser --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalsuite",
        description="EvalSuite: unified, reproducible evaluation for machine learning and research.",
        epilog="Run 'evalsuite COMMAND --help' for the options of each command.",
    )
    parser.add_argument("--version", action="version", version=f"evalsuite-python {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("evaluate", help="evaluate predictions in a file with a standard or chosen set of metrics")
    add_targets(p)
    p.add_argument("--task", choices=("classification", "regression"), help="default: inferred from the data")
    p.add_argument("--metrics", help="comma-separated metric names, e.g. accuracy,f1,mcc")
    p.add_argument("--average", default="auto", help="binary, micro, macro, weighted, samples (default: auto)")
    p.add_argument("--pos-label", help="positive class for binary metrics (default: 1)")
    p.add_argument("--baseline-pred", help="column with the baseline model's predictions (adds paired tests)")
    p.add_argument("--baseline-prob", nargs="+", help="column(s) with the baseline model's probabilities")
    p.add_argument("--clusters", help="column with a cluster id per row (patient, document): cluster bootstrap")
    p.add_argument(
        "--ci",
        choices=("analytic", "bootstrap", "none"),
        default="analytic",
        help="interval method (default analytic)",
    )
    p.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="exit with code 1 when a metric is significantly worse than the baseline (Holm-adjusted p < 0.05)",
    )
    p.add_argument("--record", metavar="MODEL", help="append this result to the evaluation history as MODEL")
    p.add_argument(
        "--check-history",
        metavar="MODEL",
        help="exit with code 1 when a metric is clearly worse than MODEL's latest recorded evaluation",
    )
    p.add_argument("--dataset", default="default", help="data-set name for the history (default 'default')")
    p.add_argument("--history", metavar="FILE", help="history file (default .evalsuite/history.jsonl)")
    add_output(p)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser(
        "report",
        help="full HTML evaluation report from a predictions file (columns and task detected automatically); "
        "with --y-true and --y-pred, the per-class classification report",
    )
    p.add_argument("file", help="CSV/TSV/Parquet/JSON file with one row per observation")
    p.add_argument("--y-true", "--target", metavar="COL", help="outcome column (detected when omitted)")
    p.add_argument("--y-pred", "--pred", metavar="COL", help="predicted labels or values (detected when omitted)")
    p.add_argument(
        "--y-prob", "--prob", nargs="+", metavar="COL", help="probability column(s) (detected when omitted)"
    )
    p.add_argument("--groups", nargs="+", metavar="COL", help="subgroup columns for the fairness section")
    p.add_argument("--dry-run", action="store_true", help="only show the detected task and columns; write nothing")
    p.add_argument("--clusters", metavar="COL", help="cluster column (e.g. patient id) for clustered intervals")
    p.add_argument("--task", choices=["binary", "multiclass", "regression"], help="override the detected task")
    p.add_argument("--threshold", type=float, default=0.5, help="risk threshold for binary classification")
    p.add_argument("--title", help="report title")
    p.add_argument("--weight", metavar="COL", help="column with sample weights (per-class report only)")
    add_output(p)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("compare", help="compare models on the same test set with CIs and paired tests")
    p.add_argument("file", help="CSV/TSV/Parquet/JSON file with one row per observation")
    p.add_argument("--y-true", metavar="COL", help="outcome column (detected when omitted)")
    p.add_argument(
        "--pred",
        action="append",
        metavar="NAME=COL",
        help="a model's predictions (repeat per model; pred_<model> / prob_<model> columns found if omitted)",
    )
    p.add_argument(
        "--prob", action="append", metavar="NAME=COL[,COL...]", help="a model's probabilities (repeat per model)"
    )
    p.add_argument("--metrics", help="comma-separated metric names")
    p.add_argument("--baseline", help="compare every model with this one instead of all pairs")
    p.add_argument("--level", type=float, default=0.95, help="confidence level (default 0.95)")
    p.add_argument("--alpha", type=float, default=0.05, help="significance level (default 0.05)")
    p.add_argument("--resamples", type=int, default=1000, help="bootstrap resamples (default 1000)")
    p.add_argument("--correction", default="holm", choices=("holm", "bonferroni", "hochberg", "bh", "by"))
    p.add_argument("--seed", type=int, default=0, help="random seed (default 0, for reproducibility)")
    p.add_argument("--plot", metavar="PATH", help="also save a forest plot (needs matplotlib)")
    add_output(p, digits=3)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser(
        "diagnostic",
        help="diagnostic accuracy of a binary test: sensitivity, specificity, PPV, NPV, LR+, LR−, DOR with CIs",
    )
    add_targets(p, pred_required=True)
    p.add_argument("--pos-label", help="positive class (default: 1)")
    p.add_argument("--level", type=float, default=0.95, help="confidence level (default 0.95)")
    add_output(p, digits=3)
    p.set_defaults(func=cmd_diagnostic)

    p = sub.add_parser(
        "calibration", help="calibration of predicted risks: Brier, ECE, MCE, intercept, slope, Hosmer–Lemeshow"
    )
    add_targets(p)
    p.add_argument("--bins", type=int, default=10, help="bins for the calibration curve, ECE and MCE")
    p.add_argument("--strategy", choices=("uniform", "quantile"), default="uniform")
    p.add_argument("--groups", type=int, default=10, help="Hosmer–Lemeshow risk groups (default 10)")
    p.add_argument("--pos-label", help="positive class (default: 1)")
    add_output(p)
    p.set_defaults(func=cmd_calibration)

    p = sub.add_parser(
        "segmentation",
        help="segmentation masks: Dice, IoU, mIoU, Boundary IoU, HD95, ASSD per class",
    )
    p.add_argument("y_true", help="true masks: .npy/.npz (images on the first axis) or a folder of mask images")
    p.add_argument("y_pred", help="predicted masks, same layout as y_true")
    p.add_argument("--num-classes", type=int, help="number of classes (default: largest label + 1)")
    p.add_argument("--ignore-index", type=int, help="label to ignore, e.g. 255")
    p.add_argument("--spacing", help="pixel spacing per axis for surface distances, e.g. 0.8,0.8")
    p.add_argument("--aggregate", choices=("dataset", "image"), default="dataset")
    p.add_argument("--no-background", action="store_true", help="leave class 0 out")
    p.add_argument("--plot", metavar="PATH", help="also save a per-class IoU bar chart")
    add_output(p)
    p.set_defaults(func=cmd_segmentation)

    p = sub.add_parser(
        "detection", help="object detection, COCO protocol: mAP, mAP@.50, mAP@.75, mAR, AP per class"
    )
    p.add_argument("ground_truth", help="COCO ground-truth JSON (images, annotations, categories)")
    p.add_argument("results", help="COCO results JSON (image_id, category_id, bbox, score)")
    p.add_argument("--max-detections", type=int, default=100)
    p.add_argument("--plot", metavar="PATH", help="also save precision-recall curves per class (IoU 0.5)")
    add_output(p, digits=3)
    p.set_defaults(func=cmd_detection)

    p = sub.add_parser(
        "text", help="text generation: BLEU, chrF, chrF++, TER, ROUGE, METEOR, exact match, token F1"
    )
    p.add_argument("file", help="CSV, TSV, Parquet or JSON-lines file with one example per row ('-' for stdin)")
    p.add_argument("--prediction", required=True, help="column with the model output")
    p.add_argument(
        "--reference", required=True, action="append", help="column with a reference (repeat for several)"
    )
    p.add_argument("--metrics", help="comma-separated subset, e.g. bleu,chrf,rouge_l")
    add_output(p)
    p.set_defaults(func=cmd_text)

    p = sub.add_parser(
        "plot", help="save a ROC, PR, calibration, decision-curve, confusion-matrix or residual plot"
    )
    p.add_argument("kind", choices=("roc", "pr", "calibration", "decision", "confusion", "residuals", "predicted"))
    add_targets(p)
    p.add_argument("--normalize", choices=("true", "pred", "all"), help="confusion matrix normalisation")
    p.add_argument("--output", "-o", required=True, help="image file (.png, .pdf, .svg)")
    p.set_defaults(func=cmd_plot)

    from ..llm_benchmarks import BENCHMARKS

    p = sub.add_parser(
        "run",
        help="run models on a benchmark and rank them: download, prompt, score, report in one command",
    )
    p.add_argument("benchmark", choices=sorted(k for k, v in BENCHMARKS.items() if v.scorer != "pass"))
    p.add_argument(
        "--model",
        "-m",
        action="append",
        required=True,
        help="provider:name (e.g. openai:gpt-4o-mini), or NAME=provider:name; repeat for several models",
    )
    p.add_argument("--limit", type=int, help="first N items only")
    p.add_argument("--split", help="dataset split (default: the benchmark's usual one)")
    p.add_argument("--system", help="system prompt")
    p.add_argument("--temperature", type=float)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--concurrency", type=int, default=4, help="parallel requests per model (default 4)")
    p.add_argument("--base-url", help="server URL for compatible / local providers")
    p.add_argument("--no-cache", action="store_true", help="do not reuse cached model answers")
    p.add_argument("--save-runs", metavar="DIR", help="also write each model's answers to DIR/<model>.jsonl")
    p.add_argument("--seed", type=int, default=0, help="random seed for bootstrap intervals (default 0)")
    add_output(p, digits=3)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser(
        "leaderboard",
        help="rank LLMs from their JSONL outputs with confidence intervals, paired tests and data checks",
    )
    p.add_argument("files", nargs="*", help="one JSONL / JSON file per model (the model is named after the file)")
    p.add_argument("--run", action="append", help="NAME=FILE (repeat; instead of positional files)")
    p.add_argument("--references", help="JSONL with id and reference (when the runs do not carry them)")
    p.add_argument(
        "--benchmark",
        choices=sorted(BENCHMARKS),
        help="use that benchmark's scorer (and, with --references from es.load_benchmark, its categories)",
    )
    p.add_argument(
        "--scorer",
        default=None,
        choices=["exact_match", "contains", "gsm8k", "boxed", "math", "choice", "yes_no", "last_line", "numeric"],
        help="how predictions are scored against references (records with 'correct' or 'score' are used as given)",
    )
    p.add_argument("--level", type=float, default=0.95, help="confidence level (default 0.95)")
    p.add_argument("--alpha", type=float, default=0.05, help="significance level for rank groups (default 0.05)")
    p.add_argument(
        "--train-corpus", help="text file of training documents (blank-line separated) to check contamination"
    )
    p.add_argument("--seed", type=int, default=0, help="random seed for bootstrap intervals (default 0)")
    add_output(p, digits=3)
    p.set_defaults(func=cmd_leaderboard)

    p = sub.add_parser(
        "upgrade", help="install the latest EvalSuite release into this Python environment (pip install -U)"
    )
    p.add_argument("--check", action="store_true", help="only report whether a newer release exists")
    p.add_argument("--force", action="store_true", help="run pip even if this is already the latest release")
    p.set_defaults(func=cmd_upgrade)

    p = sub.add_parser("history", help="list recorded evaluations, or check the latest one for regressions")
    p.add_argument(
        "action",
        choices=["list", "check", "html", "diff"],
        help="list; check the latest against the one before; html: a trend page; diff: compare two entries",
    )
    p.add_argument("--output", "-o", default="history.html", help="file for 'html' (default history.html)")
    p.add_argument(
        "--entries",
        nargs=2,
        type=int,
        metavar=("A", "B"),
        default=(-2, -1),
        help="entries for 'diff', by position (default -2 -1: the last two)",
    )
    p.add_argument("--model", help="only this model")
    p.add_argument("--dataset", help="only this data set")
    p.add_argument("--file", help="history file (default .evalsuite/history.jsonl or $EVALSUITE_HISTORY)")
    p.add_argument("--last", type=int, default=20, help="how many entries to list (default 20)")
    p.add_argument("--tolerance", type=float, default=0.0, help="ignore regressions smaller than this")
    p.set_defaults(func=cmd_history)

    p = sub.add_parser("serve", help="run a small JSON HTTP service: POST /evaluate, GET /metrics, GET /health")
    p.add_argument("--host", default="127.0.0.1", help="interface to bind (default 127.0.0.1; 0.0.0.0 in Docker)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--token",
        help="require 'Authorization: Bearer TOKEN' on /evaluate (default: $EVALSUITE_TOKEN if set)",
    )
    p.add_argument("--timeout", type=float, default=30.0, help="seconds to wait for a request body (default 30)")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser(
        "cache", help="show or clear EvalSuite's cache of downloaded data (cleared automatically too)"
    )
    p.add_argument("action", choices=["info", "clear"], help="info: location and size; clear: delete entries")
    p.add_argument("--older-than", help="clear only entries unused for this long, e.g. 30d, 12h, 2w")
    p.add_argument("--max-size", help="clear least recently used entries until the cache is below this, e.g. 1GB")
    p.add_argument("--dry-run", action="store_true", help="list what would be deleted without deleting it")
    p.add_argument("-y", "--yes", action="store_true", help="do not ask before clearing everything")
    p.set_defaults(func=cmd_cache)

    p = sub.add_parser("version", help="show the installed version (--check: compare with PyPI)")
    p.add_argument("--check", action="store_true", help="also look up the latest release on PyPI")
    p.set_defaults(func=cmd_version)

    p = sub.add_parser("metrics", help="list available metrics")
    p.add_argument("--category", choices=("classification", "regression", "clinical", "calibration"))
    p.set_defaults(func=cmd_metrics)

    p = sub.add_parser("info", help="show a metric's definition, formula, range and references")
    p.add_argument("metric", help="metric id, e.g. classification.mcc")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("benchmark", help="time and memory benchmarks (against scikit-learn if installed)")
    p.add_argument("--sizes", type=int, nargs="+", default=[1_000, 100_000, 1_000_000])
    p.add_argument("--quick", action="store_true", help="small sizes only (1k and 10k)")
    p.add_argument("--repeat", type=int, default=5, help="timed repetitions per case; the fastest is reported")
    p.add_argument(
        "--suite",
        choices=("all", "core", "clinical", "vision", "llm", "llmsys", "metrics"),
        default="all",
        help="core: classification/regression; clinical: clinical, calibration, tests; vision: segmentation, "
        "detection; llm: text, retrieval, agreement, structured output; llmsys: v0.5.0 LLM systems; "
        "metrics: one row per metric and statistics function (default all)",
    )
    p.add_argument("--no-sklearn", action="store_true", help="time EvalSuite only (skip reference libraries)")
    p.add_argument("--seed", type=int, default=0)
    add_output(p, digits=3)
    p.set_defaults(func=cmd_benchmark)
    return parser


def _unicode_safe_streams() -> None:
    """Results contain characters such as −, χ², ≥ and ×. On a stream whose encoding cannot represent them
    (for example cp1252 when output is piped on Windows), write UTF-8 to files and pipes, and replace
    unrepresentable characters on interactive consoles, instead of failing."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        reconfigure = getattr(stream, "reconfigure", None)
        if encoding == "utf8" or reconfigure is None:
            continue
        try:
            if stream.isatty():
                reconfigure(errors="replace")
            else:
                reconfigure(encoding="utf-8")
        except (OSError, ValueError):  # pragma: no cover - exotic streams
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    _unicode_safe_streams()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args))
    except (CLIError, EvalSuiteError, ValueError) as exc:
        print(f"evalsuite {args.command}: error: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:  # e.g. piped into `head`
        return 0
