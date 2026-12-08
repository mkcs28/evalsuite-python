"""Speed and memory benchmarks against reference implementations.

Each case times the fastest of ``repeat`` runs (after one warm-up) and measures peak traced memory with
``tracemalloc`` (NumPy reports its allocations to it). EvalSuite and the reference compute the same
quantities on the same data, and the largest absolute difference between their results is reported, so
speed is never shown for numbers that disagree.

References: scikit-learn for classification and regression (``suite="core"``); scikit-learn, statsmodels
and SciPy for the v0.2.0 clinical, calibration and statistics functions (``suite="clinical"``);
scikit-learn, SciPy and pycocotools for segmentation and detection (``suite="vision"``). A case
whose reference library is not installed is timed for EvalSuite only.

    >>> from evalsuite.benchmarks import run_benchmarks
    >>> print(run_benchmarks(sizes=(10_000,), repeat=3))  # doctest: +SKIP
"""

from __future__ import annotations

import contextlib
import importlib
import json
import platform
import re
import time
import tracemalloc
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, cast

import numpy as np

from .core.exceptions import InputValidationError, OptionalDependencyError
from .core.frozen import FrozenMapping
from .core.options import make_rng
from .core.result import _json_safe, _latex_escape, _latex_table

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["BenchmarkResult", "run_benchmarks"]

_HEADER = (
    "case",
    "n",
    "reference",
    "evalsuite_ms",
    "reference_ms",
    "speedup",
    "evalsuite_peak_mb",
    "reference_peak_mb",
    "max_abs_diff",
)

Case = tuple[str, str, Callable[[], Any], Optional[Callable[[], Any]]]


def _measure(fn: Callable[[], Any], repeat: int) -> tuple[float, float, Any]:
    """(fastest seconds, peak MiB, result)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fn()  # warm-up
        best = float("inf")
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t0)
        tracemalloc.start()
        try:
            fn()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    return best, peak / 2**20, result


def _core_cases(n: int, rng: np.random.Generator) -> list[Case]:
    import evalsuite as es

    y = rng.integers(0, 2, n)
    p = np.where(rng.random(n) < 0.8, y, 1 - y)
    prob = 1 / (1 + np.exp(-(2.0 * (y - 0.5) + rng.normal(0, 1, n))))
    yk = rng.integers(0, 10, n)
    pk = np.where(rng.random(n) < 0.7, yk, rng.integers(0, 10, n))
    yr = rng.normal(10, 3, n)
    pr = yr + rng.normal(0, 1, n)
    names = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "specificity", "mcc", "cohen_kappa"]

    def es_binary() -> list[float]:
        r = es.evaluate(y, p, metrics=names)
        return [float(r[m]) for m in names]

    def es_reg() -> list[float]:
        r = es.evaluate(yr, pr, metrics=["mae", "mse", "rmse", "r2"])
        return [float(r[m]) for m in ("mae", "mse", "rmse", "r2")]

    cases: list[Case] = [
        ("binary: 8 label metrics via evaluate()", "scikit-learn", es_binary, None),
        ("10 classes: macro F1", "scikit-learn", lambda: [float(es.f1(yk, pk, average="macro"))], None),
        ("binary: ROC AUC", "scikit-learn", lambda: [float(es.roc_auc(y, prob))], None),
        ("regression: MAE, MSE, RMSE, R² via evaluate()", "scikit-learn", es_reg, None),
    ]
    try:
        import sklearn.metrics as skm  # type: ignore[import-untyped]
    except ImportError:
        return cases

    def sk_binary() -> list[float]:
        return [
            skm.accuracy_score(y, p),
            skm.balanced_accuracy_score(y, p),
            skm.precision_score(y, p),
            skm.recall_score(y, p),
            skm.f1_score(y, p),
            skm.recall_score(y, p, pos_label=0),
            skm.matthews_corrcoef(y, p),
            skm.cohen_kappa_score(y, p),
        ]

    def sk_reg() -> list[float]:
        mse = skm.mean_squared_error(yr, pr)
        return [skm.mean_absolute_error(yr, pr), mse, float(np.sqrt(mse)), skm.r2_score(yr, pr)]

    sk = [sk_binary, lambda: [skm.f1_score(yk, pk, average="macro")], lambda: [skm.roc_auc_score(y, prob)], sk_reg]
    return [(name, ref, es_fn, sk_fn) for (name, ref, es_fn, _), sk_fn in zip(cases, sk)]


def _vision_cases(n: int, rng: np.random.Generator) -> list[Case]:
    """v0.3.0: segmentation overlap and surface distance (n = pixels) and COCO detection (n / 1000 images)."""
    import evalsuite as es

    side = 64
    n_img = max(1, n // (side * side))
    k = 5
    yy, xx = np.ogrid[:side, :side]
    true = np.zeros((n_img, side, side), dtype=np.int64)
    for i in range(n_img):
        for c in range(1, k):
            cy, cx, r = rng.integers(8, side - 8), rng.integers(8, side - 8), rng.integers(4, 14)
            true[i][(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = c
    pred = np.roll(true, 1, axis=2)
    noise = rng.random(pred.shape) < 0.02
    pred[noise] = rng.integers(0, k, int(noise.sum()))
    labels = list(range(k))

    def es_overlap() -> list[float]:
        d = np.asarray(es.dice(true, pred, average=None).value)
        j = np.asarray(es.iou(true, pred, average=None).value)
        return [*d, *j]

    n_hd = min(n_img, 50)

    def es_hd() -> list[float]:
        return [float(es.hausdorff_distance(true[i], pred[i], labels=[k - 1])) for i in range(n_hd)]

    n_det = max(10, n // 1000)
    y_true, y_pred = [], []
    for _ in range(n_det):
        m = int(rng.integers(1, 8))
        xy = rng.uniform(0, 500, (m, 2))
        wh = rng.uniform(8, 160, (m, 2))
        boxes = np.column_stack([xy, xy + wh])
        lab = rng.integers(1, 6, m)
        y_true.append({"boxes": boxes, "labels": lab, "iscrowd": np.zeros(m, int)})
        jitter = boxes + rng.normal(0, 4, boxes.shape)
        jitter[:, 2:] = np.maximum(jitter[:, 2:], jitter[:, :2] + 1)
        extra = rng.uniform(0, 500, (3, 2))
        fp = np.column_stack([extra, extra + rng.uniform(10, 80, (3, 2))])
        y_pred.append(
            {
                "boxes": np.vstack([jitter, fp]),
                "labels": np.r_[lab, rng.integers(1, 6, 3)],
                "scores": rng.random(m + 3),
            }
        )

    def es_map() -> list[float]:
        r = es.detection_report(y_true, y_pred)
        return [r["map"], r["map_50"], r["map_75"], r["mar_100"]]

    cases: list[Case] = [
        ("segmentation: Dice and IoU per class (n = pixels)", "scikit-learn", es_overlap, None),
        (f"segmentation: Hausdorff distance ({n_hd} image{'s' if n_hd != 1 else ''})", "SciPy", es_hd, None),
        (f"detection: COCO evaluation ({n_det} images)", "pycocotools", es_map, None),
    ]
    refs: dict[str, Callable[[], Any]] = {}
    try:
        import sklearn.metrics as skm

        def sk_overlap() -> list[float]:
            ft, fp_ = true.ravel(), pred.ravel()
            return [
                *skm.f1_score(ft, fp_, labels=labels, average=None),
                *skm.jaccard_score(ft, fp_, labels=labels, average=None),
            ]

        refs[cases[0][0]] = sk_overlap
    except ImportError:
        pass
    try:
        from scipy import ndimage
        from scipy.spatial.distance import directed_hausdorff
    except ImportError:  # no SciPy: no reference timing for Hausdorff
        ndimage = None

    def scipy_hd() -> list[float]:
        out = []
        for i in range(n_hd):
            pts = []
            for m_ in (true[i] == k - 1, pred[i] == k - 1):
                er = ndimage.binary_erosion(m_, structure=ndimage.generate_binary_structure(2, 1), border_value=0)
                pts.append(np.argwhere(m_ & ~er).astype(float))
            out.append(max(directed_hausdorff(pts[0], pts[1])[0], directed_hausdorff(pts[1], pts[0])[0]))
        return out

    if ndimage is not None:
        refs[cases[1][0]] = scipy_hd
    try:
        import contextlib as _ctx
        import io

        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        def coco_map() -> list[float]:
            images, anns, dets, aid = [], [], [], 1
            for i, (t, p) in enumerate(zip(y_true, y_pred)):
                images.append({"id": i + 1})
                for b, c in zip(t["boxes"], t["labels"]):
                    w, h = b[2] - b[0], b[3] - b[1]
                    anns.append(
                        {
                            "id": aid,
                            "image_id": i + 1,
                            "category_id": int(c),
                            "bbox": [b[0], b[1], w, h],
                            "area": w * h,
                            "iscrowd": 0,
                        }
                    )
                    aid += 1
                for b, c, sc in zip(p["boxes"], p["labels"], p["scores"]):
                    dets.append(
                        {
                            "image_id": i + 1,
                            "category_id": int(c),
                            "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                            "score": float(sc),
                        }
                    )
            with _ctx.redirect_stdout(io.StringIO()):
                gt = COCO()
                gt.dataset = {
                    "images": images,
                    "annotations": anns,
                    "categories": [{"id": c} for c in range(1, 6)],
                }
                gt.createIndex()
                ev = COCOeval(gt, gt.loadRes(dets), "bbox")
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
            return [ev.stats[0], ev.stats[1], ev.stats[2], ev.stats[8]]

        refs[cases[2][0]] = coco_map
    except ImportError:
        pass
    return [(name, ref, es_fn, refs.get(name)) for name, ref, es_fn, _ in cases]


_LLM_VOCAB = (  # noqa: SIM905
    "the a cat dog sat on mat quickly model models data run running ran 2.5 3,000 well-known state-of-the-art "
    "( ) , . ! ? don't U.S. e-mail Hello WORLD naive cafe results show improves baseline evaluation"
).split()


def _llm_cases(n: int, rng: np.random.Generator) -> list[Case]:
    """v0.4.0: text generation, retrieval, rater agreement and structured output (n / 100 examples)."""
    import evalsuite as es

    m = max(10, n // 100)
    preds, refs_ = [], []
    for _ in range(m):
        base = list(rng.choice(_LLM_VOCAB, int(rng.integers(5, 25))))
        keep = [w for w in base if rng.random() > 0.2] + list(rng.choice(_LLM_VOCAB, int(rng.integers(0, 4))))
        preds.append(" ".join(keep))
        refs_.append(" ".join(base))
    queries = [
        (set(rng.choice(200, int(rng.integers(1, 6)), replace=False).tolist()), rng.permutation(200)[:20].tolist())
        for _ in range(m)
    ]
    rel, ret = [q[0] for q in queries], [q[1] for q in queries]
    ratings = rng.integers(1, 6, (4, m)).astype(float)
    ratings[rng.random(ratings.shape) < 0.1] = np.nan
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "age": {"type": "integer", "minimum": 0},
            "tags": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
        },
        "required": ["name", "age"],
        "additionalProperties": False,
    }
    docs = []
    for i in range(m):
        d: dict[str, Any] = {"name": f"n{i}", "age": int(rng.integers(-2, 90)), "tags": ["a", "b"]}
        if rng.random() < 0.1:
            d["extra"] = 1
        if rng.random() < 0.1:
            del d["name"]
        docs.append(d)
    import json as _json

    docs_text = [_json.dumps(d) for d in docs]

    cases: list[Case] = [
        (
            f"text: corpus BLEU and chrF ({m} sentences)",
            "sacreBLEU",
            lambda: [float(es.bleu(refs_, preds)), float(es.chrf(refs_, preds))],
            None,
        ),
        (
            f"text: ROUGE-1, ROUGE-2, ROUGE-L ({m} sentences)",
            "rouge-score",
            lambda: [
                float(es.rouge_1(refs_, preds)),
                float(es.rouge_2(refs_, preds)),
                float(es.rouge_l(refs_, preds)),
            ],
            None,
        ),
        (
            f"text: METEOR, exact and stem matches ({m} sentences)",
            "NLTK",
            lambda: [float(es.meteor(refs_, preds))],
            None,
        ),
        (
            f"retrieval: MRR, MAP@20, NDCG@10 ({m} queries)",
            "ranx",
            lambda: [
                float(es.mrr(rel, ret)),
                float(es.mean_average_precision_at_k(rel, ret, k=20)),
                float(es.ndcg_at_k(rel, ret, k=10)),
            ],
            None,
        ),
        (
            f"agreement: Krippendorff's alpha, interval (4 raters × {m} items)",
            "krippendorff",
            lambda: [float(es.krippendorff_alpha(ratings, level="interval"))],
            None,
        ),
        (
            f"structured: JSON Schema compliance ({m} documents)",
            "jsonschema",
            lambda: [float(es.json_schema_compliance(docs_text, schema))],
            None,
        ),
    ]
    refs: dict[str, Callable[[], Any]] = {}
    with contextlib.suppress(ImportError):
        import sacrebleu

        refs[cases[0][0]] = lambda: [
            sacrebleu.corpus_bleu(preds, [refs_], force=True).score,
            sacrebleu.corpus_chrf(preds, [refs_]).score,
        ]
    with contextlib.suppress(ImportError):
        from rouge_score import rouge_scorer

        def rouge_ref() -> list[float]:
            sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"])
            out = [sc.score(r, p) for r, p in zip(refs_, preds)]
            return [float(np.mean([o[k].fmeasure for o in out])) for k in ("rouge1", "rouge2", "rougeL")]

        refs[cases[1][0]] = rouge_ref
    with contextlib.suppress(ImportError):
        from nltk.translate.meteor_score import meteor_score

        class _NoWordNet:
            def synsets(self, _w: str) -> list[Any]:
                return []

        refs[cases[2][0]] = lambda: [
            float(
                np.mean([meteor_score([r.split()], p.split(), wordnet=_NoWordNet()) for r, p in zip(refs_, preds)])
            )
        ]
    with contextlib.suppress(ImportError):
        from ranx import Qrels, Run
        from ranx import evaluate as ranx_evaluate

        def ranx_ref() -> list[float]:
            qrels = Qrels({f"q{i}": {f"d{d}": 1 for d in r} for i, r in enumerate(rel)})
            run = Run({f"q{i}": {f"d{d}": float(len(r) - j) for j, d in enumerate(r)} for i, r in enumerate(ret)})
            res = ranx_evaluate(qrels, run, ["mrr", "map@20", "ndcg@10"])
            return [float(res["mrr"]), float(res["map@20"]), float(res["ndcg@10"])]

        refs[cases[3][0]] = ranx_ref
    with contextlib.suppress(ImportError):
        import krippendorff

        refs[cases[4][0]] = lambda: [
            float(krippendorff.alpha(reliability_data=ratings, level_of_measurement="interval"))
        ]
    with contextlib.suppress(ImportError):
        import jsonschema

        def jsonschema_ref() -> list[float]:
            v = jsonschema.Draft202012Validator(schema)
            return [float(np.mean([v.is_valid(_json.loads(t)) for t in docs_text]))]

        refs[cases[5][0]] = jsonschema_ref
    return [(name, ref, es_fn, refs.get(name)) for name, ref, es_fn, _ in cases]


def _clinical_cases(n: int, rng: np.random.Generator) -> list[Case]:
    """v0.2.0: diagnostic accuracy, calibration, decision curves and statistical tests."""
    import evalsuite as es

    y = rng.integers(0, 2, n)
    p = np.where(rng.random(n) < 0.8, y, 1 - y)
    x = rng.normal(size=n)
    yc = (rng.random(n) < 1 / (1 + np.exp(-(0.4 + 1.3 * x)))).astype(int)
    risk = 1 / (1 + np.exp(-(0.1 + 2.0 * x)))
    a, b = rng.normal(0, 1, n), rng.normal(0.05, 1.2, n)
    pvals = rng.random(n) ** 2
    ga, gb = rng.integers(0, 5, n), rng.integers(0, 5, n)
    table = np.zeros((5, 5), dtype=np.int64)
    np.add.at(table, (ga, gb), 1)
    thresholds = np.arange(1, 100) / 100

    def es_diag() -> list[float]:
        return [
            float(es.sensitivity(y, p)),
            float(es.specificity(y, p)),
            float(es.lr_positive(y, p)),
            float(es.lr_negative(y, p)),
        ]

    report_keys = ("sensitivity", "specificity", "ppv", "npv", "accuracy", "prevalence", "diagnostic_odds_ratio")

    def es_report() -> list[float]:
        r = es.diagnostic_report(y, p)
        return [v for k in report_keys for v in (r[k].low, r[k].high)]

    def es_cal() -> list[float]:
        return [float(es.calibration_slope(yc, risk)), float(es.calibration_intercept(yc, risk))]

    def es_dca() -> list[float]:
        curve: list[float] = es.decision_curve(yc, risk, thresholds=thresholds).net_benefit["model"].tolist()
        return curve

    def numpy_dca() -> list[float]:  # the textbook loop, one threshold at a time
        out = []
        for t in thresholds:
            treat = risk >= t
            tp = np.sum(treat & (yc == 1))
            fp = np.sum(treat & (yc == 0))
            out.append(tp / n - fp / n * t / (1 - t))
        return out

    cases: list[Case] = [
        ("clinical: sensitivity, specificity, LR+, LR−", "scikit-learn", es_diag, None),
        ("clinical: diagnostic report (7 CIs)", "statsmodels", es_report, None),
        ("calibration: slope and intercept", "statsmodels", es_cal, None),
        ("decision curve: 99 thresholds", "NumPy loop", es_dca, numpy_dca),
        ("statistics: Welch t-test", "SciPy", lambda: [es.t_test(a, b).p_value], None),
        ("statistics: Mann–Whitney U", "SciPy", lambda: [es.mann_whitney_test(a, b).p_value], None),
        ("statistics: Cramér's V (5×5 table)", "SciPy", lambda: [es.cramers_v(table)], None),
        (
            "multiple testing: Hochberg (n p-values)",
            "statsmodels",
            lambda: es.adjust_pvalues(pvals, method="hochberg").tolist(),
            None,
        ),
    ]
    refs: dict[str, Callable[[], Any]] = {}
    try:
        import sklearn.metrics as skm

        def sk_diag() -> list[float]:
            lr_pos, lr_neg = skm.class_likelihood_ratios(y, p)
            return [skm.recall_score(y, p), skm.recall_score(y, p, pos_label=0), lr_pos, lr_neg]

        refs["clinical: sensitivity, specificity, LR+, LR−"] = sk_diag
    except (ImportError, AttributeError):
        pass
    try:
        from scipy import stats

        refs["statistics: Welch t-test"] = lambda: [stats.ttest_ind(a, b, equal_var=False).pvalue]
        refs["statistics: Mann–Whitney U"] = lambda: [stats.mannwhitneyu(a, b).pvalue]
        refs["statistics: Cramér's V (5×5 table)"] = lambda: [
            stats.contingency.association(table, method="cramer")
        ]
    except ImportError:  # no SciPy: these rows are timed without a reference
        pass
    try:
        import statsmodels.api as sm  # type: ignore[import-untyped]
        from statsmodels.stats.contingency_tables import Table2x2  # type: ignore[import-untyped]
        from statsmodels.stats.multitest import multipletests  # type: ignore[import-untyped]
        from statsmodels.stats.proportion import proportion_confint  # type: ignore[import-untyped]

        def sm_report() -> list[float]:
            tp = int(np.sum((y == 1) & (p == 1)))
            fn = int(np.sum((y == 1) & (p == 0)))
            fp = int(np.sum((y == 0) & (p == 1)))
            tn = int(np.sum((y == 0) & (p == 0)))
            out: list[float] = []
            for k, m in ((tp, tp + fn), (tn, tn + fp), (tp, tp + fp), (tn, tn + fn), (tp + tn, n), (tp + fn, n)):
                out.extend(proportion_confint(k, m, method="wilson"))
            out.extend(Table2x2(np.array([[tp, fn], [fp, tn]])).oddsratio_confint())
            return out

        def sm_cal() -> list[float]:
            lp = np.log(risk / (1 - risk))
            fam = sm.families.Binomial()
            slope = sm.GLM(yc, sm.add_constant(lp), family=fam).fit().params[1]
            intercept = sm.GLM(yc, np.ones((n, 1)), family=fam, offset=lp).fit().params[0]
            return [slope, intercept]

        refs["clinical: diagnostic report (7 CIs)"] = sm_report
        refs["calibration: slope and intercept"] = sm_cal
        refs["multiple testing: Hochberg (n p-values)"] = lambda: multipletests(pvals, method="simes-hochberg")[
            1
        ].tolist()
    except ImportError:
        pass
    return [(name, ref, es_fn, own if own is not None else refs.get(name)) for name, ref, es_fn, own in cases]


def _cold_code_complexity(progs: list[str]) -> Any:
    """code_complexity with its per-program and per-line caches emptied first, so repeated timings measure the
    analysis itself and not a cache hit (the reference, radon, has no cache)."""
    import evalsuite as es
    from evalsuite.llmsys.code import _analyse, _one_line_tokens

    _analyse.cache_clear()
    _one_line_tokens.cache_clear()
    return es.code_complexity(progs)


CODE_SAMPLES = (
    "def add(a, b):\n    return a + b\n",
    "def total(xs):\n    s = 0\n    for x in xs:\n"
    "        if x > 0 and x < 10:\n            s += x\n    return s\n",
    "class Box:\n    def get(self, k):\n        try:\n            return self.d[k]\n"
    "        except KeyError:\n            return None\n",
    "def mx(a, b):\n    return a if a > b else b\n",
)


def _metric_cases_from_source() -> Callable[[int, np.random.Generator], list[Case]]:
    """The per-metric suite (one case per registered metric, against its reference library) lives in the
    source repository (``scripts/bench_metrics.py``), not in the installed package: it is a development tool,
    about 2,000 lines that every install would otherwise carry. Set ``EVALSUITE_BENCH_METRICS`` to the file to
    use it from anywhere."""
    import importlib.util
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.environ.get("EVALSUITE_BENCH_METRICS", ""),
        os.path.join(here, "..", "..", "scripts", "bench_metrics.py"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("evalsuite_bench_metrics", path)
            if spec is None or spec.loader is None:  # pragma: no cover
                break
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            cases: Callable[[int, np.random.Generator], list[Case]] = module.metric_cases
            return cases
    raise InputValidationError(
        "suite='metrics' runs from a source checkout of EvalSuite (scripts/bench_metrics.py); "
        "set EVALSUITE_BENCH_METRICS to that file's path to use it with an installed package."
    )


def _llmsys_cases(n: int, rng: np.random.Generator) -> list[Case]:
    """v0.5.0: LLM systems workloads (code quality, selective prediction, agent tool calls, shift, latency)."""
    import json as _json

    import evalsuite as es

    m = max(10, n // 100)
    progs = [str(rng.choice(np.array(CODE_SAMPLES))) for _ in range(max(4, m // 10))]
    refs_c = progs
    preds_c = [p.replace("a", "x").replace("s", "t") for p in progs]
    conf = rng.uniform(0, 1, n)
    correct = rng.random(n) < conf
    tools = {
        t: {"type": "object", "properties": {"q": {"type": "string"}, "k": {"type": "integer"}}, "required": ["q"]}
        for t in ("search", "calc", "email")
    }
    trajs = [
        [
            {
                "name": str(rng.choice(["search", "calc", "email", "bad"])),
                "arguments": {"q": "x"} if rng.random() > 0.1 else {"k": 1},
            }
            for _ in range(int(rng.integers(1, 6)))
        ]
        for _ in range(m)
    ]
    src, tgt = rng.normal(0.8, 0.1, n), rng.normal(0.75, 0.12, n)
    lat = rng.lognormal(0, 0.5, n)

    def es_shift() -> list[float]:
        r = es.distribution_shift_drop(src, tgt)
        return [r.params["ci_low"], r.params["ci_high"]]

    def es_lat() -> list[float]:
        r = es.latency_percentiles(lat)
        return [r.params["p50"], r.params["p95"], r.params["p99"]]

    cases: list[Case] = [
        (
            f"systems: maintainability index ({len(progs)} programs)",
            "radon",
            lambda: [float(_cold_code_complexity(progs).params["maintainability_index"])],
            None,
        ),
        (
            f"systems: CodeBLEU n-gram terms ({len(progs)} programs)",
            "codebleu",
            lambda: [es.codebleu(refs_c, preds_c).params[k] for k in ("ngram_match", "weighted_ngram_match")],
            None,
        ),
        (
            "systems: confidence AUROC (n answers)",
            "scikit-learn",
            lambda: [float(es.confidence_accuracy_correlation(correct, conf))],
            None,
        ),
        (
            f"systems: invalid tool calls vs JSON Schema ({m} tasks)",
            "jsonschema",
            lambda: [float(es.invalid_tool_call_rate(trajs, tools))],
            None,
        ),
        ("systems: distribution-shift drop, Welch CI (n scores)", "SciPy", es_shift, None),
        (
            "systems: latency p50 / p95 / p99 (n requests)",
            "NumPy",
            es_lat,
            lambda: np.percentile(lat, [50, 95, 99]).tolist(),
        ),
    ]
    refs: dict[str, Callable[[], Any]] = {}
    with contextlib.suppress(ImportError):
        from radon.metrics import mi_visit

        refs[cases[0][0]] = lambda: [float(np.mean([mi_visit(p, True) for p in progs]))]
    with contextlib.suppress(Exception):
        from codebleu import calc_codebleu

        def cb() -> list[float]:
            r = calc_codebleu([[x] for x in refs_c], preds_c, lang="python")
            return [r["ngram_match_score"], r["weighted_ngram_match_score"]]

        cb()
        refs[cases[1][0]] = cb
    with contextlib.suppress(ImportError):
        import sklearn.metrics as skm

        refs[cases[2][0]] = lambda: [float(skm.roc_auc_score(correct, conf))]
    with contextlib.suppress(ImportError):
        import jsonschema

        def js_ref() -> list[float]:
            flags = []
            for traj in trajs:
                for c in traj:
                    sch = tools.get(str(c["name"]))
                    flags.append(sch is None or not jsonschema.Draft202012Validator(sch).is_valid(c["arguments"]))
            return [float(np.mean(flags))]

        refs[cases[3][0]] = js_ref
    try:
        from scipy import stats as _st

        res = _st.ttest_ind(src[:3], tgt[:3], equal_var=False)
        if hasattr(res, "confidence_interval"):
            refs[cases[4][0]] = lambda: list(_st.ttest_ind(src, tgt, equal_var=False).confidence_interval(0.95))
    except ImportError:
        pass
    del _json
    return [(name, ref, es_fn, own if own is not None else refs.get(name)) for name, ref, es_fn, own in cases]


_GROUPS = (
    ("Classification and regression", ("binary", "10 classes", "regression", "classification")),
    ("Clinical, calibration and statistics", ("clinical", "calibration", "decision", "statistics", "multiple")),
    ("Segmentation and object detection", ("segmentation", "detection")),
    (
        "Forecasting, multi-label, comparisons and data quality",
        (
            "forecasting.",
            "multilabel.",
            "method_agreement.",
            "recalibration.",
            "streaming.",
            "bayes.",
            "conformal.",
            "comparisons.",
            "data_quality.",
        ),
    ),
    ("LLM evaluation", ("text", "retrieval", "agreement", "structured", "qa.", "rag.", "reasoning.")),
    (
        "LLM systems",
        (
            "systems:",
            "safety.",
            "robustness.",
            "uncertainty.",
            "agents.",
            "multilingual.",
            "code.",
            "long_context.",
            "efficiency.",
        ),
    ),
)
MATCH_TOLERANCE = 1e-9


def benchmark_group(case: str) -> str:
    """The suite a benchmark case belongs to, by its name."""
    lowered = case.lower()
    for title, prefixes in _GROUPS:
        if lowered.startswith(prefixes):
            return title
    return "Other"


def _geomean(values: Sequence[float]) -> Optional[float]:
    vals = [v for v in values if v is not None and v > 0]
    return float(np.exp(np.mean(np.log(vals)))) if vals else None


@dataclass(frozen=True, eq=False)
class BenchmarkResult:
    """Rows of timings (milliseconds), peak memory (MiB) and agreement, plus the environment they ran in."""

    rows: tuple[Any, ...]
    environment: Any = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", tuple(FrozenMapping(dict(r)) for r in self.rows))
        object.__setattr__(self, "environment", FrozenMapping(dict(self.environment)))

    def sorted_rows(self) -> list[Any]:
        """Rows in alphabetical order of case, then by size."""
        return sorted(self.rows, key=lambda r: (r["case"].lower(), r["n"]))

    def overall(self) -> list[dict[str, Any]]:
        """One summary row per suite and one for everything: cases, how many agree with the reference
        (max |difference| <= 1e-9), and the geometric-mean, smallest and largest speed-up."""

        def summarise(name: str, rows: Sequence[Any]) -> dict[str, Any]:
            compared = [r for r in rows if r["speedup"] is not None]
            speedups = [r["speedup"] for r in compared]
            return {
                "group": name,
                "cases": len({re.sub(r"\s*\((?=[^)]*\d)[^)]*\)$", "", r["case"]) for r in rows}),
                "rows": len(rows),
                "compared": len(compared),
                "matching": sum(
                    r["max_abs_diff"] is not None and r["max_abs_diff"] <= MATCH_TOLERANCE for r in rows
                ),
                "faster": sum(sp > 1 for sp in speedups),
                "geomean_speedup": _geomean(speedups),
                "min_speedup": min(speedups) if speedups else None,
                "max_speedup": max(speedups) if speedups else None,
            }

        groups = sorted({benchmark_group(r["case"]) for r in self.rows})
        out = [summarise(g, [r for r in self.rows if benchmark_group(r["case"]) == g]) for g in groups]
        out.append(summarise("Overall", self.rows))
        return out

    _OVERALL_TITLES = ("Suite", "Cases", "Rows", "Match reference", "Faster", "Geo-mean speed-up", "Range")

    def _overall_cells(self) -> list[list[str]]:
        def x(v: Optional[float]) -> str:
            return "–" if v is None else f"{v:.2f}×"

        return [
            [
                o["group"],
                str(o["cases"]),
                str(o["rows"]),
                f"{o['matching']}/{o['compared']}",
                f"{o['faster']}/{o['compared']}",
                x(o["geomean_speedup"]),
                "–" if o["min_speedup"] is None else f"{x(o['min_speedup'])}–{x(o['max_speedup'])}",
            ]
            for o in self.overall()
        ]

    def overall_markdown(self) -> str:
        """The overall summary as a Markdown table."""
        lines = ["| " + " | ".join(self._OVERALL_TITLES) + " |", "| --- |" + " ---: |" * 6]
        return "\n".join(lines + ["| " + " | ".join(c) + " |" for c in self._overall_cells()])

    def _cells(self, digits: int) -> list[list[str]]:
        def f(v: Any, d: int = digits) -> str:
            return "–" if v is None else f"{v:.{d}f}"

        return [
            [
                r["case"],
                f"{r['n']:,}",
                r.get("reference") or "–",
                f(r["evalsuite_ms"]),
                f(r.get("reference_ms")),
                "–" if r["speedup"] is None else f"{r['speedup']:.2f}×",
                f(r["evalsuite_peak_mb"], 2),
                f(r.get("reference_peak_mb"), 2),
                "–" if r["max_abs_diff"] is None else f"{r['max_abs_diff']:.1e}",
            ]
            for r in self.sorted_rows()
        ]

    _TITLES = (
        "Case",
        "n",
        "Reference",
        "EvalSuite (ms)",
        "Reference (ms)",
        "Speed-up",
        "EvalSuite peak (MiB)",
        "Reference peak (MiB)",
        "Max |difference|",
    )

    def summary(self, *, digits: int = 3) -> str:
        cells = self._cells(digits)
        widths = [max(len(t), *(len(c[i]) for c in cells)) for i, t in enumerate(self._TITLES)]

        def line(c: Sequence[str]) -> str:
            return "  ".join(x.ljust(widths[i]) if i in (0, 2) else x.rjust(widths[i]) for i, x in enumerate(c))

        env = self.environment
        head = (
            f"EvalSuite {env['evalsuite']} benchmarks | Python {env['python']} | NumPy {env['numpy']}"
            + (f" | scikit-learn {env['sklearn']}" if env.get("sklearn") else "")
            + (f" | statsmodels {env['statsmodels']}" if env.get("statsmodels") else "")
            + (f" | SciPy {env['scipy']}" if env.get("scipy") else "")
            + (f" | pycocotools {env['pycocotools']}" if env.get("pycocotools") else "")
            + f" | {env['machine']} | fastest of {env['repeat']} runs"
        )
        note = "Speed-up > 1 means EvalSuite is faster. Max |difference| compares EvalSuite with the reference."
        ocells = self._overall_cells()
        owidths = [max(len(t), *(len(c[i]) for c in ocells)) for i, t in enumerate(self._OVERALL_TITLES)]

        def oline(c: Sequence[str]) -> str:
            return "  ".join(x.ljust(owidths[i]) if i == 0 else x.rjust(owidths[i]) for i, x in enumerate(c))

        overall = ["Overall", oline(self._OVERALL_TITLES), *(oline(c) for c in ocells), ""]
        return "\n".join([head, "", *overall, line(self._TITLES), *(line(c) for c in cells), "", note])

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        return cast(
            "dict[str, Any]",
            _json_safe(
                {
                    "environment": dict(self.environment),
                    "overall": self.overall(),
                    "rows": [dict(r) for r in self.rows],
                }
            ),
        )

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def to_dataframe(self) -> pd.DataFrame:
        import pandas as pd

        frame: pd.DataFrame = pd.DataFrame([dict(r) for r in self.rows])
        return frame

    def to_csv(self, path: Optional[str] = None) -> str:
        from .core.export import csv_text

        rows = [[r.get(h) if r.get(h) is not None else float("nan") for h in _HEADER] for r in self.rows]
        text = csv_text(list(_HEADER), rows)
        if path is not None:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
        return text

    def to_markdown(self, *, digits: int = 3) -> str:
        lines = [
            "| " + " | ".join(self._TITLES) + " |",
            "| --- | ---: | --- |" + " ---: |" * (len(self._TITLES) - 3),
        ]
        return "\n".join(lines + ["| " + " | ".join(c) + " |" for c in self._cells(digits)])

    def to_latex(self, *, digits: int = 3, caption: Optional[str] = None, label: Optional[str] = None) -> str:
        return _latex_table(
            [_latex_escape(t) for t in self._TITLES],
            [[_latex_escape(x) for x in c] for c in self._cells(digits)],
            caption=caption or "EvalSuite benchmarks.",
            label=label,
        )

    def to_html(self, *, digits: int = 3, full: bool = False) -> str:
        from .core.export import html_document, html_table

        table = html_table(list(self._TITLES), self._cells(digits), caption="Benchmarks")
        env = self.environment
        meta = f"Python {env['python']}, NumPy {env['numpy']}, {env['machine']}"
        return html_document("EvalSuite benchmarks", table, meta) if full else table


def run_benchmarks(
    sizes: Sequence[int] = (1_000, 100_000, 1_000_000),
    *,
    repeat: int = 5,
    compare_sklearn: bool = True,
    random_state: Optional[int] = 0,
    suite: str = "all",
) -> BenchmarkResult:
    """Time and memory for evaluation workloads at each size, against a reference implementation.

    ``suite``: ``"core"`` (classification and regression vs scikit-learn), ``"clinical"`` (v0.2.0 clinical,
    calibration and statistics vs scikit-learn, statsmodels, SciPy), ``"vision"`` (segmentation and COCO
    detection vs scikit-learn, SciPy, pycocotools), ``"llm"`` (v0.4.0 text, retrieval, agreement and structured
    output vs sacreBLEU, rouge-score, NLTK, ranx, krippendorff, jsonschema), ``"all"`` (default: the four
    workload suites) or ``"metrics"`` (one row for every registered metric and statistics function, against a
    reference library or the textbook formula where one exists; see ``scripts/bench_metrics.py`` in the source repository).
    ``compare_sklearn=False`` times EvalSuite alone. Rows keep ``sklearn_ms``/``sklearn_peak_mb`` for rows
    whose reference is scikit-learn, for compatibility with 0.1.x.
    """
    import evalsuite as es

    try:  # SciPy is only a reference implementation here; EvalSuite itself does not need it
        import scipy

        scipy_version: Optional[str] = scipy.__version__
    except ImportError:
        scipy_version = None
    if repeat < 1:
        raise ValueError("repeat must be at least 1.")
    if suite not in ("all", "core", "clinical", "vision", "llm", "llmsys", "metrics"):
        raise ValueError("suite must be 'all', 'core', 'clinical', 'vision', 'llm', 'llmsys' or 'metrics'.")
    rng = make_rng(random_state)
    rows: list[dict[str, Any]] = []
    versions: dict[str, Optional[str]] = {"sklearn": None, "statsmodels": None, "pycocotools": None}
    if compare_sklearn:
        for mod in versions:
            with contextlib.suppress(ImportError):
                importlib.import_module(mod)  # fixed names only: sklearn, statsmodels, pycocotools
                from importlib.metadata import version as _dist_version

                versions[mod] = _dist_version("scikit-learn" if mod == "sklearn" else mod)
    Builder = Callable[[int, np.random.Generator], list[Case]]
    suites: dict[str, list[Builder]] = {
        "core": [_core_cases],
        "clinical": [_clinical_cases],
        "vision": [_vision_cases],
        "llm": [_llm_cases],
        "llmsys": [_llmsys_cases],
        "all": [_core_cases, _clinical_cases, _vision_cases, _llm_cases, _llmsys_cases],
    }
    builders = [_metric_cases_from_source()] if suite == "metrics" else suites[suite]
    for n in sizes:
        for build in builders:
            for name, ref_name, es_fn, ref_fn in build(int(n), rng):
                try:
                    es_t, es_mem, es_val = _measure(es_fn, repeat)
                except OptionalDependencyError:
                    continue  # e.g. METEOR's default stemmer without nltk: nothing to time

                row: dict[str, Any] = {
                    "case": name,
                    "n": int(n),
                    "reference": None,
                    "evalsuite_ms": es_t * 1000,
                    "evalsuite_peak_mb": es_mem,
                    "reference_ms": None,
                    "reference_peak_mb": None,
                    "sklearn_ms": None,
                    "sklearn_peak_mb": None,
                    "speedup": None,
                    "max_abs_diff": None,
                }
                if compare_sklearn and ref_fn is not None:
                    ref_t, ref_mem, ref_val = _measure(ref_fn, repeat)
                    row.update(
                        reference=ref_name,
                        reference_ms=ref_t * 1000,
                        reference_peak_mb=ref_mem,
                        speedup=ref_t / es_t if es_t else None,
                        max_abs_diff=float(np.max(np.abs(np.asarray(es_val, float) - np.asarray(ref_val, float)))),
                    )
                    if ref_name == "scikit-learn":
                        row.update(sklearn_ms=row["reference_ms"], sklearn_peak_mb=ref_mem)
                rows.append(row)
    env = {
        "evalsuite": es.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy_version if suite != "core" else None,
        "sklearn": versions["sklearn"],
        "statsmodels": versions["statsmodels"] if suite != "core" else None,
        "pycocotools": versions["pycocotools"] if suite in ("all", "vision", "metrics") else None,
        "machine": f"{platform.system()} {platform.machine()}",
        "repeat": repeat,
        "suite": suite,
    }
    return BenchmarkResult(tuple(rows), env)
