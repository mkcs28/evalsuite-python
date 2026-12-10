"""Resolve metric names to functions and call them on index subsets."""

from __future__ import annotations

import contextlib
import inspect
import threading
from collections.abc import Callable, Mapping
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from .._native import array_view, core
from ..core.exceptions import EvalSuiteError, InputValidationError, StatisticalTestError
from ..core.validation import target_type, to_numpy

MetricFn = Callable[..., Any]

# Label metrics computed from the confusion matrix alone, all accepting sample_weight: on a resample they equal
# the same metric on the resample's distinct (true, predicted) pairs weighted by how often each occurs (tested
# bit for bit in tests/stats/test_resample_compression.py).
_CONFUSION_METRICS = frozenset(
    {
        "accuracy",
        "balanced_accuracy",
        "cohen_kappa",
        "f1",
        "fbeta",
        "jaccard",
        "mcc",
        "npv",
        "precision",
        "recall",
        "specificity",
    }
)
_MAX_COMPRESSED_CLASSES = 64


def resolve_metric(metric: Any) -> tuple[MetricFn, str]:
    """A metric function (``es.f1``) or its name (``"f1"``, ``"classification.f1"``)."""
    if callable(metric):
        return metric, getattr(metric, "__name__", "metric")
    if isinstance(metric, str):
        import evalsuite

        name = metric.split(".")[-1]
        fn = getattr(evalsuite, name, None)
        if callable(fn) and name in {m.split(".")[-1] for m in evalsuite.list_metrics()}:
            return fn, name
        import difflib

        names = sorted({m.split(".")[-1] for m in evalsuite.list_metrics()})
        close = difflib.get_close_matches(name, names, n=3, cutoff=0.6)
        hint = f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""
        raise InputValidationError(
            f"Unknown metric '{metric}'.{hint} Use a metric function or a name from list_metrics()."
        )
    raise InputValidationError("metric must be a metric function (e.g. es.f1) or its name (e.g. 'f1').")


def as_observations(x: Any, name: str) -> NDArray[Any]:
    """Observations to resample along the first axis: 1-D/2-D arrays (labels, values, probabilities), stacks of
    segmentation masks (3-D or more: images first), or per-image detection dicts / differently sized masks
    (held in a 1-D object array)."""
    if (
        isinstance(x, (list, tuple))
        and x
        and (isinstance(x[0], Mapping) or (np.ndim(x[0]) >= 2 and len({np.shape(m) for m in x}) > 1))
    ):
        out = np.empty(len(x), dtype=object)
        for i, v in enumerate(x):
            out[i] = v
        return out
    arr = np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x)
    if arr.ndim > 2:
        if arr.shape[0] == 0:
            raise InputValidationError(f"{name} is empty. Provide at least one observation.")
        return arr
    return to_numpy(x, name, allow_2d=True)


def as_items(x: Any, name: str) -> NDArray[Any]:
    """A 1-D object array holding one item per observation, whatever each item is."""
    if x is None or isinstance(x, (str, bytes)):
        raise InputValidationError(f"{name} must be a list with one item per example.")
    seq = list(x.tolist() if isinstance(x, np.ndarray) and x.dtype != object and x.ndim == 1 else x)
    if not seq:
        raise InputValidationError(f"{name} is empty. Provide at least one observation.")
    out = np.empty(len(seq), dtype=object)
    for i, v in enumerate(seq):
        out[i] = v
    return out


def is_categorical(y: NDArray[Any]) -> bool:
    if y.ndim > 2 or (y.dtype == object and y.size and not isinstance(y.flat[0], (str, bytes))):
        return False
    try:
        return target_type(y) in ("binary", "multiclass", "multilabel")
    except Exception:
        return False


class MetricCall:
    """Evaluate ``fn(y_true[idx], second[idx], **kwargs)`` repeatedly on index subsets."""

    def __init__(
        self,
        fn: MetricFn,
        y_true: Any,
        y_pred: Any = None,
        y_prob: Any = None,
        sample_weight: Any = None,
        kwargs: Optional[dict[str, Any]] = None,
    ) -> None:
        if (y_pred is None) == (y_prob is None):
            raise InputValidationError(
                "Pass exactly one of y_pred (label/value metrics) or y_prob (probability metrics)."
            )
        self.fn = fn
        second = y_pred if y_pred is not None else y_prob
        self.items = bool(getattr(fn, "__evalsuite_items__", False))
        if self.items:
            # Text, retrieval and other item-level metrics: each observation is a whole item (a string, a list
            # of references, a ranked list, an embedding matrix); resample items, never stratify by value.
            self.y_true = as_items(y_true, "y_true")
            self.second = as_items(second, "y_pred" if y_pred is not None else "y_prob")
        else:
            self.y_true = as_observations(y_true, "y_true")
            self.second = as_observations(second, "y_pred" if y_pred is not None else "y_prob")
        if self.second.shape[0] != self.y_true.shape[0]:
            raise InputValidationError(
                f"y_true and {'y_pred' if y_pred is not None else 'y_prob'} must contain the same number of "
                f"observations. Received {self.y_true.shape[0]} and {self.second.shape[0]}."
            )
        self.n = self.y_true.shape[0]
        if self.n < 2:
            raise StatisticalTestError(
                f"Resampling needs at least 2 observations; got {self.n}. An interval or test from a single "
                "observation would have zero width and no meaning."
            )
        self.weight = None if sample_weight is None else to_numpy(sample_weight, "sample_weight")
        self.kwargs = dict(kwargs or {})
        params = inspect.signature(fn).parameters
        self.categorical = not self.items and is_categorical(self.y_true)
        # Keep every class in every resample so per-class and averaged metrics stay comparable.
        if self.categorical and "labels" in params and "labels" not in self.kwargs and self.y_true.ndim == 1:
            # Incomparable or mismatched labels: the metric itself reports them.
            with contextlib.suppress(TypeError, ValueError):
                present = self.y_true if y_pred is None else np.concatenate([self.y_true, self.second])
                self.kwargs["labels"] = np.unique(present)
        if self.weight is not None and "sample_weight" not in params:
            raise InputValidationError(f"{getattr(fn, '__name__', 'This metric')} does not accept sample_weight.")
        self._codes: Optional[NDArray[np.uint32]] = None
        self._codes_key: Optional[tuple[int, bytes]] = None
        self._labels: Optional[NDArray[Any]] = None
        self._k = 0
        if y_pred is not None:
            self._setup_compression()

    def _setup_compression(self) -> None:
        """Enable counting-based evaluation for confusion-matrix metrics on unweighted 1-D labels: each
        observation becomes one code (true class × k + predicted class), and a resample is summarised by how
        often each code occurs, so the metric runs on at most k² weighted pairs instead of n observations."""
        fn = self.fn
        if (
            getattr(fn, "__module__", "") != "evalsuite.classification.metrics"
            or getattr(fn, "__name__", "") not in _CONFUSION_METRICS
            or self.weight is not None
            or not self.categorical
            or self.y_true.ndim != 1
            or self.second.ndim != 1
            or self.y_true.dtype != self.second.dtype
            or self.y_true.dtype.kind not in "biuU"
        ):
            return
        try:
            labels = np.unique(np.concatenate([self.y_true, self.second]))
        except TypeError:  # pragma: no cover - same-dtype arrays are comparable
            return
        k = labels.shape[0]
        if k > _MAX_COMPRESSED_CLASSES:
            return
        t = np.searchsorted(labels, self.y_true)
        p = np.searchsorted(labels, self.second)
        self._codes = (t * k + p).astype(np.uint32)
        self._labels = labels
        self._k = k

    @property
    def compressible(self) -> bool:
        return self._codes is not None

    def code_counts(self, idx: NDArray[np.int64]) -> NDArray[np.int64]:
        """How often each (true, predicted) code occurs among the observations ``idx``."""
        if self._codes is None:  # pragma: no cover - guarded by callers
            raise RuntimeError("not compressible")
        return np.bincount(self._codes[idx], minlength=self._k * self._k)

    def batch_code_counts(self, indices: NDArray[np.int64]) -> Optional[NDArray[np.uint64]]:
        """Code counts for every row of ``indices`` at once (compiled core), or None without it. Metrics of the
        same model share them: accuracy, F1, MCC and the rest of one model's confusion-matrix metrics count the
        same (true, predicted) pairs, so the counts are computed once per model and batch of resamples."""
        if self._codes is None or core is None or indices.ndim != 2 or indices.shape[0] == 0:
            return None
        if self._codes_key is None:
            import hashlib

            self._codes_key = (self._k, hashlib.blake2b(np.ascontiguousarray(self._codes).tobytes()).digest())
        with _COUNTS_LOCK:
            if _COUNTS_CACHE.get("indices") is not indices:
                _COUNTS_CACHE.clear()
                _COUNTS_CACHE["indices"] = indices  # kept alive while cached, so its identity is unambiguous
            hit = _COUNTS_CACHE.get(self._codes_key)
        if hit is not None:
            cached: NDArray[np.uint64] = hit
            return cached
        counts = self._compute_code_counts(indices)
        counts.flags.writeable = False  # shared between metrics: nobody may change it
        with _COUNTS_LOCK:
            if _COUNTS_CACHE.get("indices") is indices:
                _COUNTS_CACHE[self._codes_key] = counts
        return counts

    def _compute_code_counts(self, indices: NDArray[np.int64]) -> NDArray[np.uint64]:
        if self._codes is None or core is None:  # pragma: no cover - guarded by batch_code_counts
            raise RuntimeError("not compressible")
        kk = self._k * self._k
        codes, codes_v = array_view(self._codes, np.uint32)
        idx, idx_v = array_view(indices, np.int64)  # resample indices are int64 already: no copy
        raw = core.code_counts(codes_v, kk, idx_v, idx.shape[0])
        del codes, idx
        counts: NDArray[np.uint64] = np.frombuffer(raw, dtype=np.uint64).reshape(indices.shape[0], kk)
        return counts

    def _curve_inputs(self) -> Optional[tuple[Any, ...]]:
        """(core, target, score, weights or None) when this call is binary ROC AUC / average precision with class
        labels fixed across subsets (so a subset's 0/1 target is the full target at its indices), else None."""
        from ..classification.metrics import _binary_target, _ctx, average_precision, roc_auc

        c = core
        if c is None or self.items or self.fn not in (roc_auc, average_precision):
            return None
        kw = self.kwargs
        if "labels" not in kw or set(kw) - {"labels", "pos_label", "average", "multi_class"}:
            return None
        if kw.get("multi_class", "ovr") != "ovr" or kw.get("average", "auto") not in ("auto", "macro", "binary"):
            return None
        try:
            ctx = _ctx(self.y_true, None, y_prob=self.second, labels=kw["labels"], sample_weight=self.weight)
            if ctx.target_type != "binary":
                return None
            target = _binary_target(ctx, kw.get("pos_label"))
        except EvalSuiteError:
            return None
        score = np.ascontiguousarray(ctx.y_prob, dtype=np.float64)
        w = None if self.weight is None else np.ascontiguousarray(ctx.weights, dtype=np.float64)
        return c, np.ascontiguousarray(target, dtype=np.float64), score, w

    def _curve_values(self, stats: list[tuple[float, float, float, float]]) -> NDArray[np.float64]:
        from ..classification.metrics import roc_auc

        out = np.empty(len(stats))
        for b, (auc, ap, tp, fp) in enumerate(stats):
            if self.fn is roc_auc:
                out[b] = auc if tp != 0 and fp != 0 else np.nan
            else:
                out[b] = ap if tp != 0 else np.nan
        return out

    def batch_curves(self, indices: NDArray[np.int64]) -> Optional[NDArray[np.float64]]:
        """Binary ROC AUC or average precision on every resample at once (compiled core, resamples in parallel),
        NaN where undefined; None when not applicable (the caller evaluates resamples one by one). Bit-identical
        to calling the metric on each resample."""
        inputs = self._curve_inputs() if indices.ndim == 2 and indices.shape[0] else None
        if inputs is None:
            return None
        c, target, score, w = inputs
        idx, idx_v = array_view(indices, np.int64)
        stats = c.bootstrap_curves(
            array_view(target, np.float64)[1],
            array_view(score, np.float64)[1],
            None if w is None else array_view(w, np.float64)[1],
            idx_v,
            idx.shape[0],
        )
        return self._curve_values(stats)

    def leave_out_curves(self, blocks: list[NDArray[Any]]) -> Optional[NDArray[np.float64]]:
        """The metric without each block (jackknife), all blocks at once in the compiled core; None if not
        applicable. Bit-identical to calling the metric on the kept observations."""
        inputs = self._curve_inputs() if blocks else None
        if inputs is None:
            return None
        c, target, score, w = inputs
        group_of = np.empty(self.n, dtype=np.uint32)
        for g, block in enumerate(blocks):
            group_of[block] = g
        stats = c.leave_group_out_curves(
            array_view(target, np.float64)[1],
            array_view(score, np.float64)[1],
            None if w is None else array_view(w, np.float64)[1],
            array_view(group_of, np.uint32)[1],
            len(blocks),
        )
        return self._curve_values(stats)

    def batch_values(self, indices: NDArray[np.int64]) -> Optional[NDArray[np.float64]]:
        """The metric on every row of ``indices`` at once, for the common regression metrics (MAE, MSE, RMSE,
        mean bias error, max error, R²) on unweighted single-output data; None when not applicable. The same
        element-wise operations and the same per-row sums as one call per row, so every value is bit-identical
        (checked on the first row; any disagreement falls back to the one-by-one path)."""
        return _batch_regression(self, indices)

    def batch_from_counts(self, counts: NDArray[Any]) -> Optional[NDArray[np.float64]]:
        """The metric on every resample at once from its code counts (resamples × k²), for the common
        confusion-matrix metrics; None when not applicable. The same element-wise formulas on the same exact
        integer counts as :meth:`from_counts`, so every value is bit-identical to it (checked on the first
        resample; any disagreement or error falls back to the one-by-one path). Resamples with fewer than two
        distinct (true, predicted) pairs take :meth:`from_counts` itself, as before."""
        return _batch_from_counts(self, counts)

    def from_counts(self, counts: NDArray[Any], idx: Optional[NDArray[np.int64]] = None) -> float:
        """The metric on observations summarised by ``counts`` (equal to calling it on them directly)."""
        if self._labels is None:  # pragma: no cover - guarded by callers
            raise RuntimeError("not compressible")
        nz = np.flatnonzero(counts)
        if nz.shape[0] < 2 and idx is not None:
            return self(idx, compress=False)  # a single distinct pair: use the observations themselves
        k = self._k
        kw = dict(self.kwargs)
        kw["sample_weight"] = counts[nz].astype(np.float64)
        return float(self.fn(self._labels[nz // k], self._labels[nz % k], **kw))

    def __call__(self, idx: Optional[NDArray[np.int64]] = None, *, compress: bool = True) -> float:
        if compress and idx is not None and self._codes is not None:
            return self.from_counts(self.code_counts(idx), idx)
        if idx is None:
            yt, s, w = self.y_true, self.second, self.weight
        else:
            yt, s = self.y_true[idx], self.second[idx]
            w = None if self.weight is None else self.weight[idx]
        kw = dict(self.kwargs)
        if w is not None:
            kw["sample_weight"] = w
        return float(self.fn(yt, s, **kw))


# Code counts of the current batch of resamples, per (k, digest of the codes): see batch_code_counts.
_COUNTS_CACHE: dict[Any, Any] = {}
_COUNTS_LOCK = threading.Lock()

_BATCH_AVERAGED = {"precision", "recall", "specificity", "npv", "jaccard", "f1", "fbeta"}


def _batch_from_counts(call: MetricCall, counts: NDArray[Any]) -> Optional[NDArray[np.float64]]:
    from ..classification import metrics as cm_mod
    from ..core.validation import safe_divide, validate_zero_division

    name = getattr(call.fn, "__name__", "")
    k = call._k
    if call._labels is None or counts.ndim != 2 or counts.shape[0] == 0:
        return None
    if getattr(cm_mod, name, None) is not call.fn:
        return None
    kw = call.kwargs
    b = counts.shape[0]
    if int(counts[0].sum()) ** 2 >= 2**53:  # keep every product of counts exact
        return None
    cmat = counts.astype(np.float64).reshape(b, k, k)
    tp = np.diagonal(cmat, axis1=1, axis2=2).copy()
    col, row = cmat.sum(1), cmat.sum(2)  # predicted, true totals: exact integers
    total = row.sum(1)
    values: NDArray[np.float64]
    if name == "accuracy":
        if set(kw):
            return None
        values = tp.sum(1) / total
    elif name == "balanced_accuracy":
        if set(kw) - {"adjusted"}:
            return None
        adjusted = bool(kw.get("adjusted", False))
        values = np.empty(b)
        for r in range(b):
            present = row[r] > 0
            score = float(np.mean(tp[r][present] / row[r][present]))
            if adjusted:
                kk = int(present.sum())
                chance = 1.0 / kk
                score = (score - chance) / (1 - chance) if kk > 1 else 0.0
            values[r] = score
    elif name == "mcc":
        if set(kw) - {"zero_division"}:
            return None
        zd = validate_zero_division(kw.get("zero_division", "warn"))
        c, s = tp.sum(1), total
        cov_ytyp = c * s - (row * col).sum(1)
        cov_ypyp = s * s - (col * col).sum(1)
        cov_ytyt = s * s - (row * row).sum(1)
        values = safe_divide(cov_ytyp, np.sqrt(cov_ytyt * cov_ypyp), zero_division=zd, metric="MCC")
    elif name == "cohen_kappa":
        if set(kw) - {"labels", "weights", "zero_division"} or "labels" not in kw:
            return None
        if not np.array_equal(np.asarray(kw["labels"]), call._labels):
            return None
        zd = validate_zero_division(kw.get("zero_division", "warn"))
        weights = kw.get("weights")
        if weights is None:
            w = 1.0 - np.eye(k)
        elif weights in ("linear", "quadratic"):
            grid = np.abs(np.subtract.outer(np.arange(k), np.arange(k))).astype(float)
            w = grid if weights == "linear" else grid**2
        else:
            return None
        expected = row[:, :, None] * col[:, None, :] / total[:, None, None]
        observed_sum = (w * cmat).reshape(b, k * k).sum(axis=1)
        expected_sum = (w * expected).reshape(b, k * k).sum(axis=1)
        values = 1 - safe_divide(observed_sum, expected_sum, zero_division=zd, metric="Cohen's kappa")
    elif name in _BATCH_AVERAGED:
        if set(kw) - {"labels", "average", "pos_label", "zero_division", "beta"} or "labels" not in kw:
            return None
        if not np.array_equal(np.asarray(kw["labels"]), call._labels):
            return None
        zd = validate_zero_division(kw.get("zero_division", "warn"))
        avg = kw.get("average", "auto")
        if avg == "auto":
            avg = "binary" if k == 2 else "macro"
        if name == "fbeta":
            fn = cm_mod._fbeta_fn(kw["beta"])
        elif name == "f1":
            fn = cm_mod._fbeta_fn(1.0)
        else:
            fn = getattr(cm_mod, "_" + name)
        fp, fnn = col - tp, row - tp
        tn = total[:, None] - tp - fp - fnn
        if avg == "binary":
            if k != 2:
                return None
            pos = kw.get("pos_label")
            labels = call._labels.tolist()
            if pos is None:
                if not set(labels) <= {0, 1, -1}:
                    return None
                pos = 1
            if pos not in labels:
                return None
            j = labels.index(pos)
            values = fn(tp[:, j], fp[:, j], fnn[:, j], tn[:, j], zd)
        elif avg == "micro":
            values = fn(tp.sum(1), fp.sum(1), fnn.sum(1), tn.sum(1), zd)
        elif avg in ("macro", "weighted"):
            per = fn(tp, fp, fnn, tn, zd)
            values = np.empty(b)
            for r in range(b):
                if avg == "macro":
                    values[r] = float(np.mean(per[r]))
                else:
                    values[r] = float(
                        safe_divide((per[r] * row[r]).sum(), row[r].sum(), zero_division=zd, metric=name)
                    )
        else:
            return None
    else:
        return None
    values = np.asarray(values, dtype=np.float64)
    few = np.count_nonzero(counts, axis=1) < 2
    first = int(np.flatnonzero(~few)[0]) if (~few).any() else -1
    if first >= 0:
        try:
            ref = call.from_counts(counts[first])
        except EvalSuiteError:
            return None
        if not (ref == values[first] or (np.isnan(ref) and np.isnan(values[first]))):
            return None
    for r in np.flatnonzero(few).tolist():
        values[r] = np.nan  # the caller evaluates these one by one
    return values


_BATCH_REGRESSION = {"mae", "mse", "rmse", "mean_bias_error", "max_error", "r2"}
_BATCH_ELEMENTS = 4_000_000  # resample × observation values held at once


def _probability_losses(call: MetricCall) -> Optional[NDArray[np.float64]]:
    """Per-observation log loss or Brier terms of the whole sample (unweighted, labels fixed), whose mean over
    a resample is the metric on that resample; None when not applicable."""
    from ..classification import metrics as cm_mod

    name = getattr(call.fn, "__name__", "")
    if name not in ("log_loss", "brier_score") or getattr(cm_mod, name, None) is not call.fn:
        return None
    kw = call.kwargs
    if call.items or call.weight is not None or set(kw) - {"labels", "pos_label"} or "labels" not in kw:
        return None
    try:
        ctx = cm_mod._ctx(call.y_true, None, y_prob=call.second, labels=kw["labels"])
        if ctx.target_type not in ("binary", "multiclass"):
            return None
        if name == "log_loss":
            eps = np.finfo(np.float64).eps
            p = np.clip(ctx.y_prob, eps, 1 - eps)
            if ctx.target_type == "binary":
                y = cm_mod._binary_target(ctx, kw.get("pos_label"))
                return np.asarray(-(y * np.log(p) + (1 - y) * np.log(1 - p)), dtype=np.float64)
            return np.asarray(-np.log(p[np.arange(ctx.n), ctx.true_idx]), dtype=np.float64)
        if ctx.target_type == "binary":
            return np.asarray(
                (ctx.y_prob - cm_mod._binary_target(ctx, kw.get("pos_label"))) ** 2, dtype=np.float64
            )
        onehot = np.eye(ctx.labels.shape[0])[ctx.true_idx]
        return np.asarray(((ctx.y_prob - onehot) ** 2).sum(axis=1), dtype=np.float64)
    except EvalSuiteError:
        return None


def _batch_text(call: MetricCall, indices: NDArray[np.int64]) -> Optional[NDArray[np.float64]]:
    """Corpus BLEU from per-segment statistics summed per resample, and ROUGE (mean of per-item scores) from
    the per-item scores gathered per resample: each text is scored once instead of once per resample."""
    from ..text import generation as gen

    name = getattr(call.fn, "__name__", "")
    if getattr(gen, name, None) is not call.fn or call.weight is not None:
        return None
    refs, preds = call.y_true.tolist(), call.second.tolist()
    try:
        if name == "bleu":
            kw = call.kwargs
            if set(kw) - {"max_order", "smooth", "smooth_value", "lowercase", "tokenize", "effective_order"}:
                return None
            out = np.asarray(gen._bleu(refs, preds, resamples=indices, **kw).value, dtype=np.float64)
        elif name in ("rouge_1", "rouge_2", "rouge_l", "rouge_lsum"):
            kw = call.kwargs
            if set(kw) - {"measure", "stemmer", "average"} or kw.get("average", "mean") != "mean":
                return None
            variant = {"rouge_1": "1", "rouge_2": "2", "rouge_l": "L", "rouge_lsum": "Lsum"}[name]
            per = gen._rouge(variant, refs, preds, kw.get("measure", "fmeasure"), kw.get("stemmer"), gen._ITEMS)
            items = np.asarray(per.value, dtype=np.float64)
            out = np.empty(indices.shape[0])
            step = max(1, _BATCH_ELEMENTS // max(1, indices.shape[1]))
            for a in range(0, indices.shape[0], step):
                out[a : a + step] = items[indices[a : a + step]].mean(axis=1)
        else:
            return None
    except EvalSuiteError:
        return None
    return _checked(call, indices, out)


def _batch_regression(call: MetricCall, indices: NDArray[np.int64]) -> Optional[NDArray[np.float64]]:
    from ..regression import metrics as reg

    name = getattr(call.fn, "__name__", "")
    if call.items and indices.ndim == 2 and indices.shape[0] and indices.shape[1]:
        return _batch_text(call, indices)
    if name in ("log_loss", "brier_score") and indices.ndim == 2 and indices.shape[0] and indices.shape[1]:
        losses = _probability_losses(call)
        if losses is None or losses.ndim != 1:
            return None
        m = indices.shape[1]
        out = np.empty(indices.shape[0])
        step = max(1, _BATCH_ELEMENTS // m)
        for a in range(0, indices.shape[0], step):
            out[a : a + step] = losses[indices[a : a + step]].sum(axis=1) / float(m)  # np.average, unit weights
        return _checked(call, indices, out)
    if (
        name not in _BATCH_REGRESSION
        or getattr(reg, name, None) is not call.fn
        or call.items
        or call.weight is not None
        or indices.ndim != 2
        or indices.shape[0] == 0
        or indices.shape[1] == 0
        or set(call.kwargs) - {"multioutput"}
        or call.y_true.ndim != 1
        or call.second.ndim != 1
        or call.y_true.dtype.kind not in "iuf"
        or call.second.dtype.kind not in "iuf"
    ):
        return None
    yt = call.y_true.astype(np.float64, copy=False)
    yp = call.second.astype(np.float64, copy=False)
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        return None
    err = yp - yt
    c = core
    if c is not None:
        # One resample per task on every core; NumPy's pairwise sums, so the values are identical.
        idx_arr, idx_view = array_view(indices, np.int64)
        err_arr, err_view = array_view(err, np.float64)
        yt_arr, yt_view = array_view(yt, np.float64)
        kind = ("mae", "mean_bias_error", "max_error", "mse", "rmse", "r2").index(name)
        vals = np.asarray(c.bootstrap_regression(err_view, yt_view, idx_view, indices.shape[0], kind))
        del idx_arr, err_arr, yt_arr
        if name == "rmse" and not np.all(np.isfinite(vals)):
            return None  # the rescaled path of rmse() handles overflow
        return _checked(call, indices, vals)
    out = np.empty(indices.shape[0])
    step = max(1, _BATCH_ELEMENTS // indices.shape[1])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for a in range(0, indices.shape[0], step):
            idx = indices[a : a + step]
            e = err[idx]
            if name == "mae":
                v = np.abs(e).mean(axis=1)
            elif name == "mean_bias_error":
                v = e.mean(axis=1)
            elif name == "max_error":
                v = np.abs(e).max(axis=1)
            elif name in ("mse", "rmse"):
                v = (e * e).mean(axis=1)
                if name == "rmse":
                    v = np.sqrt(v)
                    if not np.all(np.isfinite(v)):
                        return None  # the rescaled path of rmse() handles overflow
            else:  # r2
                t = yt[idx]
                mean = t.mean(axis=1)
                dev = t - mean[:, None]
                ss_res = (e * e).sum(axis=1)
                ss_tot = (dev * dev).sum(axis=1)
                const = ss_tot == 0
                v = np.where(const, np.where(ss_res == 0, 1.0, 0.0), 1 - ss_res / np.where(const, 1.0, ss_tot))
            out[a : a + step] = v
    return _checked(call, indices, out)


def _checked(
    call: MetricCall, indices: NDArray[np.int64], out: NDArray[np.float64]
) -> Optional[NDArray[np.float64]]:
    """``out`` when its first row equals the metric called on that row (the safety net of the batched paths)."""
    try:
        ref = call(indices[0])
    except EvalSuiteError:
        return None
    if not (ref == out[0] or (np.isnan(ref) and np.isnan(out[0]))):
        return None
    return out
