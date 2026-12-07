"""Data quality before evaluation: leakage between splits, likely label errors, and a summary card of a data set.

>>> import evalsuite as es
>>> es.leakage_report(train_df, test_df, target="label", id_column="patient_id")
>>> es.label_issues(y, pred_probs)            # likely mislabelled examples (confident learning)
>>> es.dataset_card(test_df, target="label", groups=["sex", "site"])

``leakage_report`` finds test rows that also appear in training (exact duplicates after normalising numbers and
text), near-duplicates (numeric rows within ``near_tol`` standardised units of a training row; texts whose
word-shingle Jaccard similarity is at least ``text_threshold``, found with MinHash), shared identifiers (the same
patient or document in both splits) and features that predict the target almost perfectly (a sign that the
answer leaked into the inputs). ``label_issues`` implements confident learning (Northcutt, Jiang & Chuang 2021):
an example is flagged when its out-of-sample probability for another class clears that class's average
self-confidence threshold. ``dataset_card`` summarises size, missing values, class balance, feature types,
subgroup counts and duplicates.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .core.exceptions import InputValidationError
from .core.options import as_float
from .core.validation import labels_of, numeric

__all__ = [
    "LeakageReport",
    "leakage_report",
    "LabelIssues",
    "label_issues",
    "DatasetCard",
    "dataset_card",
    "DataIssues",
    "data_issues",
    "LabelIssueRows",
    "label_issues_multilabel",
    "label_issues_regression",
    "AnnotatorReport",
    "annotator_report",
]


def _table(data: Any, what: str) -> dict[str, np.ndarray]:
    if hasattr(data, "column_names") and hasattr(data, "column"):  # pyarrow
        cols = {str(c): np.asarray(data.column(c).to_numpy(zero_copy_only=False)) for c in data.column_names}
    elif hasattr(data, "columns") and hasattr(data, "__getitem__") and not isinstance(data, np.ndarray):
        cols = {str(c): np.asarray(data[c]) for c in data.columns}
    elif isinstance(data, Mapping):
        cols = {str(k): np.asarray(v) for k, v in data.items()}
    else:
        arr = np.asarray(data)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise InputValidationError(f"{what} must be a table (DataFrame, dict of columns or 2-D array).")
        cols = {f"x{i}": arr[:, i] for i in range(arr.shape[1])}
    lengths = {v.shape[0] for v in cols.values()}
    if len(lengths) != 1:
        raise InputValidationError(f"All columns of {what} must have the same length.")
    if not cols:
        raise InputValidationError(f"{what} has no columns.")
    return cols


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC of any real scores by the Mann–Whitney rank sum (ties count one half)."""
    from ._stats import rankdata

    npos = int(y.sum())
    nneg = y.size - npos
    if npos == 0 or nneg == 0:
        return math.nan
    return float((rankdata(s)[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def _is_numeric(v: np.ndarray) -> bool:
    return v.dtype.kind in "iufb"


def _missing(v: np.ndarray) -> np.ndarray:
    if v.dtype.kind in "fc":
        return np.asarray(~np.isfinite(v))
    if v.dtype.kind == "O":
        return np.array([x is None or (isinstance(x, float) and math.isnan(x)) for x in v], dtype=bool)
    return np.zeros(v.shape[0], dtype=bool)


def _norm_cell(x: Any) -> str:
    if isinstance(x, (float, np.floating)):
        if math.isnan(float(x)):
            return "nan"
        return repr(round(float(x), 9))
    if isinstance(x, (int, np.integer, bool, np.bool_)):
        return repr(float(x))
    if x is None:
        return "nan"
    return re.sub(r"\s+", " ", str(x).strip().lower())


def _row_hashes(cols: Mapping[str, np.ndarray], names: Sequence[str]) -> list[str]:
    n = len(next(iter(cols.values())))
    out = []
    for i in range(n):
        key = "\x1f".join(_norm_cell(cols[c][i]) for c in names)
        out.append(hashlib.blake2b(key.encode(), digest_size=16).hexdigest())
    return out


def _shingles(text: str, k: int) -> set[str]:
    words = re.findall(r"\w+", str(text).lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _minhash(sets: list[set[str]], n_perm: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    prime = (1 << 61) - 1
    a = rng.integers(1, prime, n_perm, dtype=np.uint64).astype(object)
    b = rng.integers(0, prime, n_perm, dtype=np.uint64).astype(object)
    from ._native import array_view, core

    if core is not None and hasattr(core, "minhash") and sets:
        flat = [
            int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest(), "little") for s in sets for x in s
        ]
        offsets = np.cumsum([0] + [len(s) for s in sets]).astype(np.uint64).tolist()
        harr = np.asarray(flat, dtype=np.uint64)
        _keep, hv = array_view(harr, np.uint64)
        raw = core.minhash(hv, offsets, [int(x) for x in a], [int(x) for x in b])
        return np.asarray(raw, dtype=np.uint64).reshape(len(sets), n_perm)
    sig = np.full((len(sets), n_perm), np.iinfo(np.uint64).max, dtype=np.uint64)
    for i, s in enumerate(sets):
        if not s:
            continue
        hs = [int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest(), "little") for x in s]
        for j in range(n_perm):
            aj, bj = int(a[j]), int(b[j])
            sig[i, j] = min((aj * h + bj) % prime for h in hs)
    return sig


def _near_text(train: np.ndarray, test: np.ndarray, threshold: float, k: int) -> list[tuple[int, int, float]]:
    """(test index, train index, Jaccard) for test texts with a training text of similarity ≥ threshold."""
    tr_sets = [_shingles(t, k) for t in train]
    te_sets = [_shingles(t, k) for t in test]
    n_perm, bands = 64, 16
    rows = n_perm // bands
    sig_tr = _minhash(tr_sets, n_perm, 0)
    sig_te = _minhash(te_sets, n_perm, 0)
    buckets: dict[tuple[int, bytes], list[int]] = {}
    for i in range(len(tr_sets)):
        if not tr_sets[i]:
            continue
        for bnd in range(bands):
            buckets.setdefault((bnd, sig_tr[i, bnd * rows : (bnd + 1) * rows].tobytes()), []).append(i)
    out = []
    for i in range(len(te_sets)):
        if not te_sets[i]:
            continue
        cands: set[int] = set()
        for bnd in range(bands):
            cands.update(buckets.get((bnd, sig_te[i, bnd * rows : (bnd + 1) * rows].tobytes()), ()))
        best, best_j = 0.0, -1
        for j in cands:
            inter = len(te_sets[i] & tr_sets[j])
            jac = inter / len(te_sets[i] | tr_sets[j])
            if jac > best:
                best, best_j = jac, j
        if best >= threshold:
            out.append((i, best_j, best))
    return out


@dataclass(frozen=True)
class LeakageReport:
    """Overlap between a training and a test set. ``findings`` lists each check with the affected test rows."""

    findings: tuple[dict[str, Any], ...]
    settings: Mapping[str, Any]

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())

    @property
    def leaked_rows(self) -> list[int]:
        """Test rows affected by any duplicate or shared-identifier finding (sorted)."""
        rows: set[int] = set()
        for f in self.findings:
            if f["kind"] in ("exact duplicate", "near duplicate", "near-duplicate text", "shared identifier"):
                rows.update(f["test_rows"])
        return sorted(rows)

    @property
    def clean(self) -> bool:
        return not any(f["count"] for f in self.findings)

    def summary(self) -> str:
        s = self.settings
        head = f"Leakage report: train n={s['n_train']}, test n={s['n_test']}"
        if self.clean:
            return head + " — no overlap or target leakage found."
        lines = [
            head
            + f" — {len(self.leaked_rows)} test rows ({len(self.leaked_rows) / s['n_test']:.1%}) overlap training"
        ]
        for f in self.findings:
            if f["count"]:
                lines.append(f"  {f['kind']:<22} {f['count']:>6}  {f['detail']}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        from .core.result import _json_safe

        out: dict[str, Any] = _json_safe(
            {"findings": list(self.findings), "settings": dict(self.settings), "leaked_rows": self.leaked_rows}
        )
        return out

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self, *, digits: int = 3) -> str:
        rows = ["| Check | Count | Detail |", "| --- | ---: | --- |"]
        rows += [f"| {f['kind']} | {f['count']} | {f['detail']} |" for f in self.findings]
        return "\n".join(rows) + "\n"

    def to_html(self, *, digits: int = 3) -> str:
        from .html_report import _markdown_tables

        return _markdown_tables(self.to_markdown(digits=digits))


def leakage_report(
    train: Any,
    test: Any,
    *,
    target: Optional[str] = None,
    id_column: Optional[str] = None,
    text_columns: Optional[Sequence[str]] = None,
    columns: Optional[Sequence[str]] = None,
    near_tol: float = 1e-3,
    text_threshold: float = 0.8,
    shingle: int = 3,
    target_auc: float = 0.99,
) -> LeakageReport:
    """Check a train / test split for leakage (see the module docstring). ``columns`` restricts the feature
    columns compared (default: all shared columns except ``target`` and ``id_column``)."""
    near_tol = as_float(near_tol, "near_tol", finite=False)
    text_threshold = as_float(text_threshold, "text_threshold", finite=False)
    target_auc = as_float(target_auc, "target_auc", finite=False)
    tr, te = _table(train, "train"), _table(test, "test")
    n_tr, n_te = len(next(iter(tr.values()))), len(next(iter(te.values())))
    shared = [c for c in tr if c in te]
    feats = [c for c in (columns or shared) if c in shared and c not in (target, id_column)]
    if columns is not None and len(feats) != len([c for c in columns if c not in (target, id_column)]):
        missing = [c for c in columns if c not in shared]
        raise InputValidationError(f"Columns not in both sets: {', '.join(missing[:5])}.")
    texts = labels_of(text_columns or [], "text_columns")
    findings: list[dict[str, Any]] = []
    if feats:
        h_tr = _row_hashes(tr, feats)
        h_te = _row_hashes(te, feats)
        index: dict[str, int] = {}
        for i, h in enumerate(h_tr):
            index.setdefault(h, i)
        exact = [(i, index[h]) for i, h in enumerate(h_te) if h in index]
        within = n_te - len(set(h_te))
        findings.append(
            {
                "kind": "exact duplicate",
                "count": len(exact),
                "detail": f"test rows identical to a training row on {len(feats)} feature(s)",
                "test_rows": [i for i, _ in exact],
                "pairs": exact[:1000],
            }
        )
        findings.append(
            {
                "kind": "duplicates within test",
                "count": within,
                "detail": "repeated rows inside the test set (inflate its effective size)",
                "test_rows": [],
            }
        )
        num = [c for c in feats if c not in texts and _is_numeric(tr[c]) and _is_numeric(te[c])]
        exact_rows = {i for i, _ in exact}
        if num and n_tr and n_te:
            from ._spatial import nearest

            xtr = np.column_stack([tr[c].astype(float) for c in num])
            xte = np.column_stack([te[c].astype(float) for c in num])
            ok_tr = np.all(np.isfinite(xtr), axis=1)
            ok_te = np.all(np.isfinite(xte), axis=1)
            mu = xtr[ok_tr].mean(axis=0) if ok_tr.any() else np.zeros(len(num))
            sd = xtr[ok_tr].std(axis=0) if ok_tr.any() else np.ones(len(num))
            sd = np.where(sd > 0, sd, 1.0)
            near: list[tuple[int, int, float]] = []
            if ok_tr.any() and ok_te.any():
                dist, idx = nearest((xtr[ok_tr] - mu) / sd, (xte[ok_te] - mu) / sd)
                tr_index = np.flatnonzero(ok_tr)
                for ti, dd, j in zip(np.flatnonzero(ok_te).tolist(), dist, idx):
                    if dd <= near_tol * math.sqrt(len(num)) and ti not in exact_rows:
                        near.append((ti, int(tr_index[j]), float(dd)))
            findings.append(
                {
                    "kind": "near duplicate",
                    "count": len(near),
                    "detail": f"numeric rows within {near_tol:g} standardised units per feature of a training row",
                    "test_rows": [i for i, _, _ in near],
                    "pairs": near[:1000],
                }
            )
    for c in texts:
        if c not in shared:
            raise InputValidationError(f"Text column {c!r} is not in both sets.")
        hits = _near_text(tr[c], te[c], text_threshold, shingle)
        findings.append(
            {
                "kind": "near-duplicate text",
                "count": len(hits),
                "detail": f"{c!r}: Jaccard ≥ {text_threshold:g} on {shingle}-word shingles",
                "test_rows": [i for i, _, _ in hits],
                "pairs": hits[:1000],
            }
        )
    if id_column is not None:
        if id_column not in tr or id_column not in te:
            raise InputValidationError(f"id_column {id_column!r} must be in both sets.")
        ids_tr = {_norm_cell(x) for x in tr[id_column]}
        rows = [i for i, x in enumerate(te[id_column]) if _norm_cell(x) in ids_tr]
        n_ids = len({_norm_cell(te[id_column][i]) for i in rows})
        findings.append(
            {
                "kind": "shared identifier",
                "count": len(rows),
                "detail": f"{n_ids} {id_column!r} value(s) appear in both sets",
                "test_rows": rows,
            }
        )
    if target is not None:
        if target not in tr:
            raise InputValidationError(f"target {target!r} is not a column of train.")
        y = tr[target]
        suspects = []
        labels = np.unique(y[~_missing(y)]) if y.dtype.kind != "O" else np.unique([v for v in y if v is not None])
        if labels.size == 2:
            pos = y == labels.max() if y.dtype.kind != "O" else y == labels[-1]
            for c in feats:
                v = tr[c]
                if not _is_numeric(v):
                    continue
                v = v.astype(float)
                ok = np.isfinite(v)
                if ok.sum() < 10 or np.ptp(v[ok]) == 0:
                    continue
                a = _auc(pos[ok], v[ok])
                if np.isfinite(a) and max(a, 1 - a) >= target_auc:
                    suspects.append((c, max(a, 1 - a)))
        elif labels.size > 2 and _is_numeric(y):
            yt = y.astype(float)
            for c in feats:
                v = tr[c]
                if not _is_numeric(v):
                    continue
                v = v.astype(float)
                ok = np.isfinite(v) & np.isfinite(yt)
                if ok.sum() < 10 or np.ptp(v[ok]) == 0 or np.ptp(yt[ok]) == 0:
                    continue
                r = abs(float(np.corrcoef(v[ok], yt[ok])[0, 1]))
                if r >= target_auc:
                    suspects.append((c, r))
        findings.append(
            {
                "kind": "target leakage",
                "count": len(suspects),
                "detail": ", ".join(f"{c} ({s:.3f})" for c, s in suspects)
                or f"no feature separates {target!r} almost perfectly",
                "test_rows": [],
                "features": [c for c, _ in suspects],
            }
        )
    settings = {"n_train": n_tr, "n_test": n_te, "features": feats, "near_tol": near_tol}
    return LeakageReport(tuple(findings), settings)


# ------------------------------------------------------------------------------------------------ label issues


@dataclass(frozen=True)
class LabelIssues:
    """Examples whose given label looks wrong, ranked by how unlikely the label is under the model."""

    indices: np.ndarray
    given: np.ndarray
    suggested: np.ndarray
    self_confidence: np.ndarray
    classes: tuple[Any, ...]
    noise_rate: float
    confident_joint: np.ndarray
    n: int

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())

    def summary(self) -> str:
        lines = [
            f"Label issues (confident learning): {self.indices.size} of {self.n} examples "
            f"({self.indices.size / self.n:.1%}); estimated label noise {self.noise_rate:.1%}"
        ]
        for i, g, s, c in list(zip(self.indices, self.given, self.suggested, self.self_confidence))[:10]:
            lines.append(f"  row {int(i):<7} labelled {g!s:<10} looks like {s!s:<10} (p(label)={c:.3f})")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        from .core.result import _json_safe

        out: dict[str, Any] = _json_safe(
            {
                "indices": self.indices.tolist(),
                "given": self.given.tolist(),
                "suggested": self.suggested.tolist(),
                "self_confidence": self.self_confidence.tolist(),
                "classes": list(self.classes),
                "noise_rate": self.noise_rate,
                "confident_joint": self.confident_joint.tolist(),
                "n": self.n,
            }
        )
        return out

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self, *, digits: int = 3) -> str:
        rows = ["| Row | Given | Suggested | p(given label) |", "| ---: | --- | --- | ---: |"]
        rows += [
            f"| {int(i)} | {g} | {s} | {c:.{digits}f} |"
            for i, g, s, c in zip(self.indices, self.given, self.suggested, self.self_confidence)
        ]
        return "\n".join(rows) + "\n"

    def to_html(self, *, digits: int = 3) -> str:
        from .html_report import _markdown_tables

        return _markdown_tables(self.to_markdown(digits=digits))


def label_issues(y: Any, pred_probs: Any, *, classes: Any = None) -> LabelIssues:
    """Likely label errors by confident learning (Northcutt et al. 2021). ``pred_probs`` must be out-of-sample
    (e.g. cross-validated) class probabilities, n × k; columns are integer labels, or ``classes=`` gives the label
    of each column. Returned examples are sorted from the most to the least suspicious."""
    from .conformal import _label_index, _probs

    p = _probs(pred_probs, "pred_probs")
    yi, order = _label_index(y, classes, p.shape[1], "y")
    if yi.size != p.shape[0]:
        raise InputValidationError(f"y has {yi.size} labels for {p.shape[0]} probability rows.")
    k = p.shape[1]
    thresholds = np.array([p[yi == j, j].mean() if np.any(yi == j) else np.inf for j in range(k)])
    # as cleanlab: confident in a class when p >= its threshold - 1e-6; with two or more confident classes the
    # guess is the overall argmax; an example whose overall argmax is its given label is never flagged
    above = p >= thresholds[None, :] - 1e-6
    n_conf = above.sum(axis=1)
    has = n_conf > 0
    argmax = np.argmax(p, axis=1)
    pred = np.where(n_conf > 1, argmax, np.argmax(above, axis=1))
    cj = np.zeros((k, k), dtype=np.int64)
    np.add.at(cj, (yi[has], pred[has]), 1)
    flagged = np.flatnonzero(has & (pred != yi) & (argmax != yi))
    sc = p[np.arange(yi.size), yi]
    order_idx = flagged[np.argsort(sc[flagged], kind="stable")]
    noise = float(cj.sum() - np.trace(cj)) / max(1, int(cj.sum()))
    return LabelIssues(
        indices=order_idx,
        given=np.array([order[j] for j in yi[order_idx]], dtype=object),
        suggested=np.array([order[j] for j in pred[order_idx]], dtype=object),
        self_confidence=sc[order_idx],
        classes=order,
        noise_rate=noise,
        confident_joint=cj,
        n=int(yi.size),
    )


def _confident_learning_flags(yi: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Confident-learning off-diagonal flags (as :func:`label_issues` and cleanlab's ``confident_learning``)."""
    k = p.shape[1]
    thresholds = np.array([p[yi == j, j].mean() if np.any(yi == j) else np.inf for j in range(k)])
    above = p >= thresholds[None, :] - 1e-6
    n_conf = above.sum(axis=1)
    argmax = np.argmax(p, axis=1)
    pred = np.where(n_conf > 1, argmax, np.argmax(above, axis=1))
    return np.asarray((n_conf > 0) & (pred != yi) & (argmax != yi))


@dataclass(frozen=True)
class LabelIssueRows:
    """Rows with a suspicious label: ``indices`` (most suspicious first), a ``score`` per row (lower = more
    suspicious) and a plain ``detail`` per row."""

    kind: str
    indices: np.ndarray
    scores: np.ndarray
    details: tuple[str, ...]
    n: int
    method: str

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())

    def summary(self) -> str:
        lines = [
            f"Label issues ({self.kind}, {self.method}): {self.indices.size} of {self.n} examples "
            f"({self.indices.size / max(1, self.n):.1%})"
        ]
        for i, d in list(zip(self.indices, self.details))[:10]:
            lines.append(f"  row {int(i):<7} {d}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        from .core.result import _json_safe

        out: dict[str, Any] = _json_safe(
            {
                "kind": self.kind,
                "method": self.method,
                "indices": self.indices.tolist(),
                "scores": self.scores.tolist(),
                "details": list(self.details),
                "n": self.n,
            }
        )
        return out

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self, *, digits: int = 3) -> str:
        rows = ["| Row | Score | Detail |", "| ---: | ---: | --- |"]
        rows += [
            f"| {int(i)} | {s:.{digits}g} | {d} |" for i, s, d in zip(self.indices, self.scores, self.details)
        ]
        return "\n".join(rows) + "\n"

    def to_html(self, *, digits: int = 3) -> str:
        from .html_report import _markdown_tables

        return _markdown_tables(self.to_markdown(digits=digits))


def label_issues_multilabel(y: Any, pred_probs: Any, *, labels: Optional[Sequence[Any]] = None) -> LabelIssueRows:
    """Likely label errors in multi-label data: confident learning one label at a time (one-vs-rest), an example
    being flagged when any of its labels is (as cleanlab's multi-label ``find_label_issues`` with
    ``filter_by="confident_learning"``). ``y``: n × L 0/1 indicators; ``pred_probs``: n × L out-of-sample
    probabilities. ``score`` is the lowest probability the model gives to the example's given label values."""
    Y = numeric(y, "y")
    P = numeric(pred_probs, "pred_probs")
    if Y.ndim != 2 or P.shape != Y.shape:
        raise InputValidationError("y and pred_probs must both be n × L.")
    if Y.size == 0:
        raise InputValidationError("No examples to check.")
    if not np.all(np.isin(Y, (0, 1))):
        raise InputValidationError("y must hold 0/1 label indicators.")
    if not np.all(np.isfinite(P)) or P.min() < 0 or P.max() > 1:
        raise InputValidationError("pred_probs must hold probabilities in [0, 1].")
    names = list(labels) if labels is not None else list(range(Y.shape[1]))
    if len(names) != Y.shape[1]:
        raise InputValidationError(f"labels has {len(names)} names for {Y.shape[1]} columns.")
    Yi = Y.astype(np.int64)
    flags = np.zeros(Y.shape, dtype=bool)
    for j in range(Y.shape[1]):
        flags[:, j] = _confident_learning_flags(Yi[:, j], np.column_stack([1 - P[:, j], P[:, j]]))
    given_p = np.where(Yi == 1, P, 1 - P)
    score = given_p.min(axis=1)
    rows = np.flatnonzero(flags.any(axis=1))
    rows = rows[np.argsort(score[rows], kind="stable")]
    details = tuple(
        "; ".join(
            f"{names[j]}: labelled {'present' if Yi[i, j] else 'absent'}, p(present)={P[i, j]:.3f}"
            for j in np.flatnonzero(flags[i])
        )
        for i in rows
    )
    return LabelIssueRows(
        "multi-label", rows, score[rows], details, int(Y.shape[0]), "confident learning, one-vs-rest"
    )


def label_issues_regression(y: Any, pred: Any, *, threshold: float = 3.5) -> LabelIssueRows:
    """Likely label errors in regression: targets far from an out-of-sample (e.g. cross-validated) prediction,
    by the modified z-score of the residual, |0.6745 (r − median r) / MAD(r)| > ``threshold`` (Iglewicz &
    Hoaglin 1993). ``score`` is the negative modified z-score (lower = more suspicious)."""
    threshold = as_float(threshold, "threshold", finite=False)
    yv = numeric(y, "y").ravel()
    pv = numeric(pred, "pred").ravel()
    if yv.size != pv.size or yv.size < 3:
        raise InputValidationError("y and pred must have the same length (at least 3).")
    if not (np.all(np.isfinite(yv)) and np.all(np.isfinite(pv))):
        raise InputValidationError("y and pred must be finite.")
    if threshold <= 0:
        raise InputValidationError("threshold must be positive.")
    r = yv - pv
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med)))
    if mad == 0:
        mad = float(np.mean(np.abs(r - med))) / 0.7979 or 1.0  # mean absolute deviation fallback
    z = 0.6745 * (r - med) / mad
    rows = np.flatnonzero(np.abs(z) > threshold)
    rows = rows[np.argsort(-np.abs(z[rows]), kind="stable")]
    details = tuple(f"label {yv[i]:.4g}, predicted {pv[i]:.4g} (modified z {z[i]:+.2f})" for i in rows)
    return LabelIssueRows("regression", rows, -np.abs(z[rows]), details, int(yv.size), "robust residual z-score")


# -------------------------------------------------------------------------------------------------- data cards


@dataclass(frozen=True)
class DatasetCard:
    """A summary of a data set for a paper's methods section or a model card."""

    n: int
    columns: tuple[dict[str, Any], ...]
    target: Optional[dict[str, Any]]
    groups: dict[str, dict[str, int]]
    duplicates: int

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())

    def summary(self) -> str:
        lines = [f"Data set: {self.n} rows, {len(self.columns)} columns, {self.duplicates} duplicate rows"]
        if self.target:
            t = self.target
            dist = ", ".join(f"{k}: {v} ({v / self.n:.1%})" for k, v in list(t["counts"].items())[:10])
            lines.append(f"  Target {t['name']!r} ({t['type']}): {dist}")
        for g, counts in self.groups.items():
            lines.append(f"  {g}: " + ", ".join(f"{k} {v}" for k, v in list(counts.items())[:10]))
        for c in self.columns:
            extra = f"mean {c['mean']:.3g}, SD {c['sd']:.3g}" if "mean" in c else f"{c['unique']} distinct"
            lines.append(f"  {c['name']:<20} {c['type']:<11} missing {c['missing']:.1%}  {extra}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        from .core.result import _json_safe

        out: dict[str, Any] = _json_safe(
            {
                "n": self.n,
                "columns": list(self.columns),
                "target": self.target,
                "groups": self.groups,
                "duplicates": self.duplicates,
            }
        )
        return out

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self, *, digits: int = 3) -> str:
        rows = ["| Column | Type | Missing | Summary |", "| --- | --- | ---: | --- |"]
        for c in self.columns:
            extra = f"mean {c['mean']:.3g}, SD {c['sd']:.3g}" if "mean" in c else f"{c['unique']} distinct"
            rows.append(f"| {c['name']} | {c['type']} | {c['missing']:.1%} | {extra} |")
        if self.target:
            rows += ["", "| Target class | Count | Share |", "| --- | ---: | ---: |"]
            rows += [f"| {k} | {v} | {v / self.n:.1%} |" for k, v in self.target["counts"].items()]
        return "\n".join(rows) + "\n"

    def to_html(self, *, digits: int = 3) -> str:
        from .html_report import _markdown_tables

        return _markdown_tables(self.to_markdown(digits=digits))


def dataset_card(
    data: Any, *, target: Optional[str] = None, groups: Optional[Sequence[str]] = None
) -> DatasetCard:
    """Size, column types, missing values, numeric summaries, class balance of ``target``, counts per subgroup
    (``groups``) and duplicate rows."""
    cols = _table(data, "data")
    n = len(next(iter(cols.values())))
    info = []
    for name, v in cols.items():
        miss = _missing(v)
        row: dict[str, Any] = {"name": name, "missing": float(miss.mean()) if n else 0.0}
        if _is_numeric(v) and v.dtype.kind != "b":
            x = v[~miss].astype(float)
            row["type"] = "numeric"
            row.update(
                mean=float(x.mean()) if x.size else math.nan,
                sd=float(x.std(ddof=1)) if x.size > 1 else math.nan,
                min=float(x.min()) if x.size else math.nan,
                max=float(x.max()) if x.size else math.nan,
            )
        else:
            vals = [str(x) for x, m in zip(v, miss) if not m]
            row["type"] = "boolean" if v.dtype.kind == "b" else "categorical"
            row["unique"] = len(set(vals))
        info.append(row)
    tgt = None
    if target is not None:
        if target not in cols:
            raise InputValidationError(f"target {target!r} is not a column.")
        v = cols[target]
        tvals, tcounts = np.unique([str(x) for x in v], return_counts=True)
        order = np.argsort(-tcounts, kind="stable")
        tgt = {
            "name": target,
            "type": "numeric" if _is_numeric(v) and tvals.size > 20 else "classes",
            "counts": {str(tvals[i]): int(tcounts[i]) for i in order[:50]},
        }
    gtab: dict[str, dict[str, int]] = {}
    for g in labels_of(groups or (), "groups"):
        if g not in cols:
            raise InputValidationError(f"Group column {g!r} is not a column.")
        gvals, gcounts = np.unique([str(x) for x in cols[g]], return_counts=True)
        gtab[g] = {str(a): int(b) for a, b in zip(gvals, gcounts)}
    hashes = _row_hashes(cols, list(cols))
    return DatasetCard(n, tuple(info), tgt, gtab, n - len(set(hashes)))


# ----------------------------------------------------------------------------------------------- one data set


def _near_text_within(
    texts: np.ndarray, threshold: float, k: int, max_pairs: int = 1000
) -> tuple[int, list[int], list[tuple[int, int, float]]]:
    """Near-duplicate texts within one column: (number of pairs i < j with Jaccard ≥ threshold, the rows j that
    have an earlier near-duplicate, up to ``max_pairs`` example pairs). Identical shingle sets are grouped
    first, so the MinHash search runs over distinct texts only."""
    groups: dict[frozenset[str], list[int]] = {}
    for i, t in enumerate(texts):
        st = frozenset(_shingles(t, k))
        if st:
            groups.setdefault(st, []).append(i)
    uniq = list(groups)
    members = [groups[u] for u in uniq]
    count = sum(len(m) * (len(m) - 1) // 2 for m in members)
    rows: set[int] = set()
    examples: list[tuple[int, int, float]] = []
    for m in members:  # identical texts (Jaccard 1)
        rows.update(m[1:])
        for a_i in range(len(m)):
            for b_i in range(a_i + 1, len(m)):
                if len(examples) >= max_pairs:
                    break
                examples.append((m[a_i], m[b_i], 1.0))
    sets = [set(u) for u in uniq]
    n_perm, bands = 64, 16
    r = n_perm // bands
    sig = _minhash(sets, n_perm, 0) if sets else np.zeros((0, n_perm), dtype=np.uint64)
    buckets: dict[tuple[int, bytes], list[int]] = {}
    for u in range(len(sets)):
        for bnd in range(bands):
            buckets.setdefault((bnd, sig[u, bnd * r : (bnd + 1) * r].tobytes()), []).append(u)
    cand: set[tuple[int, int]] = set()
    for mem in buckets.values():
        for a_i in range(len(mem)):
            for b_i in range(a_i + 1, len(mem)):
                cand.add((mem[a_i], mem[b_i]))
    for u, v in sorted(cand):
        jac = len(sets[u] & sets[v]) / len(sets[u] | sets[v])
        if jac < threshold:
            continue
        mu, mv = members[u], members[v]
        count += len(mu) * len(mv)
        lo_u, lo_v = mu[0], mv[0]
        rows.update(x for x in mu if x > lo_v)
        rows.update(x for x in mv if x > lo_u)
        if len(examples) < max_pairs:
            a, b = min(lo_u, lo_v), max(lo_u, lo_v)
            examples.append((a, b, jac))
    return count, sorted(rows), sorted(examples)


@dataclass(frozen=True)
class DataIssues:
    """Problems inside one data set. ``findings``: one entry per check with ``kind``, ``count``, ``detail`` and
    the affected ``rows`` (and ``pairs`` / ``groups`` / ``columns`` where relevant)."""

    findings: tuple[dict[str, Any], ...]
    n: int
    settings: Mapping[str, Any]

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())

    @property
    def clean(self) -> bool:
        return all(f["count"] == 0 for f in self.findings)

    def rows(self, kind: Optional[str] = None) -> list[int]:
        """Rows flagged by any check, or by the check named ``kind`` (sorted)."""
        out: set[int] = set()
        for f in self.findings:
            if kind is None or f["kind"] == kind:
                out.update(f.get("rows", []))
        return sorted(out)

    def summary(self) -> str:
        lines = [f"Data issues ({self.n} rows): " + ("none found" if self.clean else "")]
        for f in self.findings:
            mark = "!" if f["count"] else " "
            lines.append(f"  {mark} {f['kind']:<28} {f['count']:>6}  {f['detail']}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        from .core.result import _json_safe

        out: dict[str, Any] = _json_safe(
            {"n": self.n, "findings": list(self.findings), "settings": dict(self.settings)}
        )
        return out

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        rows = ["| Check | Count | Detail |", "| --- | ---: | --- |"]
        rows += [f"| {f['kind']} | {f['count']} | {f['detail']} |" for f in self.findings]
        return "\n".join(rows) + "\n"

    def to_html(self) -> str:
        from .html_report import _markdown_tables

        return _markdown_tables(self.to_markdown())


def data_issues(
    data: Any,
    *,
    target: Optional[str] = None,
    text_columns: Optional[Sequence[str]] = None,
    id_column: Optional[str] = None,
    near_tol: float = 1e-6,
    text_threshold: float = 0.9,
    shingle: int = 3,
    outlier_z: float = 3.5,
    max_missing: float = 0.5,
) -> DataIssues:
    """Check one data set for: exact duplicate rows; near-duplicate numeric rows (within ``near_tol``
    standardised units per feature); near-duplicate texts (Jaccard ≥ ``text_threshold`` on ``shingle``-word
    shingles); **conflicting labels** (identical features with different ``target`` values); outliers (modified
    z-score |0.6745 (x − median) / MAD| > ``outlier_z`` in any numeric column; Iglewicz & Hoaglin 1993);
    constant columns; columns missing more than ``max_missing``; columns mixing numbers and text; and repeated
    values in ``id_column``."""
    near_tol = as_float(near_tol, "near_tol", finite=False)
    text_threshold = as_float(text_threshold, "text_threshold", finite=False)
    outlier_z = as_float(outlier_z, "outlier_z", finite=False)
    max_missing = as_float(max_missing, "max_missing", finite=False)
    cols = _table(data, "data")
    n = len(next(iter(cols.values())))
    texts = labels_of(text_columns or [], "text_columns")
    for c in [*texts, *(x for x in (target, id_column) if x is not None)]:
        if c not in cols:
            raise InputValidationError(f"Column {c!r} is not in the data.")
    if not 0 < text_threshold <= 1 or near_tol < 0 or outlier_z <= 0 or not 0 < max_missing <= 1:
        raise InputValidationError("Check text_threshold (0, 1], near_tol ≥ 0, outlier_z > 0, max_missing (0, 1].")
    feats = [c for c in cols if c not in (target, id_column)]
    findings: list[dict[str, Any]] = []
    # exact duplicates (all feature columns, target included)
    keys = _row_hashes(cols, [c for c in cols if c != id_column])
    groups: dict[str, list[int]] = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    dup_groups = [g for g in groups.values() if len(g) > 1]
    findings.append(
        {
            "kind": "exact duplicate rows",
            "count": sum(len(g) - 1 for g in dup_groups),
            "detail": f"{len(dup_groups)} groups of identical rows"
            + (" (ignoring the id column)" if id_column else ""),
            "rows": sorted(i for g in dup_groups for i in g[1:]),
            "groups": dup_groups[:1000],
        }
    )
    # conflicting labels
    if target is not None and feats:
        fkeys = _row_hashes(cols, feats)
        by_feat: dict[str, list[int]] = {}
        for i, k in enumerate(fkeys):
            by_feat.setdefault(k, []).append(i)
        conflicts = [
            g for g in by_feat.values() if len(g) > 1 and len({_norm_cell(cols[target][i]) for i in g}) > 1
        ]
        findings.append(
            {
                "kind": "conflicting labels",
                "count": sum(len(g) for g in conflicts),
                "detail": f"{len(conflicts)} groups of identical features with different {target!r}",
                "rows": sorted(i for g in conflicts for i in g),
                "groups": conflicts[:1000],
            }
        )
    num = [c for c in feats if c not in texts and _is_numeric(cols[c]) and cols[c].dtype.kind != "b"]
    # near duplicates (numeric)
    exact_dups = {i for g in dup_groups for i in g}
    if len(num) and n > 1:
        from ._spatial import pairs_within

        x = np.column_stack([cols[c].astype(float) for c in num])
        ok = np.all(np.isfinite(x), axis=1)
        near: list[tuple[int, int]] = []
        if ok.sum() > 1:
            xs = x[ok]
            sd = xs.std(axis=0)
            z = (xs - xs.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
            idx = np.flatnonzero(ok)
            for a, b in pairs_within(z, near_tol * math.sqrt(len(num)) + 1e-12):
                i, j = int(idx[a]), int(idx[b])
                if not (i in exact_dups and j in exact_dups and keys[i] == keys[j]):
                    near.append((i, j))
        findings.append(
            {
                "kind": "near-duplicate rows",
                "count": len(near),
                "detail": f"numeric rows within {near_tol:g} standardised units per feature",
                "rows": sorted({j for _, j in near}),
                "pairs": near[:1000],
            }
        )
    for c in texts:
        n_pairs, rows_c, examples = _near_text_within(cols[c], text_threshold, shingle)
        findings.append(
            {
                "kind": "near-duplicate text",
                "count": n_pairs,
                "detail": f"{c!r}: Jaccard ≥ {text_threshold:g} on {shingle}-word shingles",
                "rows": rows_c,
                "pairs": examples,
            }
        )
    # outliers
    out_rows: set[int] = set()
    per_col = {}
    for c in num:
        v = cols[c].astype(float)
        ok = np.isfinite(v)
        if ok.sum() < 3:
            continue
        med = float(np.median(v[ok]))
        mad = float(np.median(np.abs(v[ok] - med)))
        if mad == 0:
            continue
        zc = 0.6745 * (v - med) / mad
        hit = np.flatnonzero(ok & (np.abs(zc) > outlier_z))
        if hit.size:
            per_col[c] = int(hit.size)
            out_rows.update(hit.tolist())
    findings.append(
        {
            "kind": "outliers",
            "count": len(out_rows),
            "detail": (
                f"modified z > {outlier_z:g} in " + ", ".join(f"{k} ({v})" for k, v in per_col.items())
                if per_col
                else f"no value with modified z > {outlier_z:g}"
            ),
            "rows": sorted(out_rows),
            "columns": per_col,
        }
    )
    # column checks
    constant, mostly_missing, mixed = [], [], []
    for c, v in cols.items():
        miss = _missing(v)
        if n and miss.mean() > max_missing:
            mostly_missing.append(c)
        vals = v[~miss]
        if vals.size and len({_norm_cell(x) for x in vals[: min(vals.size, 100_000)]}) == 1:
            constant.append(c)
        if v.dtype.kind == "O" and vals.size:
            kinds = {
                "number"
                if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)
                else "text"
                for x in vals
            }
            if len(kinds) > 1:
                mixed.append(c)
    findings.append(
        {
            "kind": "constant columns",
            "count": len(constant),
            "detail": ", ".join(constant) or "none",
            "columns": constant,
        }
    )
    findings.append(
        {
            "kind": "mostly missing columns",
            "count": len(mostly_missing),
            "detail": (", ".join(mostly_missing) or "none") + f" (more than {max_missing:.0%} missing)",
            "columns": mostly_missing,
        }
    )
    findings.append(
        {"kind": "mixed-type columns", "count": len(mixed), "detail": ", ".join(mixed) or "none", "columns": mixed}
    )
    if id_column is not None:
        seen: dict[str, list[int]] = {}
        for i, x in enumerate(cols[id_column]):
            seen.setdefault(_norm_cell(x), []).append(i)
        rep = [g for g in seen.values() if len(g) > 1]
        findings.append(
            {
                "kind": "repeated identifiers",
                "count": sum(len(g) for g in rep),
                "detail": f"{len(rep)} {id_column!r} values occur more than once "
                f"(split by {id_column!r} to avoid leakage)",
                "rows": sorted(i for g in rep for i in g),
                "groups": rep[:1000],
            }
        )
    return DataIssues(
        findings=tuple(findings),
        n=n,
        settings={
            "target": target,
            "text_columns": texts,
            "id_column": id_column,
            "near_tol": near_tol,
            "text_threshold": text_threshold,
            "outlier_z": outlier_z,
            "max_missing": max_missing,
        },
    )


# ----------------------------------------------------------------------------------------------- annotators


@dataclass(frozen=True)
class AnnotatorReport:
    """Quality of each annotator. ``rows``: per annotator the number of items, agreement with the majority of
    the other annotators (leave-one-out) with a Wilson interval, Cohen's kappa against that consensus, and
    whether the annotator agrees clearly less than the rest (``flagged``; Holm-adjusted two-proportion test).
    ``alpha``: Krippendorff's alpha (nominal) over everyone."""

    rows: tuple[dict[str, Any], ...]
    alpha: float
    n_items: int
    n_annotators: int
    level: float

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())

    @property
    def flagged(self) -> list[Any]:
        return [r["annotator"] for r in self.rows if r["flagged"]]

    def summary(self) -> str:
        lines = [
            f"Annotators: {self.n_annotators} on {self.n_items} items; Krippendorff's alpha {self.alpha:.3f}"
            + (f"; flagged: {', '.join(map(str, self.flagged))}" if self.flagged else "")
        ]
        for r in self.rows:
            mark = " *" if r["flagged"] else ""
            lines.append(
                f"  {r['annotator']!s:<16} items {r['n_items']:<6} agreement {r['agreement']:.3f} "
                f"({r['low']:.3f}–{r['high']:.3f})  kappa {r['kappa']:.3f}  p(adj)={r['p_adjusted']:.3g}{mark}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        from .core.result import _json_safe

        out: dict[str, Any] = _json_safe(
            {
                "rows": [dict(r) for r in self.rows],
                "alpha": self.alpha,
                "n_items": self.n_items,
                "n_annotators": self.n_annotators,
                "level": self.level,
            }
        )
        return out

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self, *, digits: int = 3) -> str:
        d = digits
        rows = [
            f"Krippendorff's alpha {self.alpha:.{d}f} ({self.n_annotators} annotators, {self.n_items} items)",
            "",
            "| Annotator | Items | Agreement | CI | Kappa | p (adj.) | Flagged |",
            "| --- | ---: | ---: | --- | ---: | ---: | --- |",
        ]
        rows += [
            f"| {r['annotator']} | {r['n_items']} | {r['agreement']:.{d}f} | {r['low']:.{d}f}–{r['high']:.{d}f} | "
            f"{r['kappa']:.{d}f} | {r['p_adjusted']:.3g} | {'yes' if r['flagged'] else ''} |"
            for r in self.rows
        ]
        return "\n".join(rows) + "\n"

    def to_html(self, *, digits: int = 3) -> str:
        from .html_report import _markdown_tables

        return _markdown_tables(self.to_markdown(digits=digits))


def annotator_report(ratings: Any, *, alpha: float = 0.05, level: float = 0.95) -> AnnotatorReport:
    """Annotator quality from labels given by several annotators to the same items. ``ratings``: a table with
    one row per item and one column per annotator (missing = not rated), or records with ``item``,
    ``annotator`` and ``label``. Each annotator's label is compared with the most common label among the other
    annotators of that item (items with at least two other ratings and no tie)."""
    alpha = as_float(alpha, "alpha", finite=False)
    level = as_float(level, "level", finite=False)
    from . import _stats as stats
    from .stats.effect import adjust_pvalues
    from .stats.intervals import proportion_ci

    if isinstance(ratings, (list, tuple)) and ratings and isinstance(ratings[0], Mapping):
        items: dict[Any, dict[Any, Any]] = {}
        for i, r in enumerate(ratings):
            if not all(k in r for k in ("item", "annotator", "label")):
                raise InputValidationError(f"Record {i} needs item, annotator and label.")
            items.setdefault(r["item"], {})[r["annotator"]] = r["label"]
        annotators = sorted({a for d in items.values() for a in d}, key=str)
        table = [[d.get(a) for a in annotators] for d in items.values()]
    else:
        cols = _table(ratings, "ratings")
        annotators = list(cols)
        n_rows = len(next(iter(cols.values())))
        table = [
            [None if _missing(cols[a][i : i + 1])[0] else cols[a][i] for a in annotators] for i in range(n_rows)
        ]
    if len(annotators) < 3:
        raise InputValidationError("Need at least three annotators (a leave-one-out majority needs two others).")
    norm = [[None if v is None else _norm_cell(v) for v in row] for row in table]
    labels = sorted({v for row in norm for v in row if v is not None})
    if len(labels) < 2:
        raise InputValidationError("All ratings are the same label; agreement is undefined.")
    code = {v: i for i, v in enumerate(labels)}
    hits: dict[int, list[tuple[int, int]]] = {j: [] for j in range(len(annotators))}  # (own, consensus)
    for row in norm:
        for j, v in enumerate(row):
            if v is None:
                continue
            others = [o for k, o in enumerate(row) if k != j and o is not None]
            if len(others) < 2:
                continue
            counts: dict[str, int] = {}
            for o in others:
                counts[o] = counts.get(o, 0) + 1
            top = max(counts.values())
            winners = [k for k, c in counts.items() if c == top]
            if len(winners) == 1:
                hits[j].append((code[v], code[winners[0]]))
    agree = {j: sum(a == b for a, b in h) for j, h in hits.items()}
    total = {j: len(h) for j, h in hits.items()}
    rows = []
    pvals = []
    for j, a_name in enumerate(annotators):
        n_j = total[j]
        if n_j == 0:
            rows.append(
                {
                    "annotator": a_name,
                    "n_items": 0,
                    "agreement": math.nan,
                    "low": math.nan,
                    "high": math.nan,
                    "kappa": math.nan,
                    "p_value": 1.0,
                }
            )
            pvals.append(1.0)
            continue
        k_j = agree[j]
        ci = proportion_ci(k_j, n_j, level=level)
        own = np.array([a for a, _ in hits[j]])
        cons = np.array([b for _, b in hits[j]])
        po = k_j / n_j
        pe = float(sum(np.mean(own == c) * np.mean(cons == c) for c in range(len(labels))))
        kappa = (po - pe) / (1 - pe) if pe < 1 else math.nan
        k_rest = sum(agree[i] for i in agree if i != j)
        n_rest = sum(total[i] for i in total if i != j)
        if n_rest:
            pool = (k_j + k_rest) / (n_j + n_rest)
            se = math.sqrt(pool * (1 - pool) * (1 / n_j + 1 / n_rest)) if 0 < pool < 1 else 0.0
            zst = (po - k_rest / n_rest) / se if se > 0 else 0.0
            p = float(stats.norm.cdf(zst))  # one-sided: lower agreement than the rest
        else:
            p = 1.0
        pvals.append(p)
        rows.append(
            {
                "annotator": a_name,
                "n_items": n_j,
                "agreement": po,
                "low": ci.low,
                "high": ci.high,
                "kappa": kappa,
                "p_value": p,
            }
        )
    adj = np.atleast_1d(adjust_pvalues(pvals, method="holm"))
    for r, a in zip(rows, adj):
        r["p_adjusted"] = float(a)
        r["flagged"] = bool(a < alpha)
    from .text.judge import krippendorff_alpha

    mat = np.array([[np.nan if v is None else float(code[v]) for v in row] for row in norm]).T
    kal = float(krippendorff_alpha(mat, level="nominal").value)
    return AnnotatorReport(tuple(rows), kal, len(norm), len(annotators), level)
