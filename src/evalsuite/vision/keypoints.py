"""Keypoint (pose) evaluation with Object Keypoint Similarity, as the COCO keypoint benchmark.

>>> import evalsuite as es
>>> y_true = [{"keypoints": [[[x, y, v], ...]], "area": [a]}, ...]       # per image: G × K × 3, v > 0 visible
>>> y_pred = [{"keypoints": [[[x, y], ...]], "scores": [s]}, ...]        # per image: D × K × 2 (or × 3)
>>> es.keypoint_oks(true_keypoints, predicted_keypoints, area=areas)   # one image: a D × G matrix
>>> es.keypoint_ap(y_true, y_pred)       # AP@[.50:.95], AP50, AP75, AP medium / large, AR — pycocotools numbers

OKS (Ronchi & Perona 2017; COCO): OKS = Σᵢ exp(−dᵢ² / (2 s² kᵢ²)) δ(vᵢ > 0) / Σᵢ δ(vᵢ > 0), with dᵢ the distance
between predicted and true keypoint i, s² the object's area and kᵢ = 2σᵢ (COCO's per-keypoint σ by default, for
the 17 COCO person keypoints). Ground truths with no visible keypoint score detections by their distance to a
box twice the object's size, and are ignored when matching, as in pycocotools. Matching and averaging reuse the
COCO detection evaluation (OKS in place of IoU; thresholds 0.50:0.05:0.95; at most 20 detections per image;
"all", "medium" and "large" areas), so the results agree with ``COCOeval(iouType="keypoints")``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from ..core.exceptions import InputValidationError
from ..core.validation import numeric
from .detection import _COCO_IOUS, _REC_THRS, _evaluate_images, _mean_valid, _Pair

__all__ = ["COCO_KEYPOINT_SIGMAS", "KeypointReport", "keypoint_oks", "keypoint_ap"]

COCO_KEYPOINT_SIGMAS = (
    np.array(
        [0.26, 0.25, 0.25, 0.35, 0.35, 0.79, 0.79, 0.72, 0.72, 0.62, 0.62, 1.07, 1.07, 0.87, 0.87, 0.89, 0.89]
    )
    / 10.0
)

_KP_AREAS = {"all": (0.0, 1e10), "medium": (32.0**2, 96.0**2), "large": (96.0**2, 1e10)}


def _sigmas(sigmas: Any, k: int) -> NDArray[np.float64]:
    if sigmas is None:
        if k != COCO_KEYPOINT_SIGMAS.size:
            raise InputValidationError(
                f"Give sigmas= for {k} keypoints (the COCO defaults are for the 17 COCO person keypoints)."
            )
        return COCO_KEYPOINT_SIGMAS
    s = numeric(sigmas, "sigmas").ravel()
    if s.size != k or np.any(s <= 0):
        raise InputValidationError(f"sigmas must hold {k} positive values.")
    return s


def _kp(x: Any, name: str, need_vis: bool) -> NDArray[np.float64]:
    a = numeric(x if x is not None else [], name)
    if a.size == 0:
        return np.zeros((0, 0, 3 if need_vis else 2))
    if a.ndim == 2:  # flat COCO lists [x1, y1, v1, x2, ...]
        if a.shape[1] % 3:
            raise InputValidationError(f"{name}: flat keypoint rows must hold (x, y, visibility) triples.")
        a = a.reshape(a.shape[0], -1, 3)
    if a.ndim != 3 or a.shape[2] not in ((3,) if need_vis else (2, 3)):
        raise InputValidationError(
            f"{name} must be objects × keypoints × {'3 (x, y, v)' if need_vis else '2 or 3'}."
        )
    if not np.all(np.isfinite(a[:, :, :2])):
        raise InputValidationError(f"{name} must hold finite coordinates.")
    return a


def _gt_boxes(kps: NDArray[np.float64], boxes: Any) -> NDArray[np.float64]:
    """x, y, w, h per ground truth (from ``boxes`` or the extent of the visible keypoints)."""
    if boxes is not None:
        b = numeric(boxes, "boxes")
        if b.shape != (kps.shape[0], 4):
            raise InputValidationError("boxes must be G × 4 (x, y, width, height).")
        return b
    out = np.zeros((kps.shape[0], 4))
    for j, g in enumerate(kps):
        vis = g[:, 2] > 0
        if vis.any():
            x0, y0 = g[vis, 0].min(), g[vis, 1].min()
            out[j] = (x0, y0, g[vis, 0].max() - x0, g[vis, 1].max() - y0)
    return out


def _oks(
    gt: NDArray[np.float64],
    dt: NDArray[np.float64],
    area: NDArray[np.float64],
    bbox: NDArray[np.float64],
    sigmas: NDArray[np.float64],
) -> NDArray[np.float64]:
    """D × G OKS matrix (pycocotools ``computeOks``)."""
    var = (sigmas * 2) ** 2
    out = np.zeros((dt.shape[0], gt.shape[0]))
    for j in range(gt.shape[0]):
        xg, yg, vg = gt[j, :, 0], gt[j, :, 1], gt[j, :, 2]
        k1 = int(np.count_nonzero(vg > 0))
        bx, by, bw, bh = bbox[j]
        x0, x1, y0, y1 = bx - bw, bx + bw * 2, by - bh, by + bh * 2
        xd, yd = dt[:, :, 0], dt[:, :, 1]
        if k1 > 0:
            dx, dy = xd - xg, yd - yg
        else:
            dx = np.maximum(0, x0 - xd) + np.maximum(0, xd - x1)
            dy = np.maximum(0, y0 - yd) + np.maximum(0, yd - y1)
        e = (dx**2 + dy**2) / var / (area[j] + np.spacing(1)) / 2
        if k1 > 0:
            e = e[:, vg > 0]
        out[:, j] = np.sum(np.exp(-e), axis=1) / e.shape[1]
    return out


def keypoint_oks(
    y_true: Any, y_pred: Any, *, area: Any, sigmas: Any = None, boxes: Any = None
) -> NDArray[np.float64]:
    """Object Keypoint Similarity between every predicted (D × K × 2) and true (G × K × 3, visibility last)
    object of one image: a D × G matrix. ``area`` is each true object's area (s²)."""
    gt = _kp(y_true, "y_true", True)
    dt = _kp(y_pred, "y_pred", False)
    if gt.shape[0] == 0 or dt.shape[0] == 0:
        return np.zeros((dt.shape[0], gt.shape[0]))
    if dt.shape[1] != gt.shape[1]:
        raise InputValidationError("Predictions and ground truth must have the same number of keypoints.")
    a = numeric(area, "area").ravel()
    if a.size != gt.shape[0] or np.any(a < 0):
        raise InputValidationError("area must hold one non-negative value per true object.")
    return _oks(gt, dt, a, _gt_boxes(gt, boxes), _sigmas(sigmas, gt.shape[1]))


@dataclass(frozen=True)
class KeypointReport:
    """COCO keypoint results: ``values`` holds ``ap``, ``ap_50``, ``ap_75``, ``ap_medium``, ``ap_large``, ``ar``,
    ``ar_50``, ``ar_75``, ``ar_medium`` and ``ar_large``."""

    values: Mapping[str, float]
    n_images: int
    n_objects: int

    def __getitem__(self, key: str) -> float:
        return float(self.values[key])

    def summary(self) -> str:
        v = self.values
        return (
            f"Keypoints (OKS, {self.n_images} images, {self.n_objects} objects): AP {v['ap']:.3f}, "
            f"AP50 {v['ap_50']:.3f}, AP75 {v['ap_75']:.3f}, AP(M) {v['ap_medium']:.3f}, "
            f"AP(L) {v['ap_large']:.3f}; AR {v['ar']:.3f}"
        )

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        return {"values": dict(self.values), "n_images": self.n_images, "n_objects": self.n_objects}

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=True)

    def to_markdown(self) -> str:
        rows = ["| Metric | Value |", "| --- | ---: |"] + [f"| {k} | {v:.4f} |" for k, v in self.values.items()]
        return "\n".join(rows) + "\n"

    def to_html(self) -> str:
        from ..html_report import _markdown_tables

        return _markdown_tables(self.to_markdown())

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())


def keypoint_ap(
    y_true: Sequence[Mapping[str, Any]],
    y_pred: Sequence[Mapping[str, Any]],
    *,
    sigmas: Any = None,
    max_detections: int = 20,
) -> KeypointReport:
    """COCO keypoint average precision and recall over OKS thresholds 0.50:0.05:0.95. Each ``y_true`` image:
    ``keypoints`` (G × K × 3), ``area`` (G), optional ``boxes`` (G × 4, x y w h; default: the visible keypoints'
    extent) and ``iscrowd``; each ``y_pred`` image: ``keypoints`` (D × K × 2 or 3) and ``scores`` (D). One
    object category (e.g. person)."""
    t, p = list(y_true), list(y_pred)
    if len(t) != len(p) or not t:
        raise InputValidationError("y_true and y_pred must list the same, non-zero number of images.")
    if int(max_detections) < 1:
        raise InputValidationError("max_detections must be at least 1.")
    pairs: list[_Pair] = []
    n_obj = 0
    k_ref: Optional[int] = None
    for i, (g, d) in enumerate(zip(t, p)):
        if not isinstance(g, Mapping) or not isinstance(d, Mapping):
            raise InputValidationError(f"Image {i}: expected dicts.")
        gt = _kp(g.get("keypoints"), f"y_true[{i}]['keypoints']", True)
        dt = _kp(d.get("keypoints"), f"y_pred[{i}]['keypoints']", False)
        G, D = gt.shape[0], dt.shape[0]
        for arr in (gt, dt):
            if arr.shape[0]:
                if k_ref is None:
                    k_ref = arr.shape[1]
                elif arr.shape[1] != k_ref:
                    raise InputValidationError("Every object must have the same number of keypoints.")
        area = numeric(g.get("area", []), f"y_true[{i}]['area']").ravel() if G else np.zeros(0)
        if area.size != G:
            raise InputValidationError(f"y_true[{i}]['area'] must hold one area per object ({G}).")
        crowd = np.asarray(g.get("iscrowd", np.zeros(G)), dtype=bool).ravel()
        if crowd.size != G:
            raise InputValidationError(f"y_true[{i}]['iscrowd'] must hold one flag per object.")
        scores = numeric(d.get("scores", []), f"y_pred[{i}]['scores']").ravel() if D else np.zeros(0)
        if scores.size != D:
            raise InputValidationError(f"y_pred[{i}]['scores'] must hold one score per detection ({D}).")
        order = np.argsort(-scores, kind="mergesort")[: int(max_detections)]
        dt, scores = dt[order], scores[order]
        # a detection's area is its keypoints' bounding-box area (pycocotools loadRes)
        if dt.shape[0]:
            w = dt[:, :, 0].max(axis=1) - dt[:, :, 0].min(axis=1)
            h = dt[:, :, 1].max(axis=1) - dt[:, :, 1].min(axis=1)
            dt_area = w * h
        else:
            dt_area = np.zeros(0)
        n_obj += int(np.count_nonzero(~crowd & (gt[:, :, 2] > 0).any(axis=1))) if G else 0
        if G and dt.shape[0]:
            oks = _oks(gt, dt, area, _gt_boxes(gt, g.get("boxes")), _sigmas(sigmas, gt.shape[1]))
        else:
            oks = np.zeros((dt.shape[0], G))
        # ground truths without a visible keypoint are ignored (pycocotools); an area below every range does that
        no_kp = ~(gt[:, :, 2] > 0).any(axis=1) if G else np.zeros(0, dtype=bool)
        g_area = np.where(no_kp, -1.0, area)
        pairs.append(_Pair(np.zeros((G, 4)), crowd, g_area, np.zeros((dt.shape[0], 4)), scores, dt_area, oks))
    values: dict[str, float] = {}
    for name, rng in _KP_AREAS.items():
        prec, rec = _accumulate(pairs, rng, int(max_detections))
        suffix = "" if name == "all" else f"_{name}"
        values[f"ap{suffix}"] = _mean_valid(prec)
        if name == "all":
            values["ap_50"] = _mean_valid(prec[0])
            values["ap_75"] = _mean_valid(prec[5])
        values[f"ar{suffix}"] = _mean_valid(rec)
        if name == "all":
            values["ar_50"] = _mean_valid(rec[0:1])
            values["ar_75"] = _mean_valid(rec[5:6])
    names = ["ap", "ap_50", "ap_75", "ap_medium", "ap_large", "ar", "ar_50", "ar_75", "ar_medium", "ar_large"]
    return KeypointReport({k: values[k] for k in names}, len(t), n_obj)


def _accumulate(
    pairs: list[_Pair], area_rng: tuple[float, float], max_det: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """precision (T, R) and recall (T,) for one area range, as COCOeval.accumulate (-1 when undefined)."""
    t_n, r_n = _COCO_IOUS.size, _REC_THRS.size
    prec = -np.ones((t_n, r_n))
    rec = -np.ones(t_n)
    evals = _evaluate_images(pairs, area_rng, _COCO_IOUS)
    if not evals:
        return prec, rec
    npig = int(np.count_nonzero(~np.concatenate([e.gt_ignore for e in evals])))
    if npig == 0:
        return prec, rec
    scores = np.concatenate([e.dt_scores[:max_det] for e in evals])
    order = np.argsort(-scores, kind="mergesort")
    dtm = np.concatenate([e.dt_matched[:, :max_det] for e in evals], axis=1)[:, order]
    dtig = np.concatenate([e.dt_ignore[:, :max_det] for e in evals], axis=1)[:, order]
    tp_sum = np.cumsum(dtm & ~dtig, axis=1).astype(np.float64)
    fp_sum = np.cumsum(~dtm & ~dtig, axis=1).astype(np.float64)
    for ti in range(t_n):
        tp, fp = tp_sum[ti], fp_sum[ti]
        nd = tp.shape[0]
        rc = tp / npig
        pr = tp / (fp + tp + np.spacing(1))
        rec[ti] = rc[-1] if nd else 0.0
        pr = np.maximum.accumulate(pr[::-1])[::-1] if nd else pr
        idx = np.searchsorted(rc, _REC_THRS, side="left")
        q = np.zeros(r_n)
        valid = idx < nd
        q[valid] = pr[idx[valid]]
        prec[ti] = q
    return prec, rec
