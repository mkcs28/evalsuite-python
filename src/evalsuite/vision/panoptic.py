"""Panoptic segmentation quality (PQ = SQ × RQ; Kirillov et al., CVPR 2019), as the COCO panoptic benchmark.

>>> import evalsuite as es
>>> y_true = [{"segments": id_map, "categories": {1: 7, 2: 7, 3: 21}, "iscrowd": {3: 1}}, ...]   # id 0 = void
>>> y_pred = [{"segments": id_map, "categories": {1: 7, 2: 21}}, ...]
>>> es.panoptic_quality(y_true, y_pred, things={7})        # PQ / SQ / RQ overall, things, stuff, per class

``segments`` is an H × W array of segment ids per image (0 = void / unlabelled), ``categories`` maps each
segment id to its class. A predicted and a true segment of the same class match when their IoU exceeds 0.5,
void pixels being left out of the union; true crowd segments are never matched, and an unmatched prediction
mostly covering void (or a crowd region of its class) is not a false positive. Per class
PQ = Σ IoU(TP) / (TP + ½FP + ½FN), SQ = Σ IoU(TP) / TP, RQ = TP / (TP + ½FP + ½FN); the averages are over
classes that occur. This follows panopticapi's ``pq_compute`` line for line.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ..core.exceptions import InputValidationError

__all__ = ["PanopticReport", "panoptic_quality"]

_OFFSET = 256 * 256 * 256


@dataclass(frozen=True)
class PanopticReport:
    """``overall``, ``things`` and ``stuff``: {"pq", "sq", "rq", "n"} (n = classes averaged); ``per_class``:
    class -> {"pq", "sq", "rq", "tp", "fp", "fn"}."""

    overall: Mapping[str, float]
    things: Optional[Mapping[str, float]]
    stuff: Optional[Mapping[str, float]]
    per_class: Mapping[Any, Mapping[str, float]]
    n_images: int

    @property
    def pq(self) -> float:
        return float(self.overall["pq"])

    def summary(self) -> str:
        lines = [f"Panoptic quality ({self.n_images} images)", "             PQ      SQ      RQ   classes"]
        for name, d in (("All", self.overall), ("Things", self.things), ("Stuff", self.stuff)):
            if d is not None:
                lines.append(
                    f"  {name:<8} {100 * d['pq']:6.2f}  {100 * d['sq']:6.2f}  {100 * d['rq']:6.2f}  {d['n']:>6.0f}"
                )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": dict(self.overall),
            "things": dict(self.things) if self.things is not None else None,
            "stuff": dict(self.stuff) if self.stuff is not None else None,
            "per_class": {str(k): dict(v) for k, v in self.per_class.items()},
            "n_images": self.n_images,
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        rows = ["| | PQ | SQ | RQ | classes |", "| --- | ---: | ---: | ---: | ---: |"]
        for name, d in (("All", self.overall), ("Things", self.things), ("Stuff", self.stuff)):
            if d is not None:
                rows.append(f"| {name} | {d['pq']:.4f} | {d['sq']:.4f} | {d['rq']:.4f} | {d['n']:.0f} |")
        rows += [
            "",
            "| Class | PQ | SQ | RQ | TP | FP | FN |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        rows += [
            f"| {c} | {v['pq']:.4f} | {v['sq']:.4f} | {v['rq']:.4f} | {v['tp']:.0f} | {v['fp']:.0f} | "
            f"{v['fn']:.0f} |"
            for c, v in self.per_class.items()
        ]
        return "\n".join(rows) + "\n"

    def to_html(self) -> str:
        from ..html_report import _markdown_tables

        return _markdown_tables(self.to_markdown())

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())


def _image(d: Any, name: str, crowd_ok: bool) -> tuple[np.ndarray, dict[int, Any], dict[int, int]]:
    if not isinstance(d, Mapping) or "segments" not in d or "categories" not in d:
        raise InputValidationError(f"{name} must be a dict with 'segments' (H × W ids) and 'categories'.")
    seg = np.asarray(d["segments"])
    if seg.ndim != 2 or seg.dtype.kind not in "iu" or (seg.size and seg.min() < 0):
        raise InputValidationError(f"{name}['segments'] must be a 2-D array of non-negative integer ids.")
    cats = {int(k): v for k, v in dict(d["categories"]).items()}
    crowd = {int(k): int(bool(v)) for k, v in dict(d.get("iscrowd", {}) or {}).items()} if crowd_ok else {}
    present = set(np.unique(seg).tolist()) - {0}
    missing = present - set(cats)
    if missing:
        raise InputValidationError(f"{name}: segment ids {sorted(missing)[:5]} have no category.")
    return seg.astype(np.uint64), cats, crowd


def panoptic_quality(
    y_true: Sequence[Mapping[str, Any]],
    y_pred: Sequence[Mapping[str, Any]],
    *,
    things: Optional[Sequence[Any]] = None,
) -> PanopticReport:
    """Panoptic quality over images; see the module documentation. ``things``: the countable classes, to also
    report PQ for things and stuff separately."""
    t, p = list(y_true), list(y_pred)
    if len(t) != len(p) or not t:
        raise InputValidationError("y_true and y_pred must list the same, non-zero number of images.")
    stat: dict[Any, list[float]] = {}  # class -> [iou, tp, fp, fn]

    def s(c: Any) -> list[float]:
        return stat.setdefault(c, [0.0, 0.0, 0.0, 0.0])

    for i, (g, d) in enumerate(zip(t, p)):
        gseg, gcat, gcrowd = _image(g, f"y_true[{i}]", True)
        pseg, pcat, _ = _image(d, f"y_pred[{i}]", False)
        if gseg.shape != pseg.shape:
            raise InputValidationError(f"Image {i}: true and predicted maps differ in shape.")
        gl, gc = np.unique(gseg, return_counts=True)
        g_area = {int(a): int(b) for a, b in zip(gl, gc) if a != 0}
        pl, pc = np.unique(pseg, return_counts=True)
        p_area = {int(a): int(b) for a, b in zip(pl, pc) if a != 0}
        gt_segms = {k: c for k, c in gcat.items() if k in g_area}
        pred_segms = {k: c for k, c in pcat.items() if k in p_area}
        for k, c in gcat.items():  # a true segment listed but absent from the map has no pixels: a miss
            if k not in g_area and k != 0 and not gcrowd.get(k, 0):
                s(c)[3] += 1
        for c in pcat.values():
            s(c)
        joint, cnt = np.unique(gseg * _OFFSET + pseg, return_counts=True)
        inter = {(int(j // _OFFSET), int(j % _OFFSET)): int(n) for j, n in zip(joint, cnt)}
        gt_matched: set[int] = set()
        pred_matched: set[int] = set()
        for (gl_, pl_), n in inter.items():
            if gl_ not in gt_segms or pl_ not in pred_segms or gcrowd.get(gl_, 0) == 1:
                continue
            if gt_segms[gl_] != pred_segms[pl_]:
                continue
            union = p_area[pl_] + g_area[gl_] - n - inter.get((0, pl_), 0)
            iou = n / union
            if iou > 0.5:
                st = s(gt_segms[gl_])
                st[1] += 1
                st[0] += iou
                gt_matched.add(gl_)
                pred_matched.add(pl_)
        crowd_by_cat: dict[Any, int] = {}
        for gl_, c in gt_segms.items():
            if gl_ in gt_matched:
                continue
            if gcrowd.get(gl_, 0) == 1:
                crowd_by_cat[c] = gl_
                continue
            s(c)[3] += 1
        for pl_, c in pred_segms.items():
            if pl_ in pred_matched:
                continue
            n = inter.get((0, pl_), 0)
            if c in crowd_by_cat:
                n += inter.get((crowd_by_cat[c], pl_), 0)
            if n / p_area[pl_] > 0.5:
                continue
            s(c)[2] += 1
    thing_set = {x for x in things} if things is not None else None

    def average(select: Optional[bool]) -> dict[str, float]:
        pq = sq = rq = 0.0
        n = 0
        for c, (iou, tp, fp, fn) in stat.items():
            if select is not None and thing_set is not None and (c in thing_set) != select:
                continue
            if tp + fp + fn == 0:
                continue
            n += 1
            pq += iou / (tp + 0.5 * fp + 0.5 * fn)
            sq += iou / tp if tp else 0.0
            rq += tp / (tp + 0.5 * fp + 0.5 * fn)
        return {
            "pq": pq / n if n else float("nan"),
            "sq": sq / n if n else float("nan"),
            "rq": rq / n if n else float("nan"),
            "n": float(n),
        }

    per_class = {}
    for c in sorted(stat, key=str):
        iou, tp, fp, fn = stat[c]
        den = tp + 0.5 * fp + 0.5 * fn
        per_class[c] = {
            "pq": iou / den if den else 0.0,
            "sq": iou / tp if tp else 0.0,
            "rq": tp / den if den else 0.0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    return PanopticReport(
        overall=average(None),
        things=average(True) if thing_set is not None else None,
        stuff=average(False) if thing_set is not None else None,
        per_class=per_class,
        n_images=len(t),
    )
