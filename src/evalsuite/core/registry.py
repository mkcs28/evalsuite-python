"""Metric registry: programmatic discovery of every metric and its documentation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, TypeVar

__all__ = ["MetricInfo", "list_metrics", "metric_info", "register"]

F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class MetricInfo:
    """Documentation for one metric. ``id`` is ``"<category>.<name>"``, e.g. ``"classification.f1"``."""

    id: str
    name: str
    category: str
    task: str
    definition: str
    formula: str
    range: str
    input_requirements: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    higher_is_better: Optional[bool] = True
    function: Optional[Callable[..., Any]] = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.pop("function", None)
        out["input_requirements"] = list(self.input_requirements)
        out["references"] = list(self.references)
        out["api"] = f"evalsuite.{self.id}"
        return out


_REGISTRY: dict[str, MetricInfo] = {}

# Packages whose import registers metrics. EvalSuite loads lazily, so the catalogue imports them on first use.
_METRIC_PACKAGES = (
    "evalsuite.classification",
    "evalsuite.regression",
    "evalsuite.clinical",
    "evalsuite.calibration",
    "evalsuite.text",
    "evalsuite.llmsys",
    "evalsuite.vision",
)
_loaded = False


def _load_all() -> None:
    global _loaded
    if not _loaded:
        import importlib

        for name in _METRIC_PACKAGES:
            importlib.import_module(name)
        _loaded = True


def registrar(**defaults: Any) -> Callable[..., Callable[[F], F]]:
    """:func:`register` with keyword defaults shared by a module's metrics (category, task, inputs); any of
    them can still be given per metric."""

    def reg(**kwargs: Any) -> Callable[[F], F]:
        return register(**{**defaults, **kwargs})

    return reg


def register(
    *,
    category: str,
    task: str,
    name: str,
    definition: str,
    formula: str,
    range: str,
    input_requirements: tuple[str, ...] = (),
    references: tuple[str, ...] = (),
    higher_is_better: Optional[bool] = True,
) -> Callable[[F], F]:
    """Decorator registering a public metric function under ``<category>.<function name>``."""

    def deco(fn: F) -> F:
        metric_id = f"{category}.{fn.__name__}"
        if metric_id in _REGISTRY:
            raise RuntimeError(f"Metric {metric_id} is registered twice.")
        _REGISTRY[metric_id] = MetricInfo(
            id=metric_id,
            name=name,
            category=category,
            task=task,
            definition=definition,
            formula=formula,
            range=range,
            input_requirements=input_requirements,
            references=references,
            higher_is_better=higher_is_better,
            function=fn,
        )
        return fn

    return deco


_DOCS: Optional[dict[str, dict[str, Any]]] = None


def _docs() -> dict[str, dict[str, Any]]:
    """The metric catalogue (name, definition, formula, range, inputs, references, direction) of every built-in
    metric, kept in ``evalsuite/data/metrics.json`` rather than in the code; read once."""
    global _DOCS
    if _DOCS is None:
        import json
        import os

        with open(
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "metrics.json"), encoding="utf-8"
        ) as fh:
            _DOCS = json.load(fh)
    return _DOCS


def metric(category: str) -> Callable[[F], F]:
    """Register a built-in metric under ``<category>.<function name>``, documented by its entry in the metric
    catalogue (see :func:`_docs`). Third-party code uses :func:`register` with the documentation inline."""

    def deco(fn: F) -> F:
        doc = _docs()[f"{category}.{fn.__name__}"]
        return register(
            category=category,
            task=doc["task"],
            name=doc["name"],
            definition=doc["definition"],
            formula=doc["formula"],
            range=doc["range"],
            input_requirements=tuple(doc.get("input_requirements", ())),
            references=tuple(doc.get("references", ())),
            higher_is_better=doc.get("higher_is_better", True),
        )(fn)

    return deco


def list_metrics(category: Optional[str] = None) -> list[str]:
    """Sorted metric ids, optionally filtered by category (``"classification"``, ``"regression"``)."""
    if category is not None and not isinstance(category, str):
        from .exceptions import InputValidationError

        raise InputValidationError(f"category must be a name such as 'classification'; got {category!r}.")
    _load_all()
    return sorted(k for k, v in _REGISTRY.items() if category is None or v.category == category)


def metric_info(metric_id: str) -> MetricInfo:
    """Documentation for one metric, e.g. ``metric_info("classification.mcc")``."""
    if not isinstance(metric_id, str):
        raise KeyError(f"metric_info needs a metric id string such as 'classification.mcc'; got {metric_id!r}.")
    _load_all()
    try:
        return _REGISTRY[metric_id]
    except KeyError:
        close = [k for k in _REGISTRY if metric_id.split(".")[-1] in k]
        hint = f" Did you mean: {', '.join(close)}?" if close else " Use evalsuite.list_metrics() to see all ids."
        raise KeyError(f"Unknown metric '{metric_id}'.{hint}") from None


_NEEDS = {
    "y_true": "the true labels or values",
    "y_pred": "predicted labels or values",
    "y_prob": "predicted probabilities",
    "y_score": "scores",
    "comparisons": "pairwise outcomes between models",
    "ratings": "ratings from several raters",
}


def explain(metric: str) -> str:
    """A plain-language description of a metric: what it measures, its formula and range, which direction is
    better, what it needs, and where it comes from. ``metric`` is an id (``"classification.mcc"``) or a short
    name (``"mcc"``, ``"brier"``); ambiguous short names list the candidates."""
    _load_all()
    key = str(metric).strip()
    if key in _REGISTRY:
        info = _REGISTRY[key]
    else:
        low = key.lower().replace(" ", "_").replace("-", "_")
        hits = [k for k, v in _REGISTRY.items() if k.split(".")[-1] == low or v.name.lower() == key.lower()]
        if not hits:
            hits = [k for k in _REGISTRY if low in k.split(".")[-1]]
        if len(hits) != 1:
            if hits:
                raise KeyError(f"'{metric}' matches several metrics: {', '.join(sorted(hits)[:12])}.")
            import difflib

            shorts = sorted({k.split(".")[-1] for k in _REGISTRY})
            close = (
                difflib.get_close_matches(low, shorts, n=5, cutoff=0.6)
                or [x for x in shorts if len(x) > 1 and low.startswith(x)][:5]
            )
            hint = f" Did you mean: {', '.join(close)}?" if close else " Use evalsuite.list_metrics() to see all."
            raise KeyError(f"Unknown metric '{metric}'.{hint}")
        info = _REGISTRY[hits[0]]
    direction = {True: "Higher is better.", False: "Lower is better.", None: "Neither direction is better."}[
        info.higher_is_better
    ]
    needs = ", ".join(_NEEDS.get(r, r.replace("_", " ")) for r in info.input_requirements)
    lines = [
        f"{info.name}  (evalsuite.{info.id})",
        "",
        info.definition,
        "",
        f"Formula: {info.formula}",
        f"Range:   {info.range}. {direction}",
        f"Task:    {info.task} ({info.category})",
    ]
    if needs:
        lines.append(f"Needs:   {needs}")
    if info.references:
        lines += ["", "References:"] + [f"  - {r}" for r in info.references]
    return "\n".join(lines)
