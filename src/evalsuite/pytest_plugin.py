"""pytest plugin (loaded automatically when EvalSuite is installed): the ``assert_metric`` and
``assert_no_regression`` fixtures, and the ``evalsuite`` marker for model-quality tests (select them with
``pytest -m evalsuite``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest


def pytest_configure(config: Any) -> None:
    config.addinivalue_line("markers", "evalsuite: a model-quality test using EvalSuite metrics")


@pytest.fixture
def assert_metric() -> Callable[..., float]:
    """:func:`evalsuite.assert_metric`."""
    from .testing import assert_metric as fn

    return fn


@pytest.fixture
def assert_no_regression() -> Callable[..., None]:
    """:func:`evalsuite.assert_no_regression`."""
    from .testing import assert_no_regression as fn

    return fn
