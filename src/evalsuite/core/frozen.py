"""A read-only mapping that, unlike ``types.MappingProxyType``, can be pickled (and so copied, cached and sent to
worker processes) together with the results that hold it."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any


class FrozenMapping(Mapping[Any, Any]):
    """Read-only view of a dict; compares equal to any mapping with the same items."""

    __slots__ = ("_data",)
    _data: dict[Any, Any]

    def __init__(self, data: Any = ()) -> None:
        object.__setattr__(self, "_data", dict(data))

    def __getitem__(self, key: Any) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __repr__(self) -> str:
        return f"mappingproxy({self._data!r})"

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FrozenMapping is read-only.")

    def __reduce__(self) -> tuple[Any, tuple[dict[Any, Any]]]:
        return (FrozenMapping, (dict(self._data),))

    def copy(self) -> dict[Any, Any]:
        return dict(self._data)

    __hash__ = None  # type: ignore[assignment]  # like dict: mutable contents, so not hashable
