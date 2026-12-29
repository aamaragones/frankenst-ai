"""Base GraphLayout contract for declaring nodes, edges and runtime."""

import inspect
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from types import UnionType
from typing import Any

from typing_extensions import Format, get_annotations

from frankstate.entity.edge import ConditionalEdge, SequenceEdge, SimpleEdge
from frankstate.entity.node import BaseNode
from frankstate.entity.runnable_builder import RunnableBuilder


class GraphLayout(ABC):
    """Base contract for all `frankstate` graph layouts.

    A layout is responsible for two concerns only:
    - build runtime dependencies without doing work at import time
    - declare concrete runnable builders, nodes and edges on the instance

    Validation and serialization into LangGraph remain delegated to the
    existing managers.
    """

    logger: logging.Logger = logging.getLogger(__name__)

    def __init__(self) -> None:
        self.runtime: dict[str, Any] | None = None
        self._runtime_built: bool = False
        self._layout_built: bool = False

        self.logger.info(f"{self.__class__.__name__} initialized")

    @abstractmethod
    def build_runtime(self) -> dict[str, Any]:
        """Return the runtime values required to declare the layout."""

    @abstractmethod
    def layout(self) -> None:
        """Declare runnable builders, nodes and edges on the layout instance."""

    def _get_declared_runtime_keys(self) -> set[str]:
        """Collect dependency names declared by the layout hierarchy."""
        keys = {
            name
            for cls in type(self).__mro__
            if cls is not GraphLayout and issubclass(cls, GraphLayout)
            for name in get_annotations(cls, format=Format.STRING)
        }
        for name in sorted(keys):
            member = inspect.getattr_static(type(self), name, None)
            if (
                name in {"runtime", "logger", "_layout_built", "_runtime_built"}
                or name in vars(GraphLayout)
                or callable(member)
                or isinstance(member, (classmethod, staticmethod))
                or inspect.isdatadescriptor(member)
            ):
                raise ValueError(f"{type(self).__name__}.{name} is reserved")
        return keys

    def _build_runtime(self) -> None:
        """Build and project runtime attributes once per layout instance."""
        if not self._runtime_built:
            declared_keys = self._get_declared_runtime_keys()
            runtime = self.build_runtime()
            if not isinstance(runtime, dict):
                raise TypeError(
                    f"{self.__class__.__name__}.build_runtime() must return dict[str, Any], got {type(runtime)}"
                )

            if not all(isinstance(key, str) for key in runtime):
                raise TypeError("Runtime keys must be strings")
            runtime_keys = set(runtime.keys())
            missing_annotations = sorted(runtime_keys - declared_keys)
            if missing_annotations:
                raise ValueError(
                    f"{self.__class__.__name__}.build_runtime() returned keys without class annotations: {missing_annotations}"
                )

            missing_runtime_keys = sorted(declared_keys - runtime_keys)
            if missing_runtime_keys:
                raise ValueError(
                    f"{self.__class__.__name__}.build_runtime() must populate all annotated runtime keys: {missing_runtime_keys}"
                )

            for key, value in runtime.items():
                if isinstance(
                    value, (BaseNode, SimpleEdge, ConditionalEdge, SequenceEdge)
                ):
                    raise TypeError(
                        f"{type(self).__name__}.{key} must be declared in layout()"
                    )

            self.runtime = runtime
            for key, value in runtime.items():
                setattr(self, key, value)

            self._runtime_built = True

    @staticmethod
    def _declarations(value: object) -> dict[int, object]:
        """Keep direct declarations alive while comparing their identities."""
        items = value if isinstance(value, (list, tuple)) else (value,)
        return {
            id(item): item
            for item in items
            if isinstance(item, (BaseNode, SimpleEdge, ConditionalEdge, SequenceEdge))
        }

    def _build_layout(self) -> None:
        """Declare layout objects once per layout instance."""
        self._build_runtime()

        if not self._layout_built:
            dependencies = {
                name: (value, self._declarations(value))
                for name, value in (self.runtime or {}).items()
            }
            result = self.layout()
            if result is not None:
                raise TypeError(
                    f"{self.__class__.__name__}.layout() must not return a value"
                )

            for name, (original, existing) in dependencies.items():
                current = vars(self).get(name)
                declarations = self._declarations(current)
                if declarations and (
                    current is not original or declarations.keys() - existing.keys()
                ):
                    raise ValueError(f"layout() overwrote runtime dependency {name!r}")
            self._layout_built = True

    def _filter_attributes(self, expected_type: type | UnionType) -> list[Any]:
        """Discover direct declarations and one level of lists or tuples."""
        self._build_layout()
        runtime = self.runtime or {}
        result: list[Any] = []
        for name, value in vars(self).items():
            if name == "runtime" or name in runtime:
                continue
            if isinstance(value, expected_type):
                result.append(value)
            elif isinstance(value, (list, tuple)):
                result.extend(item for item in value if isinstance(item, expected_type))
        return result

    def get_nodes(self) -> list[BaseNode]:
        """Return concrete nodes preserving the layout declaration order."""
        return self._filter_attributes(BaseNode)

    def get_edges(self) -> Sequence[SimpleEdge | ConditionalEdge | SequenceEdge]:
        """Return concrete edges for the current layout instance."""
        return self._filter_attributes(SimpleEdge | ConditionalEdge | SequenceEdge)

    def get_runnable_builders(self) -> list[RunnableBuilder]:
        """Return runnable builders exposed by the layout.

        Builders are returned in the same declaration order in which the layout
        projected them onto the instance during `build_runtime()`.
        """
        self._build_layout()
        return [v for v in vars(self).values() if isinstance(v, RunnableBuilder)]

    def get_runnable_builder(self, attribute_name: str) -> RunnableBuilder:
        """Return a named runnable builder exposed by the layout.

        Use this helper when the caller wants an explicit builder by attribute
        name instead of relying on declaration order.
        """
        self._build_layout()
        builder = getattr(self, attribute_name, None)
        if not isinstance(builder, RunnableBuilder):
            raise KeyError(
                f"{self.__class__.__name__} does not expose a RunnableBuilder named '{attribute_name}'"
            )
        return builder
