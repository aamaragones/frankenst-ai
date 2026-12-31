"""EdgeManager: stores graph edges and exposes them in LangGraph format."""

import logging
from collections.abc import Callable, Hashable, Iterable
from typing import Any

from langchain_core.runnables import Runnable

from frankstate.entity.edge import ConditionalEdge, SequenceEdge, SimpleEdge


class EdgeManager:
    """Store graph edges and expose them in the format expected by LangGraph.

    The manager keeps both static and conditional edges, and provides separate
    deterministic sequences for `StateGraph.add_edge()` and
    `StateGraph.add_conditional_edges()`.

    Edge registration intentionally mirrors the declared layout order and does
    not silently deduplicate repeated entries.
    """

    logger: logging.Logger = logging.getLogger(__name__)

    def __init__(self) -> None:
        self.edges: list[SimpleEdge | ConditionalEdge] = []
        self.logger.info("EdgeManager initialized")

    def add_edges(
        self,
        edges: SimpleEdge
        | ConditionalEdge
        | SequenceEdge
        | Iterable[SimpleEdge | ConditionalEdge | SequenceEdge],
    ) -> None:
        """Add one or more edges to the registry preserving declaration order."""
        if isinstance(edges, SimpleEdge | ConditionalEdge | SequenceEdge):
            edges = (edges,)
        for edge in edges:
            if isinstance(edge, SequenceEdge):
                self.edges.extend(edge.expand())
            elif isinstance(edge, SimpleEdge | ConditionalEdge):
                self.edges.append(edge)
            else:
                raise TypeError(
                    f"Expected SimpleEdge or ConditionalEdge or SequenceEdge, got {type(edge)}"
                )

    def get_edges(
        self,
        filter_type: type[SimpleEdge] | type[ConditionalEdge] | None = None,
    ) -> (
        tuple[SimpleEdge | ConditionalEdge, ...]
        | tuple[SimpleEdge, ...]
        | tuple[ConditionalEdge, ...]
    ):
        """Retrieve registered edges, optionally filtered by exact edge class."""
        if filter_type is None:
            return tuple(self.edges)
        elif isinstance(filter_type, type) and issubclass(
            filter_type, SimpleEdge | ConditionalEdge
        ):
            return tuple(edge for edge in self.edges if type(edge) is filter_type)
        else:
            raise TypeError(
                f"Each edge must be a SimpleEdge or ConditionalEdge, expected {type(filter_type)}"
            )

    def configs_edges(
        self,
    ) -> tuple[tuple[tuple[str | list[str], str], dict[str, Any]], ...]:
        """Return positional endpoints and options for each add_edge call."""
        return tuple(
            ((edge.start_key, edge.end_key), dict(edge.kwargs))
            for edge in self.edges
            if isinstance(edge, SimpleEdge)
        )

    def configs_conditional_edges(
        self,
    ) -> tuple[
        tuple[
            tuple[
                str,
                Callable[..., Any] | Runnable[Any, Any],
                dict[Hashable, str] | list[str] | None,
            ],
            dict[str, Any],
        ],
        ...,
    ]:
        """Return ordered tuples for `StateGraph.add_conditional_edges()`.

        Preserve the original callable or runnable for native dispatch.
        """
        return tuple(
            ((edge.source, edge.path, edge.path_map), dict(edge.kwargs))
            for edge in self.edges
            if isinstance(edge, ConditionalEdge)
        )
