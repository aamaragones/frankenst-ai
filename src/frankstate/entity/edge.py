"""Connections declared by a graph layout."""

from collections.abc import Callable, Hashable, Sequence
from itertools import pairwise
from typing import Any

from langchain_core.runnables import Runnable

from frankstate.entity.node import BaseNode
from frankstate.entity.statehandler import StateEvaluator


class SimpleEdge:
    """Connect a node, or wait for all nodes in a list, before running end_key."""

    def __init__(self, start_key: str | list[str], end_key: str, **kwargs: Any) -> None:
        """Store the endpoints and any additional native add_edge options."""
        self.start_key = start_key
        self.end_key = end_key
        self.kwargs = kwargs


class SequenceEdge:
    """Connect adjacent node declarations in a fixed order."""

    def __init__(self, nodes: Sequence[BaseNode]) -> None:
        if not isinstance(nodes, Sequence) or isinstance(nodes, str | bytes):
            raise TypeError("SequenceEdge requires an ordered sequence of nodes")
        self.nodes = tuple(nodes)
        if len(self.nodes) < 2:
            raise ValueError("SequenceEdge requires at least two nodes")
        if not all(isinstance(node, BaseNode) for node in self.nodes):
            raise TypeError("SequenceEdge expects BaseNode instances")
        if len({node.name for node in self.nodes}) != len(self.nodes):
            raise ValueError("SequenceEdge requires distinct node names")

    def expand(self) -> list[SimpleEdge]:
        """Return one static connection for each adjacent pair."""
        return [SimpleEdge(a.name, b.name) for a, b in pairwise(self.nodes)]


class ConditionalEdge:
    """Route using an evaluator, function or runnable and an optional map."""

    def __init__(
        self,
        source: str,
        evaluator: StateEvaluator | Callable[..., Any] | Runnable[Any, Any],
        path_map: dict[Hashable, str] | list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Bind the routing handler and store options for add_conditional_edges."""
        self.evaluator = evaluator
        path = self.path
        if not callable(path) and not isinstance(path, Runnable):
            raise TypeError(
                "ConditionalEdge requires a callable, Runnable or StateEvaluator.evaluate"
            )
        self.source = source
        self.path_map = path_map
        self.kwargs = kwargs

    @property
    def path(self) -> Callable[..., Any] | Runnable[Any, Any]:
        """Preserve the original routing signature for LangGraph."""
        if isinstance(self.evaluator, StateEvaluator):
            return self.evaluator.evaluate
        return self.evaluator
