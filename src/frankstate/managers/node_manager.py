"""NodeManager: stores graph nodes and exposes them in StateGraph format."""

import logging
from collections.abc import Iterable
from typing import Any

from frankstate.entity.node import BaseNode, CommandNode


class NodeManager:
    """Store graph node definitions and expose them in `StateGraph` format.

    During configuration the manager resolves each node to the callable or
    runnable consumed by `StateGraph.add_node()`.

    Node names are treated as a LangGraph contract invariant: registration keeps
    insertion order and rejects duplicate names before delegating to LangGraph.
    """

    logger: logging.Logger = logging.getLogger(__name__)

    def __init__(self) -> None:
        self.nodes: dict[str, BaseNode] = {}
        self.logger.info("NodeManager initialized")

    def _get_node_kwargs(self, node: BaseNode) -> dict[str, Any]:
        """Return keyword arguments forwarded verbatim to `StateGraph.add_node()`.

        Wrapper `kwargs` (for example `metadata`, `retry_policy` or `timeout`)
        pass through unchanged. For `CommandNode`, `destinations` is sourced from
        the commander. Explicit labels must cover exactly the local targets.
        """
        kwargs = node._validated_options()

        if isinstance(node, CommandNode):
            targets = node.destinations
            visual = kwargs.setdefault("destinations", targets)
            if (
                not isinstance(visual, tuple | dict)
                or any(not isinstance(key, str) for key in visual)
                or set(visual) != set(targets)
                or isinstance(visual, dict)
                and any(
                    not isinstance(label, str) or not label.strip()
                    for label in visual.values()
                )
            ):
                raise ValueError(
                    f"Node '{node.name}' destinations must match commander targets {targets}"
                )

        return kwargs

    def add_nodes(
        self,
        nodes: BaseNode | Iterable[BaseNode],
    ) -> None:
        """Add one or more supported node instances to the internal registry."""
        for node in [nodes] if isinstance(nodes, BaseNode) else list(nodes):
            if not isinstance(node, BaseNode):
                raise TypeError(f"Unexpected node type: {type(node)}")
            if node.name in self.nodes:
                raise ValueError(f"Node name '{node.name}' is already registered")
            self.nodes[node.name] = node

    def add_references(self, nodes: Iterable[BaseNode]) -> None:
        """Register sequence members, reusing only the same declaration."""
        for node in nodes:
            if not isinstance(node, BaseNode):
                raise TypeError(f"Unexpected node type: {type(node)}")
            if self.nodes.get(node.name) is not node:
                self.add_nodes(node)

    def get_nodes(self) -> tuple[BaseNode, ...]:
        """Retrieve all registered nodes preserving insertion order."""
        return tuple(self.nodes.values())

    def configs_nodes(self) -> tuple[tuple[tuple[str, Any], dict[str, Any]], ...]:
        """Retrieve deterministic `((name, callable), kwargs)` pairs for `add_node()`.

        The first tuple mirrors the positional part of `StateGraph.add_node()`.
        The kwargs dictionary mirrors keyword arguments forwarded to LangGraph,
        including `frankstate`-managed `metadata` and `destinations`.

        The returned callable may be synchronous or asynchronous. LangGraph
        accepts both forms for node execution.
        """
        return tuple(
            (
                (name, node.action),
                self._get_node_kwargs(node),
            )
            for name, node in self.nodes.items()
        )

    def remove_node(self, node: str | BaseNode) -> None:
        """Remove a registered node by its runtime name.

        The removal contract is name-based, not object-identity-based. Callers
        may pass either the node instance or the registered node name.
        """
        node_name = node if isinstance(node, str) else node.name

        if node_name in self.nodes:
            self.nodes.pop(node_name)
        else:
            raise ValueError(f"Node name '{node_name}' is not registered")
