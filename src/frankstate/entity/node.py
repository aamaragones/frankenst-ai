"""Node wrapper definitions consumed by GraphLayout and NodeManager."""

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from langchain_core.runnables import Runnable
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode

from frankstate.entity.statehandler import StateCommander, StateEnhancer

_VALID_ADD_NODE_KWARGS = frozenset(
    name
    for name, parameter in inspect.signature(StateGraph.add_node).parameters.items()
    if name not in {"self", "node", "action"}
    and parameter.kind
    in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
)


class BaseNode(ABC):
    """Base named node definition consumed by GraphLayout and NodeManager.

    Extra keyword arguments are collected into `kwargs` and forwarded verbatim to
    `StateGraph.add_node()` (for example `metadata`, `retry_policy`, `cache_policy`,
    `timeout`, `defer` or `destinations`). Accepting them as `**kwargs` keeps call
    sites flush with LangGraph's own `add_node()` surface instead of nesting a
    dictionary argument.

    Unknown options and overrides of `node` or `action` raise `TypeError`
    when the node is declared.
    """

    def __init__(self, name: str, **kwargs: Any):
        self.name = name
        self.kwargs: dict[str, Any] = kwargs
        self._validated_options()

    @property
    @abstractmethod
    def action(self) -> Callable[..., Any] | Runnable[Any, Any]:
        """Return the original action for StateGraph.add_node()."""

    def _validated_options(self) -> dict[str, Any]:
        options = dict(self.kwargs)
        if unsupported := options.keys() - _VALID_ADD_NODE_KWARGS:
            raise TypeError(
                f"{type(self).__name__} received unsupported add_node option(s) "
                f"{sorted(unsupported)}. Supported options: {sorted(_VALID_ADD_NODE_KWARGS)}."
            )
        return options


class NativeNode(BaseNode):
    """Register a native action unchanged, including compiled subgraphs."""

    def __init__(
        self, name: str, action: Callable[..., Any] | Runnable[Any, Any], **kwargs: Any
    ) -> None:
        super().__init__(name, **kwargs)
        self._action = action

    @property
    def action(self) -> Callable[..., Any] | Runnable[Any, Any]:
        """Return the supplied action unchanged."""
        return self._action


class SimpleNode(BaseNode):
    """Node wrapper for a StateEnhancer callable.

    Extra keyword arguments are passed through to `StateGraph.add_node()` by the
    workflow builder.
    """

    def __init__(
        self,
        enhancer: StateEnhancer,
        name: str,
        **kwargs: Any,
    ):
        super().__init__(name, **kwargs)
        self.enhancer = enhancer

    @property
    def action(self) -> Callable[..., Any]:
        """Expose the enhancer's bound method to LangGraph."""
        return self.enhancer.enhance


class CommandNode(BaseNode):
    """Node wrapper for a StateCommander callable returning Command.

    The declared destinations describe the diagram. The commander determines
    the actual route at execution time through `Command.goto`.
    """

    def __init__(
        self,
        commander: StateCommander,
        name: str,
        **kwargs: Any,
    ):
        routes = commander.destinations
        parent = commander.parent_destinations
        for field, mapping in (
            ("destinations", routes),
            ("parent_destinations", parent),
        ):
            if not isinstance(mapping, dict) or any(
                not isinstance(item, str) or not item.strip()
                for pair in mapping.items()
                for item in pair
            ):
                raise ValueError(
                    f"CommandNode '{name}' requires {field} to be a dict "
                    "of non-blank route keys and node names"
                )
        if not routes and not parent:
            raise ValueError(
                f"CommandNode '{name}' requires non-empty destinations or parent_destinations"
            )
        super().__init__(name, **kwargs)
        self.commander = commander
        self._targets = tuple(dict.fromkeys(routes.values()))

    @property
    def action(self) -> Callable[..., Any]:
        """Expose the commander's bound method to LangGraph."""
        return self.commander.command

    @property
    def destinations(self) -> tuple[str, ...]:
        """Return local diagram targets; () suppresses inferred parent edges."""
        return self._targets


class ToolGraphNode(BaseNode):
    """Node wrapper for a native LangGraph `ToolNode`.

    The wrapped `tool_node` is the action added to the graph, so its own
    `tags` and `name` are preserved by LangGraph. The wrapper exists only to
    give the tool node the same `kwargs` pass-through surface as the other
    node wrappers, allowing `add_node` options such as `metadata`,
    `retry_policy` or `timeout` to travel with the tool node from GraphLayout.
    """

    def __init__(
        self,
        tool_node: ToolNode,
        name: str | None = None,
        **kwargs: Any,
    ):
        if tool_node is None:
            raise ValueError("ToolGraphNode requires a non-null 'tool_node'.")
        node_name = name or tool_node.name
        super().__init__("tools" if node_name is None else node_name, **kwargs)
        self.tool_node = tool_node

    @property
    def action(self) -> ToolNode:
        """Return the original tool node with its configuration intact."""
        return self.tool_node
