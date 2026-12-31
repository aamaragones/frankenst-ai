"""Assemble a native LangGraph workflow from a layout."""

from typing import Any

from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from frankstate.entity.edge import SequenceEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.managers.edge_manager import EdgeManager
from frankstate.managers.node_manager import NodeManager


class WorkflowBuilder[State: Any, Context: Any, Input: Any, Output: Any]:
    """Register a layout on a fresh StateGraph and expose its native compile method.

    Construction builds the layout and mutates the supplied graph in place.
    If registration fails, retry with a new graph. Compiling again reuses the
    registered layout and its runtime dependencies.

    Example:
        ```python
        builder = WorkflowBuilder(layout=ReviewLayout, workflow=StateGraph(ReviewState))
        graph = builder.compile(checkpointer=InMemorySaver())
        ```
    """

    def __init__(
        self,
        layout: type[GraphLayout],
        workflow: StateGraph[State, Context, Input, Output],
    ) -> None:
        """Build the layout and register its nodes and edges immediately."""
        if not isinstance(layout, type) or not issubclass(layout, GraphLayout):
            raise TypeError(
                "WorkflowBuilder expects `layout` to be a GraphLayout subclass"
            )
        self._workflow = workflow
        self.layout = layout()
        node_manager = NodeManager()
        edge_manager = EdgeManager()
        node_manager.add_nodes(self.layout.get_nodes())
        edges = self.layout.get_edges()
        for edge in edges:
            if isinstance(edge, SequenceEdge):
                node_manager.add_references(edge.nodes)
        edge_manager.add_edges(edges)
        actions = node_manager.configs_nodes()
        connections = edge_manager.configs_edges()
        branches = edge_manager.configs_conditional_edges()
        for args, options in actions:
            workflow.add_node(*args, **options)
        for args, options in connections:
            workflow.add_edge(*args, **options)
        for args, options in branches:
            workflow.add_conditional_edges(*args, **options)
        self.compile = workflow.compile

    @property
    def workflow(self) -> StateGraph[State, Context, Input, Output]:
        """Return the mutable graph bound to this builder's compile method."""
        return self._workflow

    @staticmethod
    def to_mermaid(
        compiled: CompiledStateGraph[State, Context, Input, Output],
        *,
        with_metadata: bool = False,
        **kwargs: Any,
    ) -> str:
        """Draw this compilation offline, forwarding kwargs to get_graph()."""
        drawing = compiled.get_graph(**kwargs)
        if not with_metadata:
            for key, node in drawing.nodes.items():
                metadata = node.metadata or {}
                marker = (
                    {"__interrupt": metadata["__interrupt"]}
                    if "__interrupt" in metadata
                    else None
                )
                drawing.nodes[key] = node._replace(metadata=marker)
        return drawing.draw_mermaid()
