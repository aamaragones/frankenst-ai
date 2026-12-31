"""Reuse the phase 1 lookup and localize its result."""

from typing import Any

from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph

from core_ai_examples.components.nodes.enhancers.localize_evolution import (
    LocalizeEvolution,
)
from core_ai_examples.config.graph_layout.pokedex_lookup_graph import (
    PokedexLookupLayout,
)
from core_ai_examples.config.settings import get_settings
from core_ai_examples.schemas.stategraph.pokedex import (
    PokedexInput,
    PokedexOutput,
    PokedexState,
)
from core_ai_examples.utils.config_loader import load_node_registry
from frankstate import WorkflowBuilder
from frankstate.entity.edge import SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import NativeNode, SimpleNode


class BilingualPokedexLayout(GraphLayout):
    """Keep the caller's language in the parent graph."""

    LOOKUP: Runnable[PokedexInput, PokedexOutput]
    CONFIG_NODES: dict[str, dict[str, Any]]

    def build_runtime(self) -> dict[str, Any]:
        return {
            "CONFIG_NODES": load_node_registry(get_settings().config_nodes_file_path),
            "LOOKUP": WorkflowBuilder(
                layout=PokedexLookupLayout,
                workflow=StateGraph(
                    PokedexState, input_schema=PokedexInput, output_schema=PokedexOutput
                ),
            ).compile(),
        }

    def layout(self) -> None:
        lookup = self.CONFIG_NODES["BILINGUAL_LOOKUP"]
        localize = self.CONFIG_NODES["BILINGUAL_LOCALIZE"]
        self.lookup = NativeNode(
            lookup["name"], self.LOOKUP, metadata=lookup["metadata"]
        )
        self.localize = SimpleNode(
            LocalizeEvolution(), localize["name"], metadata=localize["metadata"]
        )
        self.start = SimpleEdge(START, self.lookup.name)
        self.translate = SimpleEdge(self.lookup.name, self.localize.name)
        self.end = SimpleEdge(self.localize.name, END)
