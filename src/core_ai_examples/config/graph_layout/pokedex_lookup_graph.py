"""A linear lookup with separate input and output schemas."""

from typing import Any

from langgraph.graph import END, START

from core_ai_examples.components.nodes.enhancers.format_evolutions import (
    FormatEvolutions,
)
from core_ai_examples.components.nodes.enhancers.lookup_species import LookupSpecies
from core_ai_examples.components.nodes.enhancers.normalize_species_name import (
    NormalizeSpeciesName,
)
from core_ai_examples.config.settings import get_settings
from core_ai_examples.utils.config_loader import load_node_registry
from frankstate.entity.edge import SequenceEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode


# NOTE: Other layouts can register this compiled graph as a NativeNode when they need the full lookup.
class PokedexLookupLayout(GraphLayout):
    """Resolve a species and expose only its name and next evolutions."""

    CONFIG_NODES: dict[str, dict[str, Any]]

    def build_runtime(self) -> dict[str, Any]:
        return {
            "CONFIG_NODES": load_node_registry(get_settings().config_nodes_file_path)
        }

    def layout(self) -> None:
        nodes = self.CONFIG_NODES

        # NOTE: Both graphs reuse these handlers. Only the final projection changes.
        normalize_node = SimpleNode(
            NormalizeSpeciesName(),
            nodes["POKEDEX_NORMALIZE"]["name"],
            metadata=nodes["POKEDEX_NORMALIZE"]["metadata"],
        )
        lookup_node = SimpleNode(
            LookupSpecies(),
            nodes["POKEDEX_LOOKUP"]["name"],
            metadata=nodes["POKEDEX_LOOKUP"]["metadata"],
        )
        format_node = SimpleNode(
            FormatEvolutions(),
            nodes["POKEDEX_FORMAT"]["name"],
            metadata=nodes["POKEDEX_FORMAT"]["metadata"],
        )

        # NOTE: SequenceEdge connects adjacent nodes. The layout supplies both boundaries.
        self.start = SimpleEdge(START, normalize_node.name)
        self.steps = SequenceEdge([normalize_node, lookup_node, format_node])
        self.end = SimpleEdge(format_node.name, END)
