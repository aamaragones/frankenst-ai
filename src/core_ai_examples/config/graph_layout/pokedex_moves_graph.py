"""Look up the moves recorded for a species."""

from typing import Any

from langgraph.graph import END, START

from core_ai_examples.components.nodes.enhancers.lookup_species import LookupSpecies
from core_ai_examples.components.nodes.enhancers.normalize_species_name import (
    NormalizeSpeciesName,
)
from core_ai_examples.components.nodes.native.list_moves import list_moves
from core_ai_examples.config.settings import get_settings
from core_ai_examples.utils.config_loader import load_node_registry
from frankstate.entity.edge import SequenceEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import NativeNode, SimpleNode


class PokedexMovesLayout(GraphLayout):
    """Return recorded moves using the same lookup handlers as the evolution graph."""

    CONFIG_NODES: dict[str, dict[str, Any]]

    def build_runtime(self) -> dict[str, Any]:
        return {
            "CONFIG_NODES": load_node_registry(get_settings().config_nodes_file_path)
        }

    def layout(self) -> None:
        nodes = self.CONFIG_NODES

        # NOTE: The shared handlers need only the query and normalized channels.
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
        moves_node = NativeNode(
            nodes["POKEDEX_MOVES"]["name"],
            list_moves,
            metadata=nodes["POKEDEX_MOVES"]["metadata"],
        )

        self.start = SimpleEdge(START, normalize_node.name)
        self.steps = SequenceEdge([normalize_node, lookup_node, moves_node])
        self.end = SimpleEdge(moves_node.name, END)
