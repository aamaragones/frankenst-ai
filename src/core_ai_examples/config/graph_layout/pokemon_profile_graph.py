"""Join two branches of different lengths before publishing a profile."""

from typing import Any

from langgraph.graph import END, START

from core_ai_examples.components.nodes.enhancers.assemble_profile import AssembleProfile
from core_ai_examples.components.nodes.enhancers.describe_evolution import (
    DescribeEvolution,
)
from core_ai_examples.components.nodes.enhancers.format_evolutions import (
    FormatEvolutions,
)
from core_ai_examples.components.nodes.enhancers.list_species_types import (
    ListSpeciesTypes,
)
from core_ai_examples.components.nodes.enhancers.lookup_species import LookupSpecies
from core_ai_examples.components.nodes.enhancers.normalize_species_name import (
    NormalizeSpeciesName,
)
from core_ai_examples.config.settings import get_settings
from core_ai_examples.utils.config_loader import load_node_registry
from frankstate.entity.edge import SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode


class PokemonProfileLayout(GraphLayout):
    """Share one lookup, then wait for both type and evolution information."""

    CONFIG_NODES: dict[str, dict[str, Any]]

    def build_runtime(self) -> dict[str, Any]:
        return {
            "CONFIG_NODES": load_node_registry(get_settings().config_nodes_file_path)
        }

    def layout(self) -> None:
        normalize = self.CONFIG_NODES["POKEDEX_NORMALIZE"]
        lookup = self.CONFIG_NODES["POKEDEX_LOOKUP"]
        types = self.CONFIG_NODES["PROFILE_TYPES"]
        options = self.CONFIG_NODES["POKEDEX_FORMAT"]
        evolution = self.CONFIG_NODES["PROFILE_EVOLUTION"]
        assemble = self.CONFIG_NODES["PROFILE_ASSEMBLE"]

        self.normalize = SimpleNode(
            NormalizeSpeciesName(), normalize["name"], metadata=normalize["metadata"]
        )
        self.lookup = SimpleNode(
            LookupSpecies(), lookup["name"], metadata=lookup["metadata"]
        )
        self.types = SimpleNode(
            ListSpeciesTypes(), types["name"], metadata=types["metadata"]
        )
        self.options = SimpleNode(
            FormatEvolutions(), options["name"], metadata=options["metadata"]
        )
        self.evolution = SimpleNode(
            DescribeEvolution(), evolution["name"], metadata=evolution["metadata"]
        )
        self.assemble = SimpleNode(
            AssembleProfile(), assemble["name"], metadata=assemble["metadata"]
        )

        self.start = SimpleEdge(START, self.normalize.name)
        self.resolve = SimpleEdge(self.normalize.name, self.lookup.name)
        self.read_types = SimpleEdge(self.lookup.name, self.types.name)
        self.read_options = SimpleEdge(self.lookup.name, self.options.name)
        self.describe = SimpleEdge(self.options.name, self.evolution.name)
        self.join = SimpleEdge(
            [self.types.name, self.evolution.name], self.assemble.name
        )
        self.end = SimpleEdge(self.assemble.name, END)
