"""Route to a local or served Pokédex lookup, moves or help at START."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from openai import AsyncOpenAI

from core_ai_examples.components.edges.evaluators.route_trainer_question import (
    RouteTrainerQuestion,
)
from core_ai_examples.components.nodes.enhancers.offer_trainer_help import (
    OfferTrainerHelp,
)
from core_ai_examples.components.nodes.enhancers.request_evolution import (
    RequestEvolution,
)
from core_ai_examples.config.graph_layout.pokedex_lookup_graph import (
    PokedexLookupLayout,
)
from core_ai_examples.config.graph_layout.pokedex_moves_graph import PokedexMovesLayout
from core_ai_examples.config.settings import get_settings
from core_ai_examples.schemas.stategraph.pokedex import (
    MovesOutput,
    MovesState,
    PokedexInput,
    PokedexOutput,
    PokedexState,
)
from core_ai_examples.utils.config_loader import load_node_registry
from frankstate import WorkflowBuilder
from frankstate.entity.edge import ConditionalEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import NativeNode, SimpleNode

_client = ContextVar[AsyncOpenAI | None]("oak_responses_client", default=None)


@contextmanager
def served_evolution(client: AsyncOpenAI) -> Iterator[None]:
    """Bind the caller-owned client during layout assembly in this task."""
    token = _client.set(client)
    try:
        yield
    finally:
        _client.reset(token)


class OakRouterLayout(GraphLayout):
    """Route a trainer question to one compiled lookup or a help response."""

    EVOLUTION: Runnable[PokedexInput, PokedexOutput]
    MOVES: Runnable[PokedexInput, MovesOutput]
    CONFIG_NODES: dict[str, dict[str, Any]]
    CLIENT: AsyncOpenAI | None

    def build_runtime(self) -> dict[str, Any]:
        return {
            "CLIENT": _client.get(),
            "CONFIG_NODES": load_node_registry(get_settings().config_nodes_file_path),
            "EVOLUTION": WorkflowBuilder(
                layout=PokedexLookupLayout,
                workflow=StateGraph(
                    PokedexState, input_schema=PokedexInput, output_schema=PokedexOutput
                ),
            ).compile(),
            "MOVES": WorkflowBuilder(
                layout=PokedexMovesLayout,
                workflow=StateGraph(
                    MovesState, input_schema=PokedexInput, output_schema=MovesOutput
                ),
            ).compile(),
        }

    def layout(self) -> None:
        evolution = self.CONFIG_NODES["OAK_ROUTER_EVOLUTION"]
        moves = self.CONFIG_NODES["OAK_ROUTER_MOVES"]
        help_node = self.CONFIG_NODES["OAK_ROUTER_HELP"]
        self.evolution: NativeNode | SimpleNode
        if self.CLIENT is None:
            self.evolution = NativeNode(
                evolution["name"], self.EVOLUTION, metadata=evolution["metadata"]
            )
        else:
            remote = self.CONFIG_NODES["OAK_ROUTER_RESPONSES"]
            self.evolution = SimpleNode(
                RequestEvolution(
                    client=self.CLIENT, target=get_settings().responses.target
                ),
                remote["name"],
                metadata=remote["metadata"],
            )
        self.moves = NativeNode(moves["name"], self.MOVES, metadata=moves["metadata"])
        self.help = SimpleNode(
            OfferTrainerHelp(), help_node["name"], metadata=help_node["metadata"]
        )
        self.entry = ConditionalEdge(
            source=START,
            evaluator=RouteTrainerQuestion(),
            path_map={
                "evolve": self.evolution.name,
                "moves": self.moves.name,
                "help": self.help.name,
            },
        )
        self.evolution_end = SimpleEdge(self.evolution.name, END)
        self.moves_end = SimpleEdge(self.moves.name, END)
        self.help_end = SimpleEdge(self.help.name, END)
