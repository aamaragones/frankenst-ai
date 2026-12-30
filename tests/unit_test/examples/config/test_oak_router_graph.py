import asyncio
from typing import Literal
from unittest.mock import patch

import pytest
from langchain_core.runnables import RunnableLambda, RunnableSequence
from langgraph.graph import END, START, StateGraph

from core_ai_examples.components.edges.evaluators.route_trainer_question import (
    RouteTrainerQuestion,
)
from core_ai_examples.config.graph_layout.oak_router_graph import OakRouterLayout
from core_ai_examples.schemas.stategraph.oak_router import OakRouterState
from frankstate import WorkflowBuilder
from frankstate.entity.edge import ConditionalEdge

pytestmark = pytest.mark.unit


def test_router_uses_registry_names_and_forwards_child_metadata():
    runtime = OakRouterLayout().build_runtime()
    runtime["CONFIG_NODES"]["OAK_ROUTER_EVOLUTION"]["name"] = "NextForms"
    with patch.object(OakRouterLayout, "build_runtime", return_value=runtime):
        graph = WorkflowBuilder(
            layout=OakRouterLayout, workflow=StateGraph(OakRouterState)
        ).compile()
    children = dict(graph.get_subgraphs())
    assert set(children) == {"NextForms", "MoveLookup"}
    for name, child in children.items():
        expected = "pokedex_lookup" if name == "NextForms" else "pokedex_moves"
        metadata = graph.get_graph().nodes[name].metadata
        assert metadata["action_kind"] == "subgraph"
        assert metadata["layout"] == expected
        projection = "format" if name == "NextForms" else "list_moves"
        assert child.get_graph().nodes[projection].metadata["action_kind"] == "callable"
    request = {"query": "Eevee", "question": "How does Eevee evolve?"}
    (update,) = graph.stream(request, stream_mode="updates")
    assert list(update) == ["NextForms"]


@pytest.mark.parametrize(
    "variant", ["direct", "bound", "lambda", "sequence", "boolean", "list"]
)
def test_conditional_entry_matches_native(variant):
    layout = OakRouterLayout()
    layout.get_nodes()
    evaluate = RouteTrainerQuestion().evaluate
    destinations = layout.entry.path_map

    def route_destination(
        state,
    ) -> Literal["EvolutionLookup", "MoveLookup", "TrainerHelp"]:
        return destinations[evaluate(state)]

    calls = []

    async def async_route(state):
        calls.append(state["question"])
        return evaluate(state)

    path = evaluate
    mapping = destinations
    if variant == "direct":
        path, mapping = route_destination, None
    elif variant == "lambda":
        path = RunnableLambda(evaluate, afunc=async_route, name="intent")
    elif variant == "sequence":
        path = RunnableSequence(
            RunnableLambda(lambda state: state["question"]),
            RunnableLambda(RouteTrainerQuestion.classify_question),
            name="read_intent",
        )
    elif variant == "boolean":

        def wants_evolution(state):
            return evaluate(state) == "evolve"

        path, mapping = wants_evolution, {True: "EvolutionLookup", False: "TrainerHelp"}
    elif variant == "list":
        path, mapping = route_destination, list(mapping.values())

    with patch(
        "core_ai_examples.config.graph_layout.oak_router_graph.ConditionalEdge",
        return_value=ConditionalEdge(START, path, mapping),
    ):
        builder = WorkflowBuilder(
            layout=OakRouterLayout, workflow=StateGraph(OakRouterState)
        )
    native = StateGraph(OakRouterState)
    for node in builder.layout.get_nodes():
        native.add_node(node.name, node.action, **node.kwargs)
        native.add_edge(node.name, END)
    native.add_conditional_edges(START, path, mapping)
    graphs = builder.compile(), native.compile()

    async def compare():
        cases = [
            (
                "Eevee",
                "How does Eevee evolve?",
                "EvolutionLookup",
                {
                    "found": True,
                    "name": "Eevee",
                    "evolutions": ["Vaporeon", "Jolteon", "Flareon"],
                },
            ),
            (
                "Missing",
                "Evolution?",
                "EvolutionLookup",
                {"found": False, "name": "missing", "evolutions": []},
            ),
            (
                "Eevee",
                "Where?",
                "TrainerHelp",
                {"guidance": "Ask about either evolutions or moves for Eevee."},
            ),
            (
                "Eevee",
                "Moves and evolution?",
                "TrainerHelp",
                {"guidance": "Ask about either evolutions or moves for Eevee."},
            ),
        ]
        if variant != "boolean":
            cases.append(
                ("Eevee", "MOVES?", "MoveLookup", {"moves": ["Tackle", "Quick Attack"]})
            )
        for query, question, branch, expected in cases:
            request = {"query": query, "question": question}
            for graph in graphs:
                assert await graph.ainvoke(request) == {**request, **expected}
                assert [
                    step async for step in graph.astream(request, stream_mode="updates")
                ] == [{branch: expected}]
        if variant == "lambda":
            assert len(calls) == 4 * len(cases)

    asyncio.run(compare())
