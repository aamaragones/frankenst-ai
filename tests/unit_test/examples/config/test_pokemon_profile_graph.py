import asyncio

import pytest
from langgraph.graph import StateGraph

from core_ai_examples.config.graph_layout import pokemon_profile_graph as profile
from core_ai_examples.schemas.stategraph.pokedex import PokedexInput
from core_ai_examples.schemas.stategraph.pokemon_profile import (
    ProfileOutput,
    ProfileState,
)
from frankstate import WorkflowBuilder

pytestmark = pytest.mark.unit


def test_profile_waits_for_evolution(monkeypatch):
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()
        original = profile.DescribeEvolution().enhance
        assembled = []

        async def hold(state):
            started.set()
            await release.wait()
            return original(state)

        assemble = profile.AssembleProfile().enhance

        def capture(state):
            assembled.append(state)
            return assemble(state)

        monkeypatch.setattr(profile.DescribeEvolution, "enhance", staticmethod(hold))
        monkeypatch.setattr(profile.AssembleProfile, "enhance", staticmethod(capture))
        graph = WorkflowBuilder(
            layout=profile.PokemonProfileLayout,
            workflow=StateGraph(
                ProfileState, input_schema=PokedexInput, output_schema=ProfileOutput
            ),
        ).compile()
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            result = group.create_task(graph.ainvoke({"query": " Bulbasaur "}))
            await started.wait()
            assert not assembled
            release.set()
        (state,) = assembled
        assert state["types"] == ["Grass", "Poison"]
        assert state["evolution"] == "Evolves into Ivysaur"
        assert result.result() == {
            "profile": "Bulbasaur · Grass / Poison · Evolves into Ivysaur"
        }

    asyncio.run(run())


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Eevee", "Eevee · Normal · Evolves into Vaporeon, Jolteon, Flareon"),
        ("Raichu", "Raichu · Electric · Final stage"),
        ("Missing", "missing · Unknown type · Unknown species"),
    ],
)
def test_profile_stream(query, expected):
    graph = WorkflowBuilder(
        layout=profile.PokemonProfileLayout,
        workflow=StateGraph(
            ProfileState, input_schema=PokedexInput, output_schema=ProfileOutput
        ),
    ).compile()

    async def run():
        return [
            step
            async for step in graph.astream({"query": query}, stream_mode="updates")
        ]

    steps = asyncio.run(run())
    assert [step for step in steps if "assemble" in step] == [
        {"assemble": {"profile": expected}}
    ]
    assert steps[-1] == {"assemble": {"profile": expected}}
