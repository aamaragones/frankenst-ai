import asyncio
from pathlib import Path

import pytest
from langgraph.graph import StateGraph

from core_ai_examples.config.graph_layout.pokedex_lookup_graph import (
    PokedexLookupLayout,
)
from core_ai_examples.config.graph_layout.pokedex_moves_graph import (
    PokedexMovesLayout,
)
from core_ai_examples.schemas.stategraph.pokedex import (
    MovesOutput,
    MovesState,
    PokedexInput,
    PokedexOutput,
    PokedexState,
)
from core_ai_examples.utils.pokedex import find_species, load_species, normalize_name
from frankstate import WorkflowBuilder

pytestmark = pytest.mark.unit


@pytest.fixture
def graph():
    return WorkflowBuilder(
        layout=PokedexLookupLayout,
        workflow=StateGraph(
            PokedexState, input_schema=PokedexInput, output_schema=PokedexOutput
        ),
    ).compile()


def test_internal_channels_are_visible_only_in_updates(
    graph, monkeypatch, tmp_path: Path
):
    monkeypatch.chdir(tmp_path)
    request = {"query": "  cHaRmAnDeR  "}

    async def updates():
        return [step async for step in graph.astream(request, stream_mode="updates")]

    first, second, last = asyncio.run(updates())
    assert first == {"normalize": {"normalized": "charmander"}}
    assert second["lookup"]["entry"].number == 4
    expected = {"found": True, "name": "Charmander", "evolutions": ["Charmeleon"]}
    assert last == {"format": expected}
    assert asyncio.run(graph.ainvoke(request)) == expected


@pytest.mark.parametrize(
    ("query", "found", "name", "evolutions"),
    [
        ("EEVEE", True, "Eevee", ["Vaporeon", "Jolteon", "Flareon"]),
        ("Charizard", True, "Charizard", []),
        ("Flareon", True, "Flareon", []),
        (" MissingNo ", False, "missingno", []),
        ("  ", False, "", []),
    ],
)
def test_public_result(graph, query, found, name, evolutions):
    result = asyncio.run(graph.ainvoke({"query": query}))
    assert result == {"found": found, "name": name, "evolutions": evolutions}


def test_moves_graph_reuses_lookup_updates_with_a_different_output(graph):
    moves_graph = WorkflowBuilder(
        layout=PokedexMovesLayout,
        workflow=StateGraph(
            MovesState, input_schema=PokedexInput, output_schema=MovesOutput
        ),
    ).compile()
    request = {"query": "  cHaRmAnDeR "}

    async def updates(compiled):
        return [step async for step in compiled.astream(request, stream_mode="updates")]

    evolution_steps = asyncio.run(updates(graph))
    move_steps = asyncio.run(updates(moves_graph))
    assert move_steps[:2] == evolution_steps[:2]
    assert asyncio.run(moves_graph.ainvoke(request)) == {"moves": ["Scratch", "Ember"]}


def test_catalog_is_consistent():
    species = load_species()
    assert len({entry.number for entry in species}) == len(species)
    for entry in species:
        assert find_species(normalize_name(entry.name)) is entry
        assert entry.moves
        for evolution in entry.evolutions:
            assert find_species(normalize_name(evolution)) is not None
