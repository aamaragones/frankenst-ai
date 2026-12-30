import asyncio

import pytest
from langgraph.graph import StateGraph
from pydantic import ValidationError

from core_ai_examples.config.graph_layout.gym_team_planner_graph import (
    GymTeamPlannerLayout,
    ScoreMatchup,
)
from core_ai_examples.schemas.stategraph.gym_team_planner import (
    GymRequest,
    PlannerState,
    PlanOutput,
)
from core_ai_examples.utils.gym import matchup_points
from core_ai_examples.utils.pokedex import find_species, normalize_name
from frankstate import WorkflowBuilder

pytestmark = pytest.mark.unit
TEAM = ["Eevee", "Missing", "Charizard", "Charmander", "Charizard", "Pikachu"]


def build():
    return WorkflowBuilder(
        layout=GymTeamPlannerLayout,
        workflow=StateGraph(
            PlannerState, input_schema=GymRequest, output_schema=PlanOutput
        ),
    ).compile()


def sequential(team, gym):
    rows = []
    for slot, name in enumerate(team):
        if entry := find_species(normalize_name(name)):
            rows.append(
                {
                    "slot": slot,
                    "species": entry.name,
                    "points": matchup_points(list(entry.types), gym),
                }
            )
    return sorted(rows, key=lambda row: -row["points"])[:3]


@pytest.mark.parametrize(
    "team", [[], ["Missing"], [" eevee ", "Missing", "Pikachu"], TEAM]
)
@pytest.mark.parametrize("limit", [1, 2, 6])
@pytest.mark.parametrize("gym", ["Fire", "Water", "Grass"])
def test_parallel_matches_sequential(team, limit, gym):
    async def run():
        return [
            step
            async for step in build().astream(
                {"team": team, "gym": gym},
                config={"max_concurrency": limit},
                stream_mode="updates",
            )
        ]

    *updates, final = asyncio.run(run())
    assert sorted(step["score"]["scores"][0]["slot"] for step in updates) == list(
        range(len(team))
    )
    assert final == {"select": {"plan": sequential(team, gym)}}


def test_reverse_completion(monkeypatch):
    original = ScoreMatchup.enhance

    async def run():
        gates = [asyncio.Event() for _ in TEAM]
        gates[-1].set()
        completed = []

        async def reverse(self, state):
            await gates[state.slot].wait()
            result = original(self, state)
            completed.append(state.slot)
            if state.slot:
                gates[state.slot - 1].set()
            return result

        monkeypatch.setattr(ScoreMatchup, "enhance", reverse)
        async with asyncio.timeout(5):
            result = await build().ainvoke(
                {"team": TEAM, "gym": "Grass"}, config={"max_concurrency": len(TEAM)}
            )
        assert completed == list(reversed(range(len(TEAM))))
        assert [(row["slot"], row["points"]) for row in result["plan"]] == [
            (2, 2),
            (4, 2),
            (3, 1),
        ]

    asyncio.run(run())


@pytest.mark.parametrize(
    "request_data",
    [
        {"team": TEAM},
        {"team": [], "gym": "Ice"},
        {"team": ["Eevee", None], "gym": "Water"},
    ],
)
def test_invalid_request_never_scores(monkeypatch, request_data):
    calls = []

    def observe(self, state):
        calls.append(state)
        return {}

    monkeypatch.setattr(ScoreMatchup, "enhance", observe)
    with pytest.raises(ValidationError):
        asyncio.run(build().ainvoke(request_data))
    assert calls == []
