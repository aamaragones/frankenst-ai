import asyncio

import pytest
from langgraph.graph import StateGraph
from pydantic import ValidationError

from core_ai_examples.config.graph_layout import team_scout_graph as scout
from core_ai_examples.schemas.payloads.inspection import Inspection
from core_ai_examples.schemas.stategraph.team_scout import (
    ScoutOutput,
    ScoutState,
    TeamInput,
)
from frankstate import WorkflowBuilder

pytestmark = pytest.mark.unit


@pytest.fixture
def graph():
    return WorkflowBuilder(
        layout=scout.TeamScoutLayout,
        workflow=StateGraph(
            ScoutState, input_schema=TeamInput, output_schema=ScoutOutput
        ),
    ).compile()


@pytest.mark.parametrize(
    "team",
    [[], ["Eevee"], ["Pikachu", "Unknown", "Pikachu", "Bulbasaur", "Eevee", "Raichu"]],
)
@pytest.mark.parametrize("limit", [1, 2, 6])
def test_slots_match_sequential_inspection(graph, team, limit):
    expected = [
        scout.InspectMember().enhance(Inspection(slot=i, species=name))["members"][0]
        for i, name in enumerate(team)
    ]

    async def run():
        return [
            step
            async for step in graph.astream(
                {"team": team}, config={"max_concurrency": limit}, stream_mode="updates"
            )
        ]

    *workers, final = asyncio.run(run())
    assert sorted(step["inspect"]["members"][0]["slot"] for step in workers) == list(
        range(len(team))
    )
    assert final == {"report": {"report": expected}}
    if len(team) == 6:
        assert expected[1]["issue"] == "unknown_species"
        assert expected[0]["species"] == expected[2]["species"] == "Pikachu"


def test_dispatch_validates_all_payloads_before_scheduling(monkeypatch):
    seen = []

    def observe(member: Inspection):
        seen.append(member)
        return {}

    monkeypatch.setattr(scout.InspectMember, "enhance", staticmethod(observe))
    graph = WorkflowBuilder(
        layout=scout.TeamScoutLayout,
        workflow=StateGraph(
            ScoutState, input_schema=TeamInput, output_schema=ScoutOutput
        ),
    ).compile()
    with pytest.raises(ValidationError):
        asyncio.run(graph.ainvoke({"team": ["Eevee", None]}))
    assert not seen


def test_concurrency_and_payloads(monkeypatch):
    original = scout.InspectMember().enhance
    team = ["Pikachu", "Eevee", "Pikachu", "Missing", "Raichu", "Ivysaur"]

    async def run():
        active = 0
        peak = 0
        seen = []
        ready = asyncio.Event()
        release = asyncio.Event()

        async def observe(member: Inspection):
            nonlocal active, peak
            seen.append(member.model_dump())
            active += 1
            peak = max(active, peak)
            if active == 2:
                ready.set()
            try:
                await release.wait()
                return original(member)
            finally:
                active -= 1

        monkeypatch.setattr(scout.InspectMember, "enhance", staticmethod(observe))
        graph = WorkflowBuilder(
            layout=scout.TeamScoutLayout,
            workflow=StateGraph(
                ScoutState, input_schema=TeamInput, output_schema=ScoutOutput
            ),
        ).compile()
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            task = group.create_task(
                graph.ainvoke({"team": team}, config={"max_concurrency": 2})
            )
            await ready.wait()
            assert len(seen) == 2
            release.set()
        assert peak == 2
        assert sorted(seen, key=lambda item: item["slot"]) == [
            {"slot": i, "species": name} for i, name in enumerate(team)
        ]
        assert [item["species"] for item in task.result()["report"]] == team

    asyncio.run(run())
