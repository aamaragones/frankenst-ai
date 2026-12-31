import asyncio

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph
from pydantic import ValidationError

from core_ai_examples.config.graph_layout.league_review_graph import LeagueReviewLayout
from core_ai_examples.schemas.stategraph.gym_team_planner import GymRequest
from core_ai_examples.schemas.stategraph.league_review import LeagueOutput, LeagueState
from frankstate import WorkflowBuilder


@pytest.mark.parametrize(
    ("team", "expected"),
    [
        ([], []),
        (["Missing"], []),
        (
            ["Eevee", "Charizard", "Charizard", "Charmander"],
            ["Charizard", "Charizard", "Charmander"],
        ),
    ],
)
def test_league_boundaries(team: list[str], expected: list[str]) -> None:
    graph = WorkflowBuilder(
        layout=LeagueReviewLayout,
        workflow=StateGraph(
            LeagueState, input_schema=GymRequest, output_schema=LeagueOutput
        ),
    ).compile(checkpointer=InMemorySaver())

    async def run() -> None:
        result = await graph.ainvoke(
            {"team": team, "gym": "Grass"}, {"configurable": {"thread_id": "trainer"}}
        )
        assert result == {"roster": expected}
        snapshot = await graph.aget_state({"configurable": {"thread_id": "trainer"}})
        assert set(snapshot.values) == {"team", "gym", "plan", "roster"}
        assert [row["species"] for row in snapshot.values["plan"]] == expected
        with pytest.raises(ValidationError):
            await graph.ainvoke(
                {"team": team, "gym": "Ice"}, {"configurable": {"thread_id": "other"}}
            )

    asyncio.run(run())
