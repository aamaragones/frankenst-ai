from core_ai_examples.schemas.stategraph.league_review import LeagueOutput, LeagueState
from frankstate.entity.statehandler import StateEnhancer


class PublishRoster(StateEnhancer):
    """Keep the planner's ranking and publish only species names."""

    def enhance(self, state: LeagueState) -> LeagueOutput:
        return {"roster": [row["species"] for row in state["plan"]]}
