from core_ai_examples.schemas.stategraph.gym_team_planner import (
    PlannerState,
    PlanOutput,
)
from frankstate.entity.statehandler import StateEnhancer


class SelectTeam(StateEnhancer):
    limit: int

    def enhance(self, state: PlannerState) -> PlanOutput:
        ranked = sorted(
            (-score["points"], score["slot"], score)
            for score in state["scores"]
            if score["points"] is not None
        )
        return {"plan": [score for _, _, score in ranked[: self.limit]]}
