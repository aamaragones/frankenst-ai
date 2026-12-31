from core_ai_examples.schemas.stategraph.team_scout import ScoutOutput, ScoutState
from frankstate.entity.statehandler import StateEnhancer


class ReportTeam(StateEnhancer):
    def enhance(self, state: ScoutState) -> ScoutOutput:
        return {"report": sorted(state["members"], key=lambda member: member["slot"])}
