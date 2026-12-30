from core_ai_examples.components.nodes.enhancers.inspect_member import InspectMember
from core_ai_examples.schemas.payloads.matchup import Matchup
from core_ai_examples.schemas.stategraph.gym_team_planner import Score
from core_ai_examples.utils.gym import matchup_points
from frankstate.entity.statehandler import StateEnhancer


class ScoreMatchup(StateEnhancer):
    inspector: InspectMember

    def enhance(self, state: Matchup) -> dict[str, list[Score]]:
        (member,) = self.inspector.enhance(state)["members"]
        points = None if member["issue"] else matchup_points(member["types"], state.gym)
        return {
            "scores": [
                {"slot": state.slot, "species": member["species"], "points": points}
            ]
        }
