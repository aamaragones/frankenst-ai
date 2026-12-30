from langgraph.types import Send

from core_ai_examples.schemas.payloads.matchup import Matchup
from core_ai_examples.schemas.stategraph.gym_team_planner import GymRequest
from frankstate.entity.statehandler import StateEvaluator


class DispatchMatchups(StateEvaluator):
    worker: str
    empty: str

    def evaluate(self, state: GymRequest) -> list[Send] | str:
        return [
            Send(self.worker, Matchup(slot=i, species=name, gym=state.gym))
            for i, name in enumerate(state.team)
        ] or self.empty
