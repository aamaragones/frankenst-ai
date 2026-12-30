from langgraph.types import Send

from core_ai_examples.schemas.stategraph.team_scout import Inspection, TeamInput
from frankstate.entity.statehandler import StateEvaluator


class DispatchTeam(StateEvaluator):
    worker: str
    empty: str

    def evaluate(self, state: TeamInput) -> list[Send] | str:
        if not state["team"]:
            return self.empty
        return [
            Send(self.worker, Inspection(slot=i, species=name))
            for i, name in enumerate(state["team"])
        ]
