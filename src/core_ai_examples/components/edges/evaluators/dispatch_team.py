from langgraph.types import Send

from core_ai_examples.schemas.payloads.inspection import Inspection
from core_ai_examples.schemas.stategraph.team_scout import TeamInput
from frankstate.entity.statehandler import StateEvaluator


class DispatchTeam(StateEvaluator):
    worker: str
    empty: str

    def evaluate(self, state: TeamInput) -> list[Send] | str:
        return [
            Send(self.worker, Inspection(slot=i, species=name))
            for i, name in enumerate(state["team"])
        ] or self.empty
