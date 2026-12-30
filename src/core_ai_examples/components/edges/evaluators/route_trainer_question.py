import re
from typing import Literal

from core_ai_examples.schemas.stategraph.oak_router import TrainerRequest
from frankstate.entity.statehandler import StateEvaluator

type Intent = Literal["evolve", "moves", "help"]


class RouteTrainerQuestion(StateEvaluator):
    def evaluate(self, state: TrainerRequest) -> Intent:
        return self.classify_question(state["question"])

    @staticmethod
    def classify_question(question: str) -> Intent:
        words = set(re.findall(r"\w+", question.casefold()))
        evolution = bool(words & {"evolve", "evolves", "evolution", "evolutions"})
        moves = bool(words & {"move", "moves"})
        if evolution == moves or "help" in words:
            return "help"
        return "evolve" if evolution else "moves"
