from core_ai_examples.schemas.stategraph.pokedex import Answer, BilingualState
from core_ai_examples.utils.evolution_answer import evolution_answer
from frankstate.entity.statehandler import StateEnhancer


class LocalizeEvolution(StateEnhancer):
    def enhance(self, state: BilingualState) -> Answer:
        return {
            "answer": evolution_answer(
                state["name"], state["found"], state["evolutions"], state["language"]
            )
        }
