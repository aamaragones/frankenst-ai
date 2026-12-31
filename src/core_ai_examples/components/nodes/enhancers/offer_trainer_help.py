from core_ai_examples.schemas.stategraph.oak_router import TrainerRequest
from frankstate.entity.statehandler import StateEnhancer


class OfferTrainerHelp(StateEnhancer):
    def enhance(self, state: TrainerRequest) -> dict[str, str]:
        return {
            "guidance": f"Ask about either evolutions or moves for {state['query']}."
        }
