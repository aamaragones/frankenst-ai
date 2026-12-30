from core_ai_examples.schemas.stategraph.pokedex import MovesOutput, SpeciesLookup
from frankstate.entity.statehandler import StateEnhancer


class ListMoves(StateEnhancer):
    def enhance(self, state: SpeciesLookup) -> MovesOutput:
        entry = state["entry"]
        return {"moves": list(entry.moves) if entry else []}
