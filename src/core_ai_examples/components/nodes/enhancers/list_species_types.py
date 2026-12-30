from core_ai_examples.schemas.stategraph.pokedex import SpeciesLookup
from frankstate.entity.statehandler import StateEnhancer


class ListSpeciesTypes(StateEnhancer):
    def enhance(self, state: SpeciesLookup) -> dict[str, list[str]]:
        entry = state["entry"]
        return {"types": list(entry.types) if entry else []}
