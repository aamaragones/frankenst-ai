from core_ai_examples.schemas.stategraph.pokedex import PokedexOutput, SpeciesLookup
from frankstate.entity.statehandler import StateEnhancer


class FormatEvolutions(StateEnhancer):
    def enhance(self, state: SpeciesLookup) -> PokedexOutput:
        entry = state["entry"]
        if entry is None:
            return {"found": False, "name": state["normalized"], "evolutions": []}
        return {"found": True, "name": entry.name, "evolutions": list(entry.evolutions)}
