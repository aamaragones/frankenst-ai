from core_ai_examples.schemas.stategraph.pokedex import NormalizedQuery
from core_ai_examples.utils.pokedex import Species, find_species
from frankstate.entity.statehandler import StateEnhancer


class LookupSpecies(StateEnhancer):
    def enhance(self, state: NormalizedQuery) -> dict[str, Species | None]:
        return {"entry": find_species(state["normalized"])}
