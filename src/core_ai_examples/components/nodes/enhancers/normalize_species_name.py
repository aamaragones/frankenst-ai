from core_ai_examples.schemas.stategraph.pokedex import NormalizedQuery, PokedexInput
from core_ai_examples.utils.pokedex import normalize_name
from frankstate.entity.statehandler import StateEnhancer


class NormalizeSpeciesName(StateEnhancer):
    def enhance(self, state: PokedexInput) -> NormalizedQuery:
        return {"normalized": normalize_name(state["query"])}
