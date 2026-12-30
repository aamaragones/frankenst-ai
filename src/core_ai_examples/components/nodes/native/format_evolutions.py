from core_ai_examples.schemas.stategraph.pokedex import PokedexOutput, SpeciesLookup


def format_evolutions(state: SpeciesLookup) -> PokedexOutput:
    entry = state["entry"]
    if entry is None:
        return {"found": False, "name": state["normalized"], "evolutions": []}
    return {"found": True, "name": entry.name, "evolutions": list(entry.evolutions)}
