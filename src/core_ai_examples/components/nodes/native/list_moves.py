from core_ai_examples.schemas.stategraph.pokedex import MovesOutput, SpeciesLookup


def list_moves(state: SpeciesLookup) -> MovesOutput:
    entry = state["entry"]
    return {"moves": list(entry.moves) if entry else []}
