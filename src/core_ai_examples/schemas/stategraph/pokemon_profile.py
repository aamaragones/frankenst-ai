from typing import TypedDict

from core_ai_examples.schemas.stategraph.pokedex import PokedexState


class ProfileOutput(TypedDict):
    profile: str


class ProfileState(PokedexState, ProfileOutput):
    types: list[str]
    evolution: str
