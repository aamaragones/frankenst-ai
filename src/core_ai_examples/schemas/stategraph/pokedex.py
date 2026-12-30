"""Input, internal channels and public output for the Pokédex graph."""

from typing import TypedDict

from core_ai_examples.schemas.custom_input.pokedex import Language
from core_ai_examples.utils.pokedex import Species


class PokedexInput(TypedDict):
    query: str


class PokedexOutput(TypedDict):
    found: bool
    name: str
    evolutions: list[str]


class NormalizedQuery(TypedDict):
    normalized: str


class SpeciesLookup(PokedexInput, NormalizedQuery):
    entry: Species | None


class PokedexState(SpeciesLookup, PokedexOutput):
    """Evolution lookup with the shared species channels."""


class MovesOutput(TypedDict):
    moves: list[str]


class MovesState(SpeciesLookup, MovesOutput):
    """Move lookup with the same species channels."""


class BilingualInput(PokedexInput):
    language: Language


class Answer(TypedDict):
    answer: str


class BilingualState(BilingualInput, PokedexOutput, Answer):
    """Keep language available while the lookup runs."""
