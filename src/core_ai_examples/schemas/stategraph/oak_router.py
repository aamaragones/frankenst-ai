from typing import Literal

from core_ai_examples.schemas.stategraph.pokedex import PokedexInput

type Intent = Literal["evolve", "moves", "help"]


class TrainerRequest(PokedexInput):
    question: str


class OakRouterState(TrainerRequest, total=False):
    found: bool
    name: str
    evolutions: list[str]
    moves: list[str]
    guidance: str
    answer: str
