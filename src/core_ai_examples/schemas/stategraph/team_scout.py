import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, NonNegativeInt


class TeamInput(TypedDict):
    team: list[str]


class Inspection(BaseModel, frozen=True):
    slot: NonNegativeInt
    species: str


class MemberReport(TypedDict):
    slot: int
    species: str
    types: list[str]
    issue: Literal["unknown_species"] | None


class ScoutOutput(TypedDict):
    report: list[MemberReport]


class ScoutState(TeamInput, ScoutOutput):
    members: Annotated[list[MemberReport], operator.add]
