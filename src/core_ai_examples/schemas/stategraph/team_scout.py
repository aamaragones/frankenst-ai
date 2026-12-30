import operator
from typing import Annotated, Literal, TypedDict


class TeamInput(TypedDict):
    team: list[str]


class MemberReport(TypedDict):
    slot: int
    species: str
    types: list[str]
    issue: Literal["unknown_species"] | None


class ScoutOutput(TypedDict):
    report: list[MemberReport]


class ScoutState(TeamInput, ScoutOutput):
    members: Annotated[list[MemberReport], operator.add]
