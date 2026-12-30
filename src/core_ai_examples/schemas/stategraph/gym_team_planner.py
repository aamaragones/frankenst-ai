import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel

from core_ai_examples.schemas.stategraph.team_scout import TeamInput
from core_ai_examples.utils.gym import Gym


class GymRequest(BaseModel):
    team: list[str]
    gym: Gym


class Score(TypedDict):
    slot: int
    species: str
    points: int | None


class PlanOutput(TypedDict):
    plan: list[Score]


class PlannerState(TeamInput, PlanOutput):
    gym: Gym
    scores: Annotated[list[Score], operator.add]
