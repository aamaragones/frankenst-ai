from typing import TypedDict

from core_ai_examples.schemas.stategraph.gym_team_planner import PlanOutput
from core_ai_examples.schemas.stategraph.team_scout import TeamInput
from core_ai_examples.utils.gym import Gym


class LeagueOutput(TypedDict):
    roster: list[str]


class LeagueState(TeamInput, PlanOutput, LeagueOutput):
    gym: Gym
