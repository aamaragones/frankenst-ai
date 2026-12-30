from core_ai_examples.schemas.payloads.inspection import Inspection
from core_ai_examples.utils.gym import Gym


class Matchup(Inspection, frozen=True):
    gym: Gym
