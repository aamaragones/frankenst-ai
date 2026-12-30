from pydantic import BaseModel, NonNegativeInt


class Inspection(BaseModel, frozen=True):
    slot: NonNegativeInt
    species: str
