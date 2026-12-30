"""Simplified type advantages for the local gym exercise."""

from typing import Literal

type Gym = Literal["Water", "Grass", "Fire"]

ADVANTAGES: dict[Gym, set[str]] = {
    "Water": {"Grass", "Electric"},
    "Grass": {"Fire", "Flying", "Poison"},
    "Fire": {"Water", "Ground", "Rock"},
}


def matchup_points(types: list[str], gym: Gym) -> int:
    """Award one point for each distinct advantageous attacking type."""
    return len(ADVANTAGES[gym].intersection(types))
