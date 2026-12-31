"""Local species data shared by the Pokémon lessons."""

from dataclasses import dataclass
from functools import cache

from pydantic import TypeAdapter

from core_ai_examples.utils.common import resolve_package_resource
from core_ai_examples.utils.config_loader import read_yaml


@dataclass(frozen=True)
class Species:
    """A small selection of moves and base stats; None means unrecorded."""

    number: int
    name: str
    types: tuple[str, ...]
    evolutions: tuple[str, ...]
    moves: tuple[str, ...]
    attack: int
    speed: int | None


@cache
def load_species() -> tuple[Species, ...]:
    """Validate the bundled catalog once, on first use."""
    catalog = resolve_package_resource(
        "core_ai_examples.utils", "assets", "pokedex.yaml"
    )
    return TypeAdapter(tuple[Species, ...]).validate_python(
        read_yaml(catalog)["species"]
    )


def normalize_name(name: str) -> str:
    return name.strip().casefold()


def find_species(key: str) -> Species | None:
    """Look up a normalized species name in the local catalog."""
    return next(
        (entry for entry in load_species() if entry.name.casefold() == key), None
    )
