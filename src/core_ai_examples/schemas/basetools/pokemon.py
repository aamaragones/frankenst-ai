from pydantic import BaseModel, Field


class DominatePokemonInput(BaseModel):
    """Input for the DominatePokemonTool."""

    place: str = Field(description="Place could be a city, country or continent")


class GetEvolutionInput(BaseModel):
    """Input for the GetEvolutionTool."""

    pokemon_name: str = Field(
        description="The name of the pokemon that want to know the evolutions."
    )


class RandomMovementsInput(BaseModel):
    """Input for the RandomMovementsTool."""

    pokemon_name: str = Field(
        description="The name of the pokemon that want to know random movements."
    )
