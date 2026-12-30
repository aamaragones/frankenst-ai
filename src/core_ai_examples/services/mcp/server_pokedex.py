"""Read-only local tools for the Simple Oak MCP exercise."""

from typing import cast

from fastmcp import FastMCP

from core_ai_examples.components.nodes.enhancers.inspect_member import InspectMember
from core_ai_examples.components.nodes.enhancers.score_matchup import ScoreMatchup
from core_ai_examples.components.tools.get_evolution.get_evolution_tool import (
    GetEvolutionTool,
)
from core_ai_examples.schemas.payloads.matchup import Matchup
from core_ai_examples.utils.gym import Gym

mcp = FastMCP("Pokédex")


@mcp.tool
async def get_evolution(pokemon_name: str) -> list[str]:
    """List the next evolutions recorded in the local catalog."""
    result = await GetEvolutionTool().ainvoke({"pokemon_name": pokemon_name})
    return cast(list[str], result)


@mcp.tool
def score_matchup(species: str, gym: Gym) -> str:
    """Count type advantages against a gym, reporting unknown species separately."""
    scorer = ScoreMatchup(inspector=InspectMember())
    (score,) = scorer.enhance(Matchup(slot=0, species=species, gym=gym))["scores"]
    if score["points"] is None:
        return "unknown_species"
    return f"{score['species']}: {score['points']}"


if __name__ == "__main__":
    mcp.run(transport="http")
