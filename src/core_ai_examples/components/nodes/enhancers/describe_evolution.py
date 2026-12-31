from core_ai_examples.schemas.stategraph.pokedex import PokedexOutput
from frankstate.entity.statehandler import StateEnhancer


class DescribeEvolution(StateEnhancer):
    def enhance(self, state: PokedexOutput) -> dict[str, str]:
        if not state["found"]:
            return {"evolution": "Unknown species"}
        options = ", ".join(state["evolutions"])
        return {"evolution": f"Evolves into {options}" if options else "Final stage"}
