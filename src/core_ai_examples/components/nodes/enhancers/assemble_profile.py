from core_ai_examples.schemas.stategraph.pokemon_profile import (
    ProfileOutput,
    ProfileState,
)
from frankstate.entity.statehandler import StateEnhancer


class AssembleProfile(StateEnhancer):
    def enhance(self, state: ProfileState) -> ProfileOutput:
        types = " / ".join(state["types"]) or "Unknown type"
        return {"profile": f"{state['name']} · {types} · {state['evolution']}"}
