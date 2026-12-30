from core_ai_examples.schemas.stategraph.team_scout import Inspection, MemberReport
from core_ai_examples.utils.pokedex import find_species, normalize_name
from frankstate.entity.statehandler import StateEnhancer


class InspectMember(StateEnhancer):
    def enhance(self, member: Inspection) -> dict[str, list[MemberReport]]:
        entry = find_species(normalize_name(member.species))
        return {
            "members": [
                {
                    "slot": member.slot,
                    "species": entry.name if entry else member.species,
                    "types": list(entry.types) if entry else [],
                    "issue": None if entry else "unknown_species",
                }
            ]
        }
