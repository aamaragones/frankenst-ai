from core_ai_examples.schemas.basetools.pokemon import DominatePokemonInput


class DominatePokemonProperty:
    name: str = "dominate_pokemon"
    description: str = "This is a tool that move trainers to capture and/or dominate all the pokemon of a certain place. Return to a user an url to see the effect of that action."
    args_schema = DominatePokemonInput
    return_direct: bool = True
