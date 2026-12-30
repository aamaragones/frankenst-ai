from core_ai_examples.schemas.basetools.pokemon import GetEvolutionInput


class GetEvolutionProperty:
    name: str = "get_evolution"
    description: str = "This is a tool to obtain the evolutions of a pokemon."
    args_schema = GetEvolutionInput
    return_direct: bool = True
