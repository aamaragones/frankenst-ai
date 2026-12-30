from core_ai_examples.schemas.basetools.pokemon import RandomMovementsInput


class RandomMovementsProperty:
    name: str = "random_movements"
    description: str = "This is a tool to obtain random movements of a pokemon."
    args_schema = RandomMovementsInput
    return_direct: bool = True
