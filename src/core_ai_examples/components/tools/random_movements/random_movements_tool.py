import logging
from typing import Any

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, SkipValidation

from core_ai_examples.utils.pokedex import find_species, normalize_name

from .random_movements import RandomMovements
from .random_movements_property import RandomMovementsProperty


class RandomMovementsTool(BaseTool):
    live: bool = False
    name: str = ""
    description: str = ""
    args_schema: type[BaseModel] | None = None
    return_direct: bool = False

    config: SkipValidation[RandomMovementsProperty] = RandomMovementsProperty()
    logger: SkipValidation[logging.Logger] = logging.getLogger(__name__)

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        self.name = self.config.name
        self.description = self.config.description
        self.args_schema = self.config.args_schema
        self.return_direct = self.config.return_direct

    async def _arun(self, pokemon_name: str) -> list[str]:
        if self.live:
            return await RandomMovements.arun(pokemon_name)
        return self._run(pokemon_name)

    def _run(
        self, pokemon_name: str, run_manager: CallbackManagerForToolRun | None = None
    ) -> list[str]:
        """Run the tool logic"""
        self.logger.info(f"Args: {pokemon_name}")

        if self.live:
            return RandomMovements.run(pokemon_name=pokemon_name)
        entry = find_species(normalize_name(pokemon_name))
        return list(entry.moves) if entry else []
