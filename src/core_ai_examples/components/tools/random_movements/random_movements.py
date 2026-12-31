import random

import httpx

from core_ai_examples.config.settings import get_settings

REQUEST_TIMEOUT_SECONDS = 10


class RandomMovements:
    @staticmethod
    def _url(pokemon_name: str) -> str:
        return f"{get_settings().pokeapi.base_url}/pokemon/{pokemon_name.lower()}"

    @classmethod
    async def arun(cls, pokemon_name: str) -> list[str]:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            try:
                return cls._moves(
                    await client.get(cls._url(pokemon_name)), pokemon_name
                )
            except httpx.HTTPError as exc:
                raise RuntimeError("Pokemon moves lookup failed") from exc

    @classmethod
    def run(cls, pokemon_name: str) -> list[str]:
        try:
            response = httpx.get(
                cls._url(pokemon_name), timeout=REQUEST_TIMEOUT_SECONDS
            )
        except httpx.HTTPError as exc:
            raise RuntimeError("Pokemon moves lookup failed") from exc
        return cls._moves(response, pokemon_name)

    @staticmethod
    def _moves(response: httpx.Response, pokemon_name: str) -> list[str]:
        if response.status_code != 200:
            raise ValueError(f"Error: {pokemon_name} is not a valid pokemon")
        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError("Pokemon moves response is not valid JSON") from exc

        moves = [move["move"]["name"] for move in data["moves"]]
        if len(moves) < 4:
            return moves
        return random.sample(moves, 4)
