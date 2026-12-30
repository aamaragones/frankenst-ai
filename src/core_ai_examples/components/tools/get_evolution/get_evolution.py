import httpx

from core_ai_examples.config.settings import get_settings

REQUEST_TIMEOUT_SECONDS = 10


class GetEvolution:
    @staticmethod
    def _url(pokemon_name: str) -> str:
        return (
            f"{get_settings().pokeapi.base_url}/pokemon-species/{pokemon_name.lower()}"
        )

    @classmethod
    async def arun(cls, pokemon_name: str) -> list[str]:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            try:
                species = await client.get(cls._url(pokemon_name))
                url = cls._chain_url(species, pokemon_name)
                return cls._evolutions(await client.get(url))
            except httpx.HTTPError as exc:
                raise RuntimeError("Pokemon evolution lookup failed") from exc

    @classmethod
    def run(cls, pokemon_name: str) -> list[str]:
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            try:
                species = client.get(cls._url(pokemon_name))
                url = cls._chain_url(species, pokemon_name)
                return cls._evolutions(client.get(url))
            except httpx.HTTPError as exc:
                raise RuntimeError("Pokemon evolution lookup failed") from exc

    @staticmethod
    def _chain_url(species_response: httpx.Response, pokemon_name: str) -> str:
        if species_response.status_code != 200:
            raise ValueError(f"Error: {pokemon_name} is not a valid pokemon")

        try:
            species_data = species_response.json()
        except ValueError as exc:
            raise RuntimeError("Pokemon species response is not valid JSON") from exc

        url = httpx.URL(species_data["evolution_chain"]["url"])
        if (url.scheme, url.host, url.port) != (
            "https",
            species_response.url.host,
            species_response.url.port,
        ):
            raise ValueError("Unexpected evolution chain origin")
        return str(url)

    @staticmethod
    def _evolutions(evolution_response: httpx.Response) -> list[str]:
        evolution_response.raise_for_status()
        try:
            evolution_data = evolution_response.json()
        except ValueError as exc:
            raise RuntimeError("Pokemon evolution response is not valid JSON") from exc

        # Step 4: Traverse the evolution chain and get the names of evolutions
        evolutions = []
        current_evolution = evolution_data["chain"]

        while current_evolution:
            evolutions.append(current_evolution["species"]["name"])
            if len(current_evolution["evolves_to"]) > 0:
                current_evolution = current_evolution["evolves_to"][0]
            else:
                break

        return evolutions
