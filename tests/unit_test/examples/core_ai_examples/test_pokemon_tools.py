import asyncio
from unittest.mock import patch

import httpx
import pytest

from core_ai_examples.components.tools.dominate_pokemon.dominate_pokemon_property import (
    DominatePokemonProperty,
)
from core_ai_examples.components.tools.dominate_pokemon.dominate_pokemon_tool import (
    DominatePokemonTool,
)
from core_ai_examples.components.tools.get_evolution.get_evolution_property import (
    GetEvolutionProperty,
)
from core_ai_examples.components.tools.get_evolution.get_evolution_tool import (
    GetEvolutionTool,
)
from core_ai_examples.components.tools.random_movements.random_movements_property import (
    RandomMovementsProperty,
)
from core_ai_examples.components.tools.random_movements.random_movements_tool import (
    RandomMovementsTool,
)
from core_ai_examples.config.settings import get_settings
from core_ai_examples.utils.config_loader import load_node_registry

pytestmark = pytest.mark.unit


def test_async_live_tools_use_http_and_close_clients() -> None:
    paths = []

    async def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if "pokemon-species" in request.url.path:
            data = {"evolution_chain": {"url": str(request.url.join("/chain"))}}
        elif request.url.path == "/chain":
            data = {"chain": {"species": {"name": "eevee"}, "evolves_to": []}}
        else:
            data = {"moves": [{"move": {"name": "tackle"}}]}
        return httpx.Response(200, json=data)

    async def run() -> None:
        for tool, expected in [
            (GetEvolutionTool(live=True), ["eevee"]),
            (RandomMovementsTool(live=True), ["tackle"]),
        ]:
            client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            with patch.object(httpx, "AsyncClient", return_value=client) as factory:
                assert await tool.ainvoke({"pokemon_name": "Eevee"}) == expected
                factory.assert_called_once_with(timeout=10)
            assert client.is_closed

    asyncio.run(run())
    assert paths == ["/api/v2/pokemon-species/eevee", "/chain", "/api/v2/pokemon/eevee"]


@pytest.mark.parametrize(
    "tool", [GetEvolutionTool(live=True), RandomMovementsTool(live=True)]
)
def test_async_live_timeout_closes_client(tool) -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("deadline", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(timeout))
    with (
        patch.object(httpx, "AsyncClient", return_value=client),
        pytest.raises(RuntimeError, match="lookup failed"),
    ):
        asyncio.run(tool.ainvoke({"pokemon_name": "Eevee"}))
    assert client.is_closed


TOOLS = [GetEvolutionTool(), RandomMovementsTool(), DominatePokemonTool()]
PROPERTIES = [GetEvolutionProperty, RandomMovementsProperty, DominatePokemonProperty]


@pytest.mark.parametrize(("tool", "prop"), list(zip(TOOLS, PROPERTIES, strict=True)))
def test_each_tool_takes_its_name_description_and_schema_from_its_property(
    tool: object, prop: type
) -> None:
    assert prop.args_schema.__module__.startswith("core_ai_examples.schemas.basetools.")
    assert (tool.name, tool.description, tool.args_schema, tool.return_direct) == (  # type: ignore[attr-defined]
        prop.name,
        prop.description,
        prop.args_schema,
        prop.return_direct,
    )


def test_the_shipped_registry_names_exactly_the_local_tools() -> None:
    registry = load_node_registry(get_settings().config_nodes_file_path)

    assert set(registry["OAKTOOLS_NODE"]["metadata"]["tools"]) == {
        t.name for t in TOOLS
    }
