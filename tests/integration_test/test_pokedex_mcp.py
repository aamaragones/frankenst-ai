import asyncio
from contextlib import nullcontext
from urllib.parse import urlsplit

import pytest

pytest.importorskip("fastmcp", reason="needs the mcp group")
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.utilities.tests import run_server_async
from langchain.mcp import MCPAdapter

from core_ai_examples.services.mcp.server_pokedex import mcp


@pytest.mark.mcp
@pytest.mark.parametrize("fail", [False, True])
def test_pokedex_http_shutdown(fail: bool) -> None:
    async def run() -> None:
        expected = (
            pytest.raises(RuntimeError, match="client stopped")
            if fail
            else nullcontext()
        )
        with expected:
            async with run_server_async(mcp, transport="http") as url:
                address = urlsplit(url)
                assert address.path == "/mcp"
                async with MCPAdapter(StreamableHttpTransport(url)) as adapter:
                    tools = {tool.name: tool for tool in await adapter.list_tools()}
                    assert set(tools) == {"get_evolution", "score_matchup"}
                    reply = await tools["score_matchup"].ainvoke(
                        {"species": "Missing", "gym": "Grass"}
                    )
                    assert reply[0]["text"] == "unknown_species"
                    if fail:
                        raise RuntimeError("client stopped")
                    evolution = await tools["get_evolution"].ainvoke(
                        {"pokemon_name": "Charmander"}
                    )
                    assert "Charmeleon" in str(evolution)
        with pytest.raises(ConnectionRefusedError):
            await asyncio.open_connection(address.hostname, address.port)

    asyncio.run(asyncio.wait_for(run(), timeout=30))
