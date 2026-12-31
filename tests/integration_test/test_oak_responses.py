import asyncio
import json

import httpx
import pytest
from langgraph.graph import StateGraph
from openai import APITimeoutError, AsyncOpenAI

from core_ai_examples.config.graph_layout.oak_router_graph import (
    OakRouterLayout,
    served_evolution,
)
from core_ai_examples.config.settings import get_settings
from core_ai_examples.schemas.stategraph.oak_router import OakRouterState
from core_ai_examples.services.responses.pokedex import create_app
from frankstate import WorkflowBuilder


def test_local_asgi_factory_rejects_bad_requests_and_serves_sse():
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()),
            base_url="http://test.invalid",
        ) as client:
            data = {
                "model": get_settings().responses.target,
                "input": [{"role": "user", "content": "Charmander"}],
            }
            assert (await client.post("/v1/responses", json={})).status_code == 400
            malformed = await client.post("/v1/responses", content=b'{"input":"\xff"}')
            assert malformed.status_code == 400
            assert malformed.json() == {"error": "Expected one user message"}
            assert (
                await client.post(
                    "/v1/responses", json={**data, "model": data["model"] + "-unknown"}
                )
            ).status_code == 404
            result = await client.post("/v1/responses", json={**data, "stream": True})
            assert result.headers["content-type"].startswith("text/event-stream")
            events = [
                json.loads(line[6:])
                for line in result.text.splitlines()
                if line.startswith("data: ")
            ]
            assert [event["sequence_number"] for event in events] == list(
                range(len(events))
            )
            assert events[-1]["type"] == "response.completed"
            assert (
                "".join(event["delta"] for event in events[:-1])
                == "Charmander evolves into Charmeleon."
            )

    asyncio.run(run())


@pytest.mark.parametrize(
    ("outcome", "error"),
    [
        ("timeout", APITimeoutError),
        ("failed", RuntimeError),
        ("incomplete", RuntimeError),
        ("empty", ValueError),
        ("completed", None),
    ],
)
def test_served_branch(outcome, error):
    calls = []

    def respond(request):
        calls.append((request.method, request.url.path, json.loads(request.content)))
        if outcome == "timeout":
            raise httpx.ReadTimeout("deadline", request=request)
        output = [{"type": "reasoning", "id": "rs_test", "summary": []}]
        if outcome != "empty":
            output.append(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "served answer"}],
                }
            )
        return httpx.Response(
            200,
            json={
                "status": "completed" if outcome == "empty" else outcome,
                "output": output,
            },
        )

    async def run():
        async with AsyncOpenAI(
            base_url="http://test.invalid/v1",
            api_key="unused",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ) as client:
            with served_evolution(client):
                builder = WorkflowBuilder(
                    layout=OakRouterLayout, workflow=StateGraph(OakRouterState)
                )
            graph = builder.compile()
            assert OakRouterLayout().build_runtime()["CLIENT"] is None
            assert set(dict(graph.get_subgraphs())) == {builder.layout.moves.name}
            for question in ("moves", "help"):
                await graph.ainvoke({"question": question, "query": "Charmander"})
            assert not calls
            sample = {"query": "Charmander", "question": "evolve"}
            if error:
                with pytest.raises(error):
                    await graph.ainvoke(sample)
            else:
                assert await graph.ainvoke(sample) == {
                    **sample,
                    "answer": "served answer",
                }
        assert client.is_closed()

    asyncio.run(run())
    assert calls == [
        (
            "POST",
            "/v1/responses",
            {
                "model": get_settings().responses.target,
                "input": [{"role": "user", "content": "Charmander"}],
            },
        )
    ]
