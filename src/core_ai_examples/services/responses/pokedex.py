"""Local, unauthenticated Responses subset for the Oak Router lesson."""

import json
import time
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

from langchain_core.runnables import Runnable
from langgraph.graph import StateGraph
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from core_ai_examples.config.graph_layout.pokedex_lookup_graph import (
    PokedexLookupLayout,
)
from core_ai_examples.config.settings import get_settings
from core_ai_examples.schemas.responses.lookup_request import LookupRequest
from core_ai_examples.schemas.stategraph.pokedex import (
    PokedexInput,
    PokedexOutput,
    PokedexState,
)
from core_ai_examples.utils.evolution_answer import evolution_answer
from frankstate import WorkflowBuilder


def create_app() -> Starlette:
    """Compile the local lookup once per ASGI worker."""
    graph = WorkflowBuilder(
        layout=PokedexLookupLayout,
        workflow=StateGraph(
            PokedexState, input_schema=PokedexInput, output_schema=PokedexOutput
        ),
    ).compile()
    return LookupEndpoint(graph, get_settings().responses.target).app


class LookupEndpoint:
    """Serve one species per request; capture bodies only for the offline lesson."""

    def __init__(
        self,
        lookup: Runnable[PokedexInput, PokedexOutput],
        target: str,
        *,
        capture: bool = False,
    ):
        self.lookup = lookup
        self.target = target
        self.capture = capture
        self.requests: list[dict[str, Any]] = []
        self.responses: list[dict[str, Any]] = []
        self.app = Starlette(
            routes=[Route("/v1/responses", self.respond, methods=["POST"])]
        )

    async def respond(self, request: Request) -> Response:
        """Return JSON or a bounded sequence of server-sent events."""
        try:
            body = await request.json()
            data = LookupRequest.model_validate(body)
        except (ValidationError, json.JSONDecodeError, UnicodeDecodeError):
            return JSONResponse({"error": "Expected one user message"}, status_code=400)
        if data.model != self.target:
            return JSONResponse({"error": "Unknown target"}, status_code=404)
        result = await self.lookup.ainvoke({"query": data.input[0].content})
        text = evolution_answer(**result, language="en")
        response = {
            "id": f"resp_{uuid4().hex}",
            "object": "response",
            "created_at": int(time.time()),
            "model": data.model,
            "status": "completed",
            "error": None,
            "output": [
                {
                    "type": "message",
                    "id": f"msg_{uuid4().hex}",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": text, "annotations": []}
                    ],
                }
            ],
        }
        if self.capture:
            self.requests.append(body)
            self.responses.append(response)
        if data.stream:
            return StreamingResponse(
                self._events(response), media_type="text/event-stream"
            )
        return JSONResponse(response)

    @staticmethod
    async def _events(response: dict[str, Any]) -> AsyncIterator[str]:
        message = response["output"][0]
        text = message["content"][0]["text"]
        for sequence, start in enumerate(range(0, len(text), 12)):
            event = {
                "type": "response.output_text.delta",
                "sequence_number": sequence,
                "item_id": message["id"],
                "output_index": 0,
                "content_index": 0,
                "delta": text[start : start + 12],
                "logprobs": [],
            }
            yield f"event: response.output_text.delta\ndata: {json.dumps(event)}\n\n"
        done = {
            "type": "response.completed",
            "sequence_number": (len(text) + 11) // 12,
            "response": response,
        }
        yield f"event: response.completed\ndata: {json.dumps(done)}\n\n"
