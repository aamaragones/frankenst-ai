"""In-memory HTTP boundary for the Oak Router lesson."""

from typing import Any, Literal

from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from core_ai_examples.schemas.stategraph.pokedex import PokedexInput, PokedexOutput
from core_ai_examples.utils.evolution_answer import evolution_answer


class UserMessage(BaseModel):
    role: Literal["user"]
    content: str = Field(min_length=1)


class LookupRequest(BaseModel, extra="forbid"):
    model: str
    input: list[UserMessage] = Field(min_length=1, max_length=1)
    stream: Literal[False] = False


class LookupEndpoint:
    def __init__(self, lookup: Runnable[PokedexInput, PokedexOutput], target: str):
        self.lookup = lookup
        self.target = target
        self.requests: list[dict[str, Any]] = []
        self.responses: list[dict[str, Any]] = []
        self.app = Starlette(
            routes=[Route("/v1/responses", self.respond, methods=["POST"])]
        )

    async def respond(self, request: Request) -> JSONResponse:
        body = await request.json()
        self.requests.append(body)
        try:
            data = LookupRequest.model_validate(body)
        except ValidationError:
            return JSONResponse({"error": "Expected one user message"}, status_code=400)
        if data.model != self.target:
            return JSONResponse({"error": "Unknown target"}, status_code=404)
        result = await self.lookup.ainvoke({"query": data.input[0].content})
        text = evolution_answer(**result, language="en")
        response = {
            "id": "resp_lookup",
            "object": "response",
            "created_at": 0,
            "model": data.model,
            "status": "completed",
            "error": None,
            "output": [
                {
                    "type": "message",
                    "id": "msg_lookup",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": text, "annotations": []}
                    ],
                }
            ],
        }
        self.responses.append(response)
        return JSONResponse(response)
