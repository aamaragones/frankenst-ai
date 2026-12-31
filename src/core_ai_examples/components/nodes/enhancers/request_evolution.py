import asyncio

from openai import AsyncOpenAI

from core_ai_examples.schemas.stategraph.oak_router import TrainerRequest
from core_ai_examples.schemas.stategraph.pokedex import Answer
from frankstate.entity.statehandler import StateEnhancer


class RequestEvolution(StateEnhancer):
    client: AsyncOpenAI
    target: str

    async def enhance(self, state: TrainerRequest) -> Answer:
        async with asyncio.timeout(10):
            response = await self.client.responses.create(
                model=self.target,
                input=[{"role": "user", "content": state["query"]}],
            )
        if response.status != "completed":
            raise RuntimeError(f"Responses request ended with status {response.status}")
        text = "".join(
            part.text
            for item in response.output
            if item.type == "message" and item.role == "assistant"
            for part in item.content
            if part.type == "output_text"
        ).strip()
        if not text:
            raise ValueError("Missing assistant text")
        return {"answer": text}
