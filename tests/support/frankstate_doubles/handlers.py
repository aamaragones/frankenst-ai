"""Concrete handler signatures exercised by strict mypy and LangGraph."""

from collections import UserDict
from collections.abc import Callable
from typing import NotRequired, TypedDict

from langgraph.types import Command

from frankstate.entity.statehandler import StateEnhancer


class Text(TypedDict):
    text: str


class Normalize(StateEnhancer):
    required_state_keys = ("text",)

    def enhance(self, state: Text) -> Text:
        return {"text": state["text"].strip()}


class MappingUpdate(StateEnhancer):
    """A statically compatible mapping that LangGraph rejects at runtime."""

    def enhance(self, state: dict[str, int]) -> UserDict[str, int]:
        return UserDict(result=state["value"])


class Uppercase(StateEnhancer):
    def enhance(self, state: Text) -> dict[str, str]:
        return {"text": state["text"].upper()}


class Replace(StateEnhancer):
    def enhance(self, state: Text) -> Command[str]:
        return Command(update={"text": "replacement"})


class Keep(StateEnhancer):
    def enhance(self, state: Text) -> None:
        return None


class AsyncNormalize(StateEnhancer):
    async def enhance(self, state: Text) -> Text:
        return {"text": state["text"].strip()}


class AsyncUppercase(StateEnhancer):
    async def enhance(self, state: Text) -> dict[str, str]:
        return {"text": state["text"].upper()}


class AsyncReplace(StateEnhancer):
    async def enhance(self, state: Text) -> Command[str]:
        return Command(update={"text": "replacement"})


class AsyncKeep(StateEnhancer):
    async def enhance(self, state: Text) -> None:
        return None


class Query(TypedDict):
    question: str
    context: NotRequired[str]


class RetrieveContext(StateEnhancer):
    required_state_keys = ("question",)

    def __init__(
        self, *, retriever: Callable[[str], str], strict: bool = False
    ) -> None:
        super().__init__()
        self.retriever = retriever
        self.strict = strict

    def enhance(self, state: Query) -> dict[str, str]:
        result = self.retriever(state["question"])
        if self.strict and not result:
            raise ValueError("No documents found")
        return {"context": result}
