from typing import Any

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class RetrievedContext(TypedDict):
    """Local and Azure retrievers share this multimodal payload."""

    texts: str | list[str]
    images: list[dict[str, Any]]


class RAGPromptInput(BaseModel):
    """Required state channels for grading and generation."""

    question: str = Field(min_length=1)
    context: RetrievedContext


class RAGState(MessagesState):
    """State schema for the adaptive RAG layouts.

    LangGraph merges the partial updates returned by the project enhancers into
    this schema. The fields below are the keys expected by the retriever,
    grader, rewrite and generation nodes.

    Attributes:
        question: Original or rewritten user question.
        context: Retrieved text and optional image blocks for multimodal content.
        generation: Final answer returned by the generation node.
        iterations: Number of retrieve-grade-rewrite loops executed.

    Ownership notes:
        - retriever nodes populate `question` and `context`
        - rewrite nodes update `question` and increment `iterations`
        - generation nodes populate `generation` and append a final AI message
    """

    question: str
    context: RetrievedContext
    generation: str
    iterations: int
