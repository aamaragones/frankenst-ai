from typing import Any

from langchain_core.messages import AIMessage

from core_ai_examples.schemas.stategraph.ragstategraph import RAGState


def report_missing_evidence(state: RAGState) -> dict[str, Any]:
    """Finish either retrieval loop without asking a model to guess."""
    answer = "No relevant evidence found."
    return {"generation": answer, "messages": [AIMessage(content=answer)]}
