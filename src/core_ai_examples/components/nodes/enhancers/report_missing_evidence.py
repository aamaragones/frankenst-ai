from typing import Any

from langchain_core.messages import AIMessage

from core_ai_examples.schemas.stategraph.ragstategraph import RAGState
from frankstate.entity.statehandler import StateEnhancer


class ReportMissingEvidence(StateEnhancer):
    def enhance(self, state: RAGState) -> dict[str, Any]:
        """Finish either retrieval loop without asking a model to guess."""
        answer = "No relevant evidence found."
        return {"generation": answer, "messages": [AIMessage(content=answer)]}
