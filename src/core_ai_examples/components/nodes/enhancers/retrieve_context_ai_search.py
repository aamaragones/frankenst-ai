import asyncio
from typing import Any

from azure.core.exceptions import (
    HttpResponseError,
    ServiceRequestError,
    ServiceResponseError,
)

from core_ai_examples.components.retrievers.ai_search_multivector_retriever.ai_search_multivector_retriever import (
    AISearchMultiVectorRetriever,
)
from core_ai_examples.schemas.stategraph.ragstategraph import RAGState
from frankstate.entity.statehandler import StateEnhancer


def is_transient_search_error(error: Exception) -> bool:
    """Limit graph retries to transport failures and transient HTTP responses."""
    return isinstance(
        error,
        (ServiceRequestError, ServiceResponseError, TimeoutError, ConnectionError),
    ) or (
        isinstance(error, HttpResponseError)
        and error.status_code in {408, 429, 500, 502, 503, 504}
    )


class RetrieveContextAISearch(StateEnhancer):
    """Retrieve context from Azure AI Search using the current question.

    The layout composes the retriever and passes it as `retriever=`; the class
    annotation below declares that keyword. This keeps node execution focused on
    state transforms instead of infrastructure setup.

    Reads:
        - `messages` on the first retrieval pass
        - `question` and `iterations` on subsequent passes

    Returns:
        - `context`: retrieved multimodal context from AI Search
        - `question`: the question that should be used by downstream nodes
    """

    retriever: AISearchMultiVectorRetriever

    async def enhance(self, state: RAGState) -> dict[str, Any]:
        if state.get("iterations", 0) > 0:
            question = state["question"]
        else:
            question = state["messages"][-1].text

        retrieved_docs_context = await asyncio.to_thread(
            self.retriever.get_context, question
        )

        return {"context": retrieved_docs_context, "question": question}
