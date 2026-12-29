from typing import Any

from core_ai_examples.schemas.stategraph.ragstategraph import RAGState
from frankstate.entity.statehandler import StateEnhancer


class RetrieveContextAsyncInvoke(StateEnhancer):
    """Retrieve context from the configured runnable retriever.

    Reads:
        - `messages` on the first retrieval pass
        - `question` and `iterations` on subsequent passes

    Returns:
        - `context`: retrieved multimodal context
        - `question`: the question that should be used by downstream nodes
    """

    async def enhance(self, state: RAGState) -> dict[str, Any]:
        runnable = self.runnable
        if runnable is None:
            raise TypeError(
                "RetrieveContextAsyncInvoke requires a runnable_builder at initialization time"
            )

        question = (
            state["question"]
            if state.get("iterations", 0) > 0
            else state["messages"][-1].content
        )

        retrieved_docs_context = await runnable.ainvoke(question)

        return {"context": retrieved_docs_context, "question": question}
