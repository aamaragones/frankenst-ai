from typing import Literal

from core_ai_examples.schemas.stategraph.ragstategraph import RAGState
from frankstate.entity.statehandler import StateEvaluator


class GradeRewriteGenerate(StateEvaluator):
    """Choose between answer generation and question rewriting.

    Reads:
        - `question`
        - `context`
        - `iterations`

    Returns:
        - `"generate"` when the retrieved context is relevant
        - `"no_evidence"` after one unsuccessful rewrite
        - `"rewrite"` when the question should be refined before another
            retrieval attempt
    """

    async def evaluate(
        self, state: RAGState
    ) -> Literal["generate", "rewrite", "no_evidence"]:
        runnable = self.runnable
        if runnable is None:
            raise TypeError(
                "GradeRewriteGenerate requires a runnable_builder at initialization time"
            )

        context = state["context"]
        if context.get("texts") or context.get("images"):
            response = await runnable.ainvoke(
                {"context": context, "question": state["question"]}
            )
            if response.binary_score == "yes":
                return "generate"
        return "no_evidence" if state.get("iterations", 0) >= 1 else "rewrite"
