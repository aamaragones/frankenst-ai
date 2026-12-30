import logging
from typing import Any

from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import ConfigurableField, Runnable, RunnableLambda

from core_ai_examples.utils.rag.parent_documents import MultiVectorRetriever
from core_ai_examples.utils.rag.processing import parse_context, parse_docs
from frankstate.entity.runnable_builder import RetrieverMixin, RunnableBuilder


class MultimodalRetriever(RetrieverMixin, RunnableBuilder):
    logger: logging.Logger = logging.getLogger(__name__)

    def __init__(self, retriever: BaseRetriever) -> None:
        """Compose a multimodal retrieval runnable from a pre-built retriever."""
        super().__init__(retriever=retriever)

        self.logger.info("MultimodalRetriever initialized")

    def _configure_runnable(self) -> Runnable[Any, Any]:
        """Compose retriever output parsing into the runnable returned by invoke or ainvoke."""
        source: Runnable[str, Any] = self.retriever
        if isinstance(source, MultiVectorRetriever):
            # NOTE: A per-invocation filter keeps concurrent searches independent.
            source = source.configurable_fields(
                search_kwargs=ConfigurableField(id="search_kwargs")
            )
        return source | RunnableLambda(parse_docs) | RunnableLambda(parse_context)
