from collections.abc import AsyncIterator, Iterator
from typing import Any, cast

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda

from frankstate.entity.runnable_builder import RetrieverMixin, RunnableBuilder


class SpyRunnable:
    def __init__(self, sync_result: Any = None, async_result: Any = None):
        self.sync_result = sync_result
        self.async_result = async_result if async_result is not None else sync_result
        self.calls: list[tuple[str, Any]] = []
        self.kwargs: list[dict[str, Any]] = []

    def _resolve_result(self, result: Any, payload: Any) -> Any:
        return result(payload) if callable(result) else result

    def invoke(self, payload: Any, **kwargs: Any) -> Any:
        self.calls.append(("invoke", payload))
        self.kwargs.append(kwargs)
        return self._resolve_result(self.sync_result, payload)

    async def ainvoke(self, payload: Any, **kwargs: Any) -> Any:
        self.calls.append(("ainvoke", payload))
        self.kwargs.append(kwargs)
        return self._resolve_result(self.async_result, payload)

    def stream(self, payload: Any, **kwargs: Any) -> Iterator[Any]:
        self.calls.append(("stream", payload))
        self.kwargs.append(kwargs)
        yield from self.sync_result

    async def astream(self, payload: Any, **kwargs: Any) -> AsyncIterator[Any]:
        self.calls.append(("astream", payload))
        self.kwargs.append(kwargs)
        for chunk in self.async_result:
            yield chunk


class EchoRetriever(BaseRetriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [Document(page_content=query)]


class FakeVectorStore:
    def __init__(self, retriever: Any = None):
        self.retriever = retriever if retriever is not None else object()
        self.calls: list[dict[str, Any]] = []

    def as_retriever(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.retriever


class FakeRunnableBuilder(RetrieverMixin, RunnableBuilder):
    def __init__(
        self,
        sync_result: Any = "sync-result",
        async_result: Any = "async-result",
        retriever: Any = None,
        vectordb: Any = None,
    ):
        self.sync_result = sync_result
        self.async_result = async_result
        self.configure_calls = 0
        super().__init__(
            retriever=retriever,
            vectordb=vectordb,
        )

    def _configure_runnable(self) -> Runnable[Any, Any]:
        self.configure_calls += 1
        return cast(
            Runnable[Any, Any],
            SpyRunnable(sync_result=self.sync_result, async_result=self.async_result),
        )


class EmbedQuery(RunnableBuilder):
    def __init__(self, *, embeddings: Embeddings) -> None:
        super().__init__()
        self.embeddings = embeddings

    def _configure_runnable(self) -> Runnable[str, list[float]]:
        return RunnableLambda(
            self.embeddings.embed_query, afunc=self.embeddings.aembed_query
        )
