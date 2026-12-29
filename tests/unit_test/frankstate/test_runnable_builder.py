import asyncio
from collections.abc import Coroutine
from typing import Any, cast
from unittest.mock import Mock

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import Runnable, RunnableLambda

from frankstate.entity.runnable_builder import RetrieverMixin, RunnableBuilder
from tests.support.frankstate_doubles.builders import (
    EchoRetriever,
    EmbedQuery,
    FakeRunnableBuilder,
    SpyRunnable,
)


class Chat(RetrieverMixin, RunnableBuilder):
    def _configure_runnable(self) -> Runnable[Any, Any]:
        return self.model


class Uppercase(RunnableBuilder):
    def _configure_runnable(self) -> Runnable[str, str]:
        return RunnableLambda(lambda text: text.upper())


@pytest.mark.unit
def test_chat_only_does_not_require_retrieval() -> None:
    builder = Chat(model=FakeListChatModel(responses=["answer"]))
    assert builder.get() is builder.model
    assert builder.invoke("question").content == "answer"
    with pytest.raises(ValueError, match="cannot build a retriever"):
        _ = builder.retriever


@pytest.mark.unit
def test_cooperative_init_preserves_chat_and_retriever() -> None:
    model = FakeListChatModel(responses=["answer"])
    retriever = EchoRetriever()
    builder = Chat(model=model, retriever=retriever)
    assert builder.model is model
    assert builder.retriever is retriever
    assert (
        builder.invoke(builder.retriever.invoke("query")[0].page_content).content
        == "answer"
    )


@pytest.mark.unit
def test_transform_needs_no_dependencies() -> None:
    builder = Uppercase()
    assert builder.invoke("hello") == "HELLO"
    with pytest.raises(ValueError, match="Uppercase requires a chat model"):
        _ = builder.model
    assert builder.get() is builder.runnable


@pytest.mark.unit
def test_embeddings_only() -> None:
    embeddings = Mock(spec=Embeddings)
    embeddings.embed_query.return_value = [1.0]
    embeddings.aembed_query.return_value = [2.0]
    builder = EmbedQuery(embeddings=embeddings)

    async def query() -> list[float]:
        return await builder.ainvoke("async")

    assert builder.invoke("sync") == [1.0]
    assert asyncio.run(query()) == [2.0]
    embeddings.aembed_query.assert_awaited_once_with("async")


@pytest.mark.unit
def test_streams_forward_kwargs_and_share_cached_runnable() -> None:
    builder = FakeRunnableBuilder(sync_result=["a", "b"], async_result=["c", "d"])
    config = {"tags": ["test"]}

    async def collect() -> list[str]:
        return [chunk async for chunk in builder.astream("second", config=config)]

    assert list(builder.stream("first", config=config)) == ["a", "b"]
    assert asyncio.run(collect()) == ["c", "d"]
    spy = cast(SpyRunnable, builder.get())
    assert spy.calls == [("stream", "first"), ("astream", "second")]
    assert spy.kwargs == [{"config": config}, {"config": config}]
    assert builder.configure_calls == 1


@pytest.mark.unit
def test_runnable_builder_get_caches_configured_runnable() -> None:
    builder = FakeRunnableBuilder(sync_result="sync-result")

    first = builder.get()
    second = builder.get()

    assert first is second
    assert builder.configure_calls == 1


@pytest.mark.unit
def test_runnable_builder_invoke_and_ainvoke_delegate_to_configured_runnable() -> None:
    builder = FakeRunnableBuilder(
        sync_result="sync-result", async_result="async-result"
    )

    assert builder.invoke("payload") == "sync-result"
    assert (
        asyncio.run(cast(Coroutine[Any, Any, Any], builder.ainvoke("payload")))
        == "async-result"
    )
    assert builder.configure_calls == 1
    assert cast(SpyRunnable, builder.get()).calls == [
        ("invoke", "payload"),
        ("ainvoke", "payload"),
    ]


@pytest.mark.unit
def test_runnable_builder_forwards_kwargs_such_as_config_to_the_runnable() -> None:
    builder = FakeRunnableBuilder(
        sync_result="sync-result", async_result="async-result"
    )
    config = {"configurable": {"thread_id": "t-1"}}

    builder.invoke("payload", config=config)
    asyncio.run(
        cast(Coroutine[Any, Any, Any], builder.ainvoke("payload", config=config))
    )

    assert cast(SpyRunnable, builder.get()).kwargs == [
        {"config": config},
        {"config": config},
    ]
