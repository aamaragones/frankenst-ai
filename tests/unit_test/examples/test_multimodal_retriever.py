import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.vectorstores import VectorStore

from core_ai_examples.components.runnables.multimodal_retriever.multimodal_retriever import (
    MultimodalRetriever,
)
from core_ai_examples.utils.rag.langchain_unstructured_indexer import (
    LangChainMultiVectorDocumentIndexer,
)
from tests.support.frankstate_doubles.builders import EchoRetriever


@pytest.mark.unit
def test_multimodal_retriever_without_chat_model() -> None:
    builder = MultimodalRetriever(retriever=EchoRetriever())
    assert builder.invoke("context") == {"texts": "context", "images": []}


@pytest.mark.unit
def test_image_caption_is_searchable_but_only_the_frame_reaches_generation() -> None:
    model = FakeListChatModel(responses=["A bright reflection"])
    vectors = Mock(spec=VectorStore)
    indexer = LangChainMultiVectorDocumentIndexer(model, model, vectors)
    indexer.elements["images"] = ["ZnJhbWU="]
    asyncio.run(indexer.aprepare_passages_and_image_captions())
    asyncio.run(indexer.aembed_store_documents())
    summaries = vectors.aadd_documents.await_args.args[0]
    assert summaries[0].page_content == "A bright reflection"
    assert summaries[0].metadata["content_type"] == "images"
    vectors.asimilarity_search = AsyncMock(return_value=summaries)
    retriever = indexer.get_retriever()
    filters = {"filter": {"content_type": "images"}, "k": 1}
    chain = MultimodalRetriever(retriever=retriever)
    context = asyncio.run(
        chain.ainvoke("Night sky", config={"configurable": {"search_kwargs": filters}})
    )
    vectors.asimilarity_search.assert_awaited_once_with("Night sky", **filters)
    assert retriever.search_kwargs == {}
    assert context["texts"] == ""
    assert context["images"] == [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,ZnJhbWU="}}
    ]
