import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.load import dumps
from langchain_core.stores import InvalidKeyException
from langchain_core.vectorstores import VectorStore
from pydantic import ValidationError

from core_ai_examples.utils.rag.local_chroma import (
    LangChainMultiVectorDocumentIndexer,
    aget_or_create_local_vectorstore,
    create_local_docstore,
)
from core_ai_examples.utils.rag.parent_documents import MultiVectorRetriever

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("strategy", ["embedded", "hi_res"])
def test_persistent_index_is_built_once(tmp_path: Path, strategy: str) -> None:
    model = FakeListChatModel(responses=["A night scene"])
    embeddings = DeterministicFakeEmbedding(size=8)
    pdf = tmp_path / "example.pdf"
    pdf.touch()
    parents = tmp_path / "parents"

    def open_index():
        return asyncio.run(
            aget_or_create_local_vectorstore(
                model,
                model,
                embeddings,
                persist_directory=tmp_path / "vectors",
                docstore_directory=parents,
                rag_docs_directory=tmp_path,
                extraction_strategy=strategy,
            )
        )

    def extract(indexer, min_image_size):
        indexer.elements["images"] = ["ZnJhbWU="]

    method = (
        "split_pdf" if strategy == "hi_res" else "extract_pdf_text_and_embedded_images"
    )
    with patch.object(
        LangChainMultiVectorDocumentIndexer, method, autospec=True, side_effect=extract
    ) as split:
        original = open_index().get()
        pdf.unlink()
        reopened = open_index().get()
        split.assert_called_once()
    assert len(original["ids"]) == 1
    assert original["ids"] == reopened["ids"]
    key = reopened["metadatas"][0]["doc_id"]
    assert create_local_docstore(parents).mget([key])[0].page_content == "ZnJhbWU="


def test_unknown_extraction_strategy_fails_before_creating_storage(
    tmp_path: Path,
) -> None:
    model = FakeListChatModel(responses=["unused"])
    with pytest.raises(ValidationError, match="extraction_strategy"):
        asyncio.run(
            aget_or_create_local_vectorstore(
                model,
                model,
                DeterministicFakeEmbedding(size=8),
                persist_directory=tmp_path / "vectors",
                extraction_strategy="invalid",
            )
        )
    assert not (tmp_path / "vectors").exists()


def test_summary_hits_resolve_ranked_unique_parents_after_reopening(tmp_path: Path):
    old = Document(page_content="Eevee", metadata={"content_type": "texts"})
    new = Document(page_content="Vaporeon", metadata={"content_type": "images"})
    (tmp_path / "old").write_text(dumps(old), encoding="utf-8")
    create_local_docstore(tmp_path).mset([("new", new)])
    store = create_local_docstore(tmp_path)
    hits = [
        Document(page_content="summary", metadata={"parent": key})
        for key in ["new", "missing", "new", "old"]
    ]
    hits.append(Document(page_content="no parent"))
    vectors = Mock(spec=VectorStore)
    vectors.similarity_search.return_value = hits
    vectors.asimilarity_search = AsyncMock(return_value=hits)
    retriever = MultiVectorRetriever(
        vectorstore=vectors, docstore=store, id_key="parent"
    )
    assert retriever.invoke("water") == [new, old]
    assert asyncio.run(retriever.ainvoke("water")) == [new, old]
    vectors.asimilarity_search.assert_awaited_once_with("water")
    assert list(store.yield_keys(prefix="n")) == ["new"]
    store.mdelete(["new", "missing"])
    assert store.mget(["new", "old"]) == [None, old]


def test_parent_ids_cannot_escape_storage(tmp_path: Path):
    with pytest.raises(InvalidKeyException):
        create_local_docstore(tmp_path).mget(["../outside"])
