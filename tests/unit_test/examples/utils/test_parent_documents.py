import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.documents import Document
from langchain_core.load import dumps
from langchain_core.stores import InvalidKeyException
from langchain_core.vectorstores import VectorStore

from core_ai_examples.utils.rag.local_chroma import create_local_docstore
from core_ai_examples.utils.rag.parent_documents import MultiVectorRetriever

pytestmark = pytest.mark.unit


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
