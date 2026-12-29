import json
from typing import Any, cast
from unittest.mock import Mock

import pytest

pytest.importorskip("azure.search.documents", reason="needs the azure group")
from azure.search.documents.indexes import SearchIndexClient

from core_ai_examples.components.retrievers.ai_search_multivector_retriever.ai_search_multivector_retriever import (
    AISearchMultiVectorRetriever,
)
from core_ai_examples.components.retrievers.ai_search_simple_semantic_retriever.ai_search_simple_semantic_retriever import (
    AISearchSimpleSemanticRetriever,
)
from core_ai_examples.utils.rag.ai_search_schemas import (
    get_ai_search_schema_name,
    get_ai_search_schema_path,
    list_ai_search_index_names,
    list_ai_search_schema_names,
    load_ai_search_index_definition,
    load_registered_ai_search_index_definition,
)
from core_ai_examples.utils.rag.ai_search_unstructured_indexer import (
    AISearchIndexManager,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("schema_name", list_ai_search_schema_names())
def test_index_preserves_rest_schema(schema_name: str) -> None:
    schema = json.loads(
        get_ai_search_schema_path(schema_name).read_text(encoding="utf-8")
    )
    index = load_ai_search_index_definition(schema_name, "runtime-index")
    assert index.as_dict() == {**schema, "name": "runtime-index"}


@pytest.mark.parametrize("multivector", [True, False])
def test_vector_query_serialization(multivector: bool) -> None:
    client, embeddings = Mock(), Mock()
    client.search.return_value = []
    embeddings.embed_query.return_value = [0.25, 0.75]
    if multivector:
        AISearchMultiVectorRetriever(client, embeddings).get_context("query", k=3)
    else:
        AISearchSimpleSemanticRetriever(client, embeddings, k=3).retrieve("query")
    (query,) = client.search.call_args.kwargs["vector_queries"]
    assert query.as_dict() == {
        "kind": "vector",
        "vector": [0.25, 0.75],
        "fields": "embeddings",
        "k": 3,
        "exhaustive": True,
        **({"weight": 0.5} if multivector else {}),
    }


class FakeMissingIndexClient:
    def __init__(self) -> None:
        self.created_index: Any = None

    def get_index(self, name: str) -> Any:
        raise RuntimeError(f"Index {name} not found")

    def create_index(self, index: Any) -> None:
        self.created_index = index


def test_loader_lists_multiple_shared_index_schemas() -> None:
    schemas = list_ai_search_schema_names()

    assert "default-multivector" in schemas
    assert "pokeseriex-index" in schemas


def test_loader_lists_registered_index_names() -> None:
    index_names = list_ai_search_index_names()

    assert "demo-rag-multimodal-index" in index_names
    assert "pokeseriex-index" in index_names


def test_loader_resolves_registered_index_schema_name() -> None:
    assert get_ai_search_schema_name("pokeseriex-index") == "pokeseriex-index"


def test_loader_binds_runtime_index_name_to_shared_schema() -> None:
    index_definition = load_ai_search_index_definition(
        schema_name=get_ai_search_schema_name("pokeseriex-index"),
        index_name="runtime-index",
    )

    assert index_definition.name == "runtime-index"
    assert index_definition.fields[0].name == "id"


def test_loader_binds_runtime_index_name_from_registered_index_name() -> None:
    index_definition = load_registered_ai_search_index_definition(
        index_name="pokeseriex-index",
        runtime_index_name="runtime-index",
    )

    assert index_definition.name == "runtime-index"
    assert index_definition.fields[0].name == "id"


def test_create_index_loads_search_schema_from_shared_loader() -> None:
    index_client = FakeMissingIndexClient()
    manager = AISearchIndexManager(
        index_client=cast(SearchIndexClient, index_client), index_name="runtime-index"
    )

    manager.create_index("pokeseriex-index")

    assert index_client.created_index is not None
    assert index_client.created_index.name == "runtime-index"
    assert index_client.created_index.fields[0].name == "id"
