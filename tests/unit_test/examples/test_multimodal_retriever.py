import pytest

from core_ai_examples.components.runnables.multimodal_retriever.multimodal_retriever import (
    MultimodalRetriever,
)
from tests.support.frankstate_doubles.builders import EchoRetriever


@pytest.mark.unit
def test_multimodal_retriever_without_chat_model() -> None:
    builder = MultimodalRetriever(retriever=EchoRetriever())
    assert builder.invoke("context") == {"texts": "context", "images": []}
