"""Verify that the Azure host can discover all reference blueprints."""

import pytest

pytest.importorskip("azure.functions", reason="needs the azure group")
from core_ai_examples.services.functions.function_app import app


@pytest.mark.unit
def test_registered_functions() -> None:
    assert {function.get_function_name() for function in app.get_functions()} == {
        "get_evolution_mcptool",
        "indexer_pokeseriex_eventgrid",
        "retriever_pokeseriex_mcptool",
    }
