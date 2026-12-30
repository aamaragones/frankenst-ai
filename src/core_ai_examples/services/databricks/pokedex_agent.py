"""MLflow adapter for a single bilingual Pokédex query."""

from uuid import uuid4

from langchain_core.runnables import Runnable
from mlflow.pyfunc.model import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse

from core_ai_examples.schemas.custom_input.pokedex import PokedexCustomInput
from core_ai_examples.schemas.stategraph.pokedex import Answer, BilingualInput


class PokedexAgent(ResponsesAgent):
    """Translate a Responses request into the bilingual graph contract."""

    def __init__(self, graph: Runnable[BilingualInput, Answer]):
        self.graph = graph

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        """Validate startup fields before running the graph."""
        startup = PokedexCustomInput.model_validate(request.custom_inputs)
        if len(request.input) != 1:
            raise ValueError("Expected one species name")
        message = request.input[0]
        if (
            getattr(message, "role", None) != "user"
            or not isinstance(query := getattr(message, "content", None), str)
            or not query.strip()
        ):
            raise ValueError("Expected a user message with a species name")
        result = self.graph.invoke({"query": query, "language": startup.language})
        return ResponsesAgentResponse.model_validate(
            {
                "output": [
                    self.create_text_output_item(text=result["answer"], id=str(uuid4()))
                ]
            }
        )
