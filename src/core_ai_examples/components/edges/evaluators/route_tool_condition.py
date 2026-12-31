from collections.abc import Mapping
from typing import Literal

from langchain_core.messages import AnyMessage
from langgraph.prebuilt.tool_node import tools_condition
from pydantic import BaseModel

from frankstate.entity.statehandler import StateEvaluator


class RouteToolCondition(StateEvaluator):
    """Route to the tool node when the latest AI message contains tool calls.

    Reads the most recent message from the provided state and returns one of the
    routing keys expected by the surrounding `ConditionalEdge.path_map`.
    """

    def evaluate(
        self,
        state: Mapping[str, object] | list[AnyMessage] | BaseModel,
        messages_key: str = "messages",
    ) -> Literal["end", "tools"]:
        """Translate LangGraph's terminal key to the layout's `end` decision."""
        input_state = dict(state) if isinstance(state, Mapping) else state
        decision = tools_condition(input_state, messages_key=messages_key)
        return "tools" if decision == "tools" else "end"
