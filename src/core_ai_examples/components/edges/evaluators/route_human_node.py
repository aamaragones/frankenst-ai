from typing import Literal

from langgraph.graph import MessagesState
from langgraph.prebuilt import tools_condition

from frankstate.entity.statehandler import StateEvaluator


class RouteHumanNode(StateEvaluator):
    """Route to human review when the latest message contains tool calls.

    Reads:
        - `messages`

    Returns:
        - `"review"` when the last assistant message includes tool calls
        - `"end"` when the graph can stop without human intervention
    """

    def evaluate(self, state: MessagesState) -> Literal["end", "review"]:
        return "review" if tools_condition(dict(state)) == "tools" else "end"
