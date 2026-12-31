from typing import Any

from langgraph.graph import MessagesState

from frankstate.entity.statehandler import StateEnhancer


class SimpleMessagesAsyncInvoke(StateEnhancer):
    """Invoke an agent runnable with the current message history asynchronously.

    Reads:
        - `messages`

    Returns:
        - `messages`: a list containing the new AI response so LangGraph can
          append it to the running conversation state.
    """

    async def enhance(self, state: MessagesState) -> dict[str, Any]:
        runnable = self.runnable
        if runnable is None:
            raise TypeError(
                "SimpleMessagesAsyncInvoke requires a runnable_builder at initialization time"
            )

        response = await runnable.ainvoke(state["messages"])
        # We return a list, because this will get added to the existing list
        return {"messages": [response]}
