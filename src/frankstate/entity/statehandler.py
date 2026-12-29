"""State handler contracts: evaluators, enhancers and commanders."""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Hashable, Iterable, Mapping, Sequence
from typing import Any, ClassVar

from langchain_core.runnables import Runnable
from langgraph.types import Command
from typing_extensions import Format, get_annotations

from frankstate.entity.runnable_builder import RunnableBuilder


class _StateHandler:
    required_state_keys: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def validate_state_keys(cls, available_keys: Iterable[str]) -> None:
        if not cls.required_state_keys:
            return
        missing = set(cls.required_state_keys).difference(available_keys)
        if missing:
            raise ValueError(f"{cls.__name__} requires state keys {sorted(missing)}")


class _ConfiguredHandler(_StateHandler):
    """A built runnable plus the keyword arguments the subclass declares by annotation."""

    def __init__(
        self,
        runnable_builder: RunnableBuilder | None = None,
        **kwargs: Any,
    ):
        reserved_names = {
            "runnable",
            "enhance",
            "evaluate",
            "required_state_keys",
            "validate_state_keys",
        }
        declared = {
            name
            for cls in type(self).__mro__
            for name in get_annotations(cls, format=Format.STRING)
        } - reserved_names
        if reserved := kwargs.keys() & reserved_names:
            raise TypeError(f"{type(self).__name__} reserves {sorted(reserved)}")
        if unknown := kwargs.keys() - declared:
            raise TypeError(
                f"{type(self).__name__} does not declare {sorted(unknown)}; "
                f"annotate them on the class. Declared: {sorted(declared)}."
            )
        self.runnable: Runnable[Any, Any] | None = (
            runnable_builder.get() if runnable_builder is not None else None
        )
        for name, value in kwargs.items():
            setattr(self, name, value)


class StateEvaluator(_ConfiguredHandler, ABC):
    """Base contract for conditional routing in a LangGraph StateGraph.

    Return destinations directly or use keys in `ConditionalEdge.path_map`.

    Typical usage:
    - Read a subset of the current state.
    - Evaluate a condition.
    - Return a short routing key such as `"tools"`, `"rewrite"` or `"end"`.

    This contract mirrors the callable passed to `StateGraph.add_conditional_edges()`.
    Implementations may be synchronous (`def evaluate`) or asynchronous
    (`async def evaluate`) depending on whether they rely on `invoke()` or
    `ainvoke()` semantics from LangChain/LangGraph integrations.

    Keyword arguments beyond `runnable_builder` become attributes, so a layout
    configures the evaluator on the line that declares it; the subclass declares
    each accepted name with a class annotation (`field: str`).
    """

    @abstractmethod
    def evaluate(
        self, state: Any, /, *args: Any, **kwargs: Any
    ) -> Hashable | Sequence[Hashable] | Awaitable[Hashable | Sequence[Hashable]]:
        """Return what `add_conditional_edges` accepts from its router.

        Usually a routing key declared in `ConditionalEdge.path_map`; a list of
        keys fans out, and `Send` objects are hashable so they pass as well.

        Concrete evaluators may be implemented as synchronous (`def evaluate`)
        or asynchronous (`async def evaluate`) handlers depending on whether
        they use `invoke()` or `ainvoke()`.
        """
        pass


class StateEnhancer(_ConfiguredHandler, ABC):
    """Base contract for node callables that return partial state updates.

    This wrapper keeps the project API stable while matching the official
    LangGraph pattern where a node receives the current state and returns a
    partial update that LangGraph merges into the state.

    In the example graphs, enhancers commonly append new values to `messages`
    and may also add or update scalar keys required by the graph schema, such as
    `question`, `generation` or `iterations`.

    Implementations may be synchronous (`def enhance`) or asynchronous
    (`async def enhance`) depending on whether they call `invoke()` or
    `ainvoke()` on their runnable dependencies.

    Keyword arguments beyond `runnable_builder` become attributes, so a layout
    configures the enhancer on the line that declares it; the subclass declares
    each accepted name with a class annotation (`retriever: MyRetriever`).
    """

    @abstractmethod
    def enhance(
        self, state: Any, /, *args: Any, **kwargs: Any
    ) -> (
        Mapping[str, Any]
        | Command[Any]
        | None
        | Awaitable[Mapping[str, Any] | Command[Any] | None]
    ):
        """Return a partial update, a `Command`, or `None` for no update.

        Return a dictionary for structured updates. The Mapping annotation
        accommodates TypedDict overrides. LangGraph validates the actual value
        and can reject other mapping implementations.

        Concrete enhancers may be implemented as synchronous (`def enhance`)
        or asynchronous (`async def enhance`) handlers depending on whether
        they use `invoke()` or `ainvoke()`.
        """
        pass


class StateCommander(_StateHandler, ABC):
    """Base contract for nodes that route with LangGraph Command.

    Use this abstraction only when routing and state updates must happen in the
    same node callable, such as human-in-the-loop flows or supervisor patterns.

    Unlike `StateEvaluator`, a commander does not rely on a separate
    `ConditionalEdge`. It returns an official `Command` object with a `goto`
    destination and optional state updates.

    Subclasses must implement `command()` and inject their own routing
    information (e.g. via constructor arguments) rather than reading the node
    registry directly.

    Map semantic keys to node names in `destinations`, `parent_destinations`,
    or both. `CommandNode` requires at least one route and passes only local
    targets to LangGraph. Declare parent diagram edges on the `NativeNode`
    that registers the compiled child.
    """

    @property
    def destinations(self) -> dict[str, str]:
        """Return local routes, including targets of local `Send` operations."""
        return getattr(self, "_destinations", {})

    @property
    def parent_destinations(self) -> dict[str, str]:
        """Return routes selected with `graph=Command.PARENT`."""
        return getattr(self, "_parent_destinations", {})

    @abstractmethod
    def command(
        self, state: Any, /, *args: Any, **kwargs: Any
    ) -> Command[Any] | Awaitable[Command[Any]]:
        """Return a `Command` that routes the graph and optionally updates state.

        `goto` can contain node names or `Send` objects in the selected graph.
        Subclasses receive concrete route names through constructor injection so
        that this method stays free of YAML or registry reads.
        """
        pass
