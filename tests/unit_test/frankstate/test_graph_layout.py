from typing import ClassVar

import pytest
from langgraph.graph import END

from frankstate.entity.edge import SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode
from tests.support.frankstate_doubles.builders import FakeRunnableBuilder
from tests.support.frankstate_doubles.stub import StaticMessageEnhancer


class OrderedLayout(GraphLayout):
    PRIMARY_BUILDER: FakeRunnableBuilder
    SECONDARY_BUILDER: FakeRunnableBuilder

    def __init__(self) -> None:
        super().__init__()
        self.runtime_calls = 0
        self.layout_calls = 0

    def build_runtime(self) -> dict[str, FakeRunnableBuilder]:
        self.runtime_calls += 1
        return {
            "PRIMARY_BUILDER": FakeRunnableBuilder(async_result={"content": "first"}),
            "SECONDARY_BUILDER": FakeRunnableBuilder(
                async_result={"content": "second"}
            ),
        }

    def layout(self) -> None:
        self.layout_calls += 1
        self.FIRST_NODE = SimpleNode(
            enhancer=StaticMessageEnhancer("first"),
            name="first_node",
            metadata={"tags": ["first"]},
        )
        self.SECOND_NODE = SimpleNode(
            enhancer=StaticMessageEnhancer("second"),
            name="second_node",
            metadata={"tags": ["second"]},
        )
        self.FIRST_EDGE = SimpleEdge(start_key="first_node", end_key="second_node")
        self.SECOND_EDGE = SimpleEdge(start_key="second_node", end_key=END)


@pytest.mark.unit
def test_build_runtime_requires_dict() -> None:
    class InvalidRuntimeLayout(GraphLayout):
        def build_runtime(self) -> dict[str, str]:
            return []  # type: ignore[return-value]

        def layout(self) -> None:
            pass

    with pytest.raises(TypeError, match="must return dict"):
        InvalidRuntimeLayout().get_nodes()


@pytest.mark.unit
def test_build_runtime_rejects_runtime_keys_without_annotation() -> None:
    class UnexpectedRuntimeLayout(GraphLayout):
        EXPECTED: str

        def build_runtime(self) -> dict[str, str]:
            return {"EXPECTED": "ok", "EXTRA": "boom"}

        def layout(self) -> None:
            pass

    with pytest.raises(ValueError, match="without class annotations"):
        UnexpectedRuntimeLayout().get_nodes()


@pytest.mark.unit
def test_build_runtime_rejects_missing_annotated_runtime_keys() -> None:
    class MissingRuntimeLayout(GraphLayout):
        EXPECTED: str

        def build_runtime(self) -> dict[str, str]:
            return {}

        def layout(self) -> None:
            pass

    with pytest.raises(ValueError, match="must populate all annotated runtime keys"):
        MissingRuntimeLayout().get_nodes()


@pytest.mark.unit
def test_layout_must_not_return_value() -> None:
    class ReturningLayout(GraphLayout):
        def build_runtime(self) -> dict[str, str]:
            return {}

        def layout(self) -> None:
            return "unexpected"  # type: ignore[return-value]

    with pytest.raises(TypeError, match="must not return a value"):
        ReturningLayout().get_nodes()


@pytest.mark.unit
def test_declared_runtime_keys_ignore_inherited_annotations() -> None:
    layout = OrderedLayout()

    assert layout._get_declared_runtime_keys() == {
        "PRIMARY_BUILDER",
        "SECONDARY_BUILDER",
    }


@pytest.mark.unit
def test_getters_preserve_order_and_build_once() -> None:
    layout = OrderedLayout()

    nodes = layout.get_nodes()
    edges = layout.get_edges()
    builders = layout.get_runnable_builders()

    assert layout.runtime_calls == 1
    assert layout.layout_calls == 1
    assert [node.name for node in nodes] == ["first_node", "second_node"]
    assert edges == [layout.FIRST_EDGE, layout.SECOND_EDGE]
    assert builders == [layout.PRIMARY_BUILDER, layout.SECONDARY_BUILDER]


@pytest.mark.unit
def test_get_runnable_builder_returns_named_builder() -> None:
    layout = OrderedLayout()

    builder = layout.get_runnable_builder("PRIMARY_BUILDER")

    assert builder is layout.PRIMARY_BUILDER


@pytest.mark.unit
def test_get_runnable_builder_rejects_unknown_name() -> None:
    layout = OrderedLayout()

    with pytest.raises(KeyError, match="does not expose a RunnableBuilder"):
        layout.get_runnable_builder("MISSING_BUILDER")


@pytest.mark.unit
def test_runtime_keys_use_only_annotation_names() -> None:
    class Parent(GraphLayout):
        setting: str
        token: ClassVar[str]

    class Child(Parent):
        setting: ClassVar[str] = "shared"
        token: str
        label: "ClassVar[str]" = "constant"
        option = 1

        def build_runtime(self):
            return {"token": "local", "setting": "custom", "label": "instance"}

        def layout(self):
            pass

    layout = Child()
    assert layout.get_nodes() == []
    assert layout.token == "local"
    assert layout.setting == "custom"
    assert layout.label == "instance"
    assert layout.option == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [
        "layout",
        "runtime",
        "_layout_built",
        "_runtime_built",
        "logger",
        "get_nodes",
        "setting",
    ],
)
def test_reserved_fields_fail_before_runtime(name):
    class Invalid(OrderedLayout):
        @property
        def setting(self):
            return 1

    Invalid.__annotations__ = {name: str}
    layout = Invalid()
    with pytest.raises(ValueError, match=f"{name} is reserved"):
        layout.get_edges()
    assert layout.runtime_calls == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid", [{1: "bad"}, {"first": 1, "edge": SimpleEdge("x", END)}]
)
def test_runtime_rejects_invalid_values_before_projection(invalid):
    class Invalid(GraphLayout):
        first: int
        edge: SimpleEdge

        def build_runtime(self):
            return invalid

        def layout(self):
            pytest.fail("unexpected layout")

    layout = Invalid()
    with pytest.raises(TypeError, match="strings|edge must be declared"):
        layout.get_edges()
    assert layout.runtime is None
    assert not hasattr(layout, "first")
