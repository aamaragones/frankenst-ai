"""The dependency rule, as an AST scan: a violation fails here, not in production."""

import ast
from functools import cache
from importlib.util import resolve_name
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SRC = Path(__file__).resolve().parents[4] / "src"
EXAMPLES = SRC / "core_ai_examples"
SECRETS = "core_ai_examples.utils.secrets"


@cache
def _imports(path: Path) -> set[str]:
    package = ".".join(path.parent.relative_to(SRC).parts)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return names


def _layers(path: Path) -> set[str]:
    return {
        name.split(".")[1]
        for name in _imports(path)
        if name.startswith("core_ai_examples.")
    }


def test_source_tree_has_two_package_roots() -> None:
    assert {p.parent.name for p in SRC.glob("*/__init__.py")} == {
        "frankstate",
        "core_ai_examples",
    }
    for path in SRC.rglob("*.py"):
        assert not {name.partition(".")[0] for name in _imports(path)} & {
            "config",
            "utils",
            "services",
            "src",
        }, path


def test_frankstate_imports_nothing_from_the_repo() -> None:
    for path in (SRC / "frankstate").rglob("*.py"):
        assert all(
            name.partition(".")[0] != "core_ai_examples" for name in _imports(path)
        ), path


@pytest.mark.parametrize("layer", ["components", "schemas"])
def test_components_and_schemas_do_not_import_services_or_layouts(layer: str) -> None:
    assert (EXAMPLES / layer / "__init__.py").is_file()
    for path in (EXAMPLES / layer).rglob("*.py"):
        assert "services" not in _layers(path), path
        assert "core_ai_examples.config.graph_layout" not in {
            ".".join(name.split(".")[:3]) for name in _imports(path)
        }, path


def test_components_live_in_their_role_subpackages() -> None:
    components = EXAMPLES / "components"
    assert {path.name for path in components.glob("*.py")} == {"__init__.py"}
    for folder, roles in (
        ("edges", {"evaluators"}),
        ("nodes", {"enhancers", "commanders"}),
    ):
        root = components / folder
        for path in root.rglob("*.py"):
            if path.name != "__init__.py":
                assert path.relative_to(root).parts[0] in roles, path


@pytest.mark.parametrize(
    ("role", "base", "method"),
    [
        ("edges/evaluators", "StateEvaluator", "evaluate"),
        ("nodes/enhancers", "StateEnhancer", "enhance"),
        ("nodes/commanders", "StateCommander", "command"),
    ],
)
def test_handler_modules_have_one_direct_implementation(
    role: str, base: str, method: str
) -> None:
    directory = EXAMPLES / "components" / role
    paths = [path for path in directory.rglob("*.py") if path.name != "__init__.py"]
    assert paths, directory
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
        assert len(classes) == 1, path
        handler = classes[0]
        assert f"frankstate.entity.statehandler.{base}" in _imports(path), path
        assert [ast.unparse(parent) for parent in handler.bases] == [base], path
        assert any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == method
            for node in handler.body
        ), path
        assert not any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.TypeAlias))
            for node in tree.body
        ), path


def test_components_consume_schema_models_without_defining_them() -> None:
    for path in (EXAMPLES / "components").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    assert ast.unparse(base).split(".")[-1] not in {
                        "BaseModel",
                        "TypedDict",
                    }, path


def test_async_handlers_avoid_sync_runnable_calls() -> None:
    for path in (EXAMPLES / "components").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for method in ast.walk(tree):
            if isinstance(method, ast.AsyncFunctionDef):
                for node in ast.walk(method):
                    if isinstance(node, ast.Call) and isinstance(
                        node.func, ast.Attribute
                    ):
                        assert node.func.attr not in {"invoke", "batch", "stream"}, (
                            path,
                            node.lineno,
                        )


def test_schemas_never_import_components() -> None:
    for path in (EXAMPLES / "schemas").rglob("*.py"):
        assert "components" not in _layers(path), path


def test_each_graph_module_declares_one_independent_layout() -> None:
    for path in (EXAMPLES / "config" / "graph_layout").glob("*_graph.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
        assert len(classes) == 1, path
        layout = classes[0]
        assert [ast.unparse(base) for base in layout.bases] == ["GraphLayout"], path
        methods = {
            node.name
            for node in layout.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert methods == {"build_runtime", "layout"}, path


def test_utils_never_import_services_or_cores() -> None:
    for path in (EXAMPLES / "utils").rglob("*.py"):
        assert not _layers(path) & {"services", "components", "schemas"}, path


def test_secrets_backend_imports_nothing_from_the_repo() -> None:
    names = _imports(EXAMPLES / "utils" / "secrets.py")
    assert not {name.partition(".")[0] for name in names} & {
        "core_ai_examples",
        "frankstate",
    }


def test_settings_imports_only_the_secrets_backend_from_the_repo() -> None:
    repo_imports = {
        n
        for n in _imports(EXAMPLES / "config" / "settings.py")
        if n.partition(".")[0] in {"core_ai_examples", "frankstate"}
    }
    assert repo_imports == {SECRETS, f"{SECRETS}.get_secret"}


def test_only_settings_imports_the_secrets_backend() -> None:
    importers = [p for p in SRC.rglob("*.py") if SECRETS in _imports(p)]
    assert importers == [EXAMPLES / "config" / "settings.py"]


def test_only_graph_layouts_import_services_from_config() -> None:
    for path in (EXAMPLES / "config").rglob("*.py"):
        if "services" in _layers(path):
            assert path.parent == EXAMPLES / "config" / "graph_layout", path
