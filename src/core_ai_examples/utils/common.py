"""Path, resource and graph-streaming helpers shared by the examples."""

import logging
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

from langchain_core.runnables.config import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from core_ai_examples.config.settings import get_settings
from core_ai_examples.utils.config_loader import read_text_resource
from frankstate import WorkflowBuilder

logger = logging.getLogger(__name__)


def resolve_package_resource(package: str, *relative_parts: str) -> Traversable:
    """Resolve a package resource without relying on filesystem-relative module paths."""
    resource = resources.files(package)
    for part in relative_parts:
        resource = resource.joinpath(part)
    return resource


def get_project_root_path() -> Path:
    """Return the configured project root from settings."""
    return get_settings().project_root_path.expanduser().resolve()


def get_default_artifacts_directory() -> Path:
    """Return the default artifacts directory from settings."""
    return get_settings().artifacts_directory_path.expanduser().resolve()


def get_default_logs_directory() -> Path:
    """Return the default logs directory from settings."""
    return get_settings().logs_directory_path.expanduser().resolve()


def resolve_configured_path(path_value: str | Path, base_dir: str | Path) -> Path:
    """Resolve an absolute or base-dir-relative path from configuration."""
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path

    return Path(base_dir).expanduser().resolve() / path


def load_and_clean_text_file(
    file_path: str | Path | Traversable, remove_empty_lines: bool = False
) -> str:
    try:
        content = read_text_resource(file_path)
        if remove_empty_lines:
            content = "\n".join(
                line.strip() for line in content.splitlines() if line.strip()
            )
        else:
            content = content.strip()
        return content
    except FileNotFoundError:
        raise FileNotFoundError(f"Not found the file <{file_path}>.") from None


def save_text_to_artifact(
    content: str,
    filename: str | None = None,
    artifacts_dir: str | Path | None = None,
) -> Path:
    project_root_path = get_project_root_path()
    target_dir = resolve_configured_path(
        artifacts_dir
        if artifacts_dir is not None
        else get_default_artifacts_directory(),
        project_root_path,
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = f"artifact_{project_root_path.name}.txt"
    elif not filename.endswith(".txt"):
        filename += ".txt"

    file_path = target_dir / filename

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)

    return file_path


def save_layout_diagram(
    layout_id: str, graph: CompiledStateGraph[Any, Any, Any, Any], *, note: str = ""
) -> Path:
    """Save a compiled topology as a GitHub-renderable Markdown diagram."""
    directory = get_default_artifacts_directory() / "layouts"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{layout_id}.md"
    diagram = WorkflowBuilder.to_mermaid(graph).rstrip()
    intro = f"{note}\n\n" if note else ""
    path.write_text(
        f"# {layout_id}\n\n{intro}```mermaid\n{diagram}\n```\n", encoding="utf-8"
    )
    return path


async def astream_updates(
    graph: CompiledStateGraph[Any, Any, Any, Any],
    message_input: dict[str, Any] | Command[Any] | None,
    runnable_config: RunnableConfig | None = None,
) -> Any:
    """Log every `updates` event and return the last one; a `Command` resumes a run."""
    events: list[Any] = []
    async for event in graph.astream(
        message_input, runnable_config, stream_mode="updates"
    ):
        events.append(event)
        logger.info("%s", event)

    if not events:
        raise ValueError("Graph stream produced no events.")

    return events[-1]
