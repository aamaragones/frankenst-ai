"""Run the offline lessons in isolated namespaces with top-level await."""

import ast
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from core_ai_examples.utils import common

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "lesson",
    [
        "tool_node_simple_oak",
        "conditional_routing_oak_router",
        "responses_bilingual_pokedex",
        "parallel_join_pokemon_profile",
        "dynamic_send_team_scout",
        "map_reduce_gym_team_planner",
        "subgraphs_league_review",
        "interrupt_oak_human_loop",
        "multimodal_local_rag",
        "retry_policy_ai_search_rag",
    ],
)
def test_offline_lesson(
    lesson: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if lesson.startswith("retry_policy"):
        pytest.importorskip("azure.search.documents", reason="needs the azure group")
    if lesson.startswith("responses_bilingual"):
        pytest.importorskip("databricks_openai", reason="needs the databricks group")
    monkeypatch.setattr(common, "get_default_artifacts_directory", lambda: tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    path = ROOT / "research" / f"demo_{lesson}.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    namespace: dict[str, Any] = {"__name__": "__main__"}

    async def execute() -> None:
        for cell in cells:
            if cell["cell_type"] != "code" or "live" in cell["metadata"].get(
                "tags", []
            ):
                continue
            source = "".join(cell["source"])
            code = compile(
                source, f"{path}:{cell['id']}", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
            )
            pending = eval(code, namespace)
            if pending is not None:
                await pending

    asyncio.run(execute())
    (diagram,) = (tmp_path / "layouts").glob("*.md")
    assert (
        diagram.read_bytes() == (ROOT / "artifacts/layouts" / diagram.name).read_bytes()
    )
