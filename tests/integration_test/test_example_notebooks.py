"""Run the offline lessons in isolated namespaces with top-level await."""

import ast
import asyncio
import json
import os
import socket
import sys
from collections.abc import Iterator
from ipaddress import ip_address
from pathlib import Path
from typing import Any

import pytest

from core_ai_examples.config.settings import DomainSettings, get_settings
from core_ai_examples.utils import common

ROOT = Path(__file__).resolve().parents[2]


LESSONS = {
    "state_enhancers_pokedex_lookup": {"pokedex_lookup", "pokedex_moves"},
    "tool_node_simple_oak": {"simple_oak"},
    "conditional_routing_oak_router": {"oak_router"},
    "responses_bilingual_pokedex": {"bilingual_pokedex"},
    "parallel_join_pokemon_profile": {"pokemon_profile"},
    "dynamic_send_team_scout": {"team_scout"},
    "map_reduce_gym_team_planner": {"gym_team_planner"},
    "subgraphs_league_review": {"league_review"},
    "interrupt_oak_human_loop": {"oak_human_loop"},
    "multimodal_local_rag": {"local_vectorstore_rag"},
    "retry_policy_ai_search_rag": {"ai_search_rag"},
}


def test_complete_lesson_index() -> None:
    assert (ROOT / "main.py").read_bytes() == b""
    assert {p.stem for p in (ROOT / "research").glob("demo_*.ipynb")} == {
        f"demo_{lesson}" for lesson in LESSONS
    }
    layouts = set().union(*LESSONS.values())
    assert {p.stem for p in (ROOT / "artifacts/layouts").glob("*.md")} == layouts
    guide = (ROOT / "docs/examples.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for lesson, names in LESSONS.items():
        path = f"research/demo_{lesson}.ipynb"
        assert path in readme
        for name in names:
            assert f"[`{name}`](../{path})" in guide
            assert f"artifacts/layouts/{name}.md" in guide


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    for key in tuple(os.environ):
        if key.startswith(
            (
                "AZURE_",
                "DATABRICKS_",
                "OPENAI_",
                "MLFLOW_",
                "LANGSMITH_",
                "LANGCHAIN_",
                "AWS_",
                "GOOGLE_",
            )
        ):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    settings_classes = [DomainSettings]
    while settings_classes:
        settings_cls = settings_classes.pop()
        monkeypatch.setitem(settings_cls.model_config, "env_file", None)
        settings_classes.extend(settings_cls.__subclasses__())
    get_settings.cache_clear()
    blocked = []

    def check(host):
        if host is None or host in ("localhost", b"localhost"):
            return
        try:
            if ip_address(
                host.decode() if isinstance(host, bytes) else host
            ).is_loopback:
                return
        except ValueError:
            pass
        blocked.append(host)
        raise AssertionError(f"External connection: {host}")

    resolve = socket.getaddrinfo

    def local_only(host, *args, **kwargs):
        check(host)
        return resolve(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", local_only)

    def guard(original):
        def connect(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                check(address[0])
            return original(sock, address)

        return connect

    for method in ("connect", "connect_ex"):
        monkeypatch.setattr(
            socket.socket, method, guard(getattr(socket.socket, method))
        )
    try:
        yield
    finally:
        get_settings.cache_clear()
    assert not blocked


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("lesson", LESSONS)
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
    diagrams = list((tmp_path / "layouts").glob("*.md"))
    assert {path.stem for path in diagrams} == LESSONS[lesson]
    for diagram in diagrams:
        assert (
            diagram.read_bytes()
            == (ROOT / "artifacts/layouts" / diagram.name).read_bytes()
        )
