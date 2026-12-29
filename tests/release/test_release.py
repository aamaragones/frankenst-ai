"""Exercise the distribution boundary and the configured release parser."""

import tomllib
from pathlib import Path
from unittest.mock import Mock

import impact
import pytest
from git import Commit
from release_parser import PackageParser
from semantic_release.commit_parser.token import ParsedCommit
from semantic_release.enums import LevelBump
from semantic_release.version.algorithm import next_version
from semantic_release.version.translator import VersionTranslator

PROJECT = Path("pyproject.toml").read_text()
CONFIG = tomllib.loads(PROJECT)["tool"]["semantic_release"]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("src/frankstate/__init__.py", True),
        ("src/frankstate/managers/new.py", True),
        ("src/frankstate/py.typed", True),
        ("src/frankstate_old/test.py", False),
        ("src/core_ai_examples/schemas/stategraph/stategraph.py", False),
        ("src/core_ai_examples/config/config_llms.yaml", False),
        ("src/core_ai_examples/services/llm/llm_services.py", False),
        ("src/core_ai_examples/utils/secrets.py", False),
        ("README-pypi.md", True),
        ("README.md", False),
        ("LICENSE", True),
        ("uv.lock", False),
        ("docs/release.md", False),
    ],
)
def test_distribution_paths(monkeypatch, path, expected):
    def git(command, *args):
        if command == "show":
            return PROJECT
        assert "--no-renames" in args
        return f"{path}\0"

    monkeypatch.setattr(impact, "git", git)
    assert impact.impacted("base", "head") is expected


@pytest.mark.parametrize("group", ["examples", "databricks", "mcp", "release"])
def test_internal_dependency_groups_do_not_trigger_releases(group):
    config = tomllib.loads(PROJECT)
    before = impact.metadata(config)
    config["dependency-groups"][group].append("internal-test-dependency")
    assert impact.metadata(config) == before


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("line-length = 88", "line-length = 90", False),
        ("langgraph>=1.3,<2", "langgraph>=1.4,<2", True),
        ("py.typed", "data.json", True),
    ],
)
def test_pyproject_scope(monkeypatch, before, after, expected):
    def git(command, *args):
        if command == "diff":
            return "pyproject.toml\0"
        return (
            PROJECT if args[0].startswith("base:") else PROJECT.replace(before, after)
        )

    monkeypatch.setattr(impact, "git", git)
    assert impact.impacted("base", "head") is expected


@pytest.mark.parametrize(
    ("message", "level"),
    [
        ("feat: add input", LevelBump.MINOR),
        ("fix(frankstate): handle empty input (#23)", LevelBump.PATCH),
        ("chore: tidy up", LevelBump.NO_RELEASE),
        ("build: update tooling", LevelBump.NO_RELEASE),
        ("ci: verify package", LevelBump.NO_RELEASE),
        ("refactor: simplify", LevelBump.NO_RELEASE),
        ("docs: clarify installation", LevelBump.NO_RELEASE),
        ("test: cover empty input", LevelBump.NO_RELEASE),
        ("style: format modules", LevelBump.NO_RELEASE),
        ("perf: reduce allocations", LevelBump.PATCH),
        ("refactor!: remove a public method", LevelBump.MAJOR),
        ("revert: restore old behavior", LevelBump.PATCH),
        ("feat!: remove input", LevelBump.MAJOR),
        (
            "fix(frankstate)!: remove input | chore(ci): update hooks (#4)",
            LevelBump.MAJOR,
        ),
        ("fix: remove input\n\nBREAKING CHANGE: incompatible input", LevelBump.MAJOR),
    ],
)
def test_only_impacted_commits_reach_version_and_notes(message, level):
    parser = PackageParser(
        PackageParser.parser_options(**CONFIG["commit_parser_options"])
    )
    parser.included = {"included"}
    unrelated = Mock(
        spec=Commit, hexsha="other", message="feat!: unrelated", parents=[]
    )
    assert parser.parse(unrelated) == []
    commit = Mock(spec=Commit, hexsha="included", message=message, parents=[])
    (parsed,) = parser.parse(commit)
    assert isinstance(parsed, ParsedCommit)
    assert parsed.bump == level
    if " | " in message:
        assert parsed.scope == "frankstate"
        assert parsed.linked_merge_request == "#4"
        assert parsed.descriptions == ["remove input"]
    repo = Mock()
    released = Mock(spec=Commit, hexsha="base", parents=[])
    tag = Mock(commit=released)
    tag.name = "0.3.0"
    repo.tags = [tag]
    repo.active_branch.commit = commit
    commit.parents = [unrelated]
    unrelated.parents = [released]
    commit.repo = repo
    repo.iter_commits.return_value = [released]
    version = next_version(
        repo,
        VersionTranslator(tag_format=CONFIG["tag_format"]),
        parser,
        allow_zero_version=CONFIG["allow_zero_version"],
        major_on_zero=CONFIG["major_on_zero"],
    )
    expected = {LevelBump.NO_RELEASE: "0.3.0", LevelBump.PATCH: "0.3.1"}
    assert str(version) == expected.get(level, "0.4.0")
