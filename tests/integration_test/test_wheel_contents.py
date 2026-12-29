"""Freeze the published wheel surface.

The base wheel must contain only the `frankstate` package (PEP 561 marker
included) and must never leak the mono-repo's reference packages.
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from email.parser import BytesParser
from pathlib import Path

import pytest
from packaging.requirements import Requirement

REPO_ROOT = Path(__file__).resolve().parents[2]


def _top_level_packages(names: list[str]) -> set[str]:
    return {
        name.split("/", 1)[0]
        for name in names
        if "/" in name and not name.split("/", 1)[0].endswith(".dist-info")
    }


@pytest.mark.integration
def test_wheel_contains_only_frankstate(tmp_path: Path) -> None:
    if shutil.which("uv") is None:
        pytest.skip("uv is required to build the wheel")

    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )

    wheels = list(tmp_path.glob("frankstate-*.whl"))
    assert len(wheels) == 1, f"expected a single wheel, found {wheels}"

    with zipfile.ZipFile(wheels[0]) as wheel:
        names = wheel.namelist()
        metadata = next(n for n in names if n.endswith(".dist-info/METADATA"))
        headers = BytesParser().parsebytes(wheel.read(metadata))

    assert not headers.get_all("Provides-Extra")
    assert {Requirement(dep) for dep in headers.get_all("Requires-Dist", [])} == {
        Requirement("langchain-core>=1.6,<2"),
        Requirement("langgraph>=1.3,<2"),
        Requirement("pydantic>=2.13,<3"),
        Requirement("typing-extensions>=4.14.1"),
    }
    assert _top_level_packages(names) == {"frankstate"}
    assert "frankstate/py.typed" in names
    private = ("core_ai_examples/", "config/", "utils/", "services/")
    assert not any(name.startswith(private) for name in names)
