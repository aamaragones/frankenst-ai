"""Select changes to the distribution described by pyproject.toml."""

import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args]).decode(errors="surrogateescape")


def metadata(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "project": config["project"],
        "build": config["build-system"],
        "packages": config["tool"]["setuptools"],
        "version": config["tool"].get("setuptools_scm"),
    }


def impacted(base: str, head: str) -> bool:
    config = metadata(tomllib.loads(git("show", f"{head}:pyproject.toml")))
    files = set(
        git("diff", "--no-renames", "--name-only", "-z", base, head).split("\0")
    )
    if "pyproject.toml" in files:
        if metadata(tomllib.loads(git("show", f"{base}:pyproject.toml"))) != config:
            return True
    find = config["packages"]["packages"]["find"]
    roots = tuple(
        f"{folder}/{name}/"
        for folder in find["where"]
        for name in find["include"]
        if "." not in name
    )
    readme = config["project"]["readme"]
    if isinstance(readme, dict):
        readme = readme.get("file")
    return bool(files & {readme, "LICENSE", "MANIFEST.in"}) or any(
        path.startswith(roots) for path in files
    )


def pending() -> list[str]:
    tags = git("tag", "--merged", "HEAD", "--sort=-version:refname").splitlines()
    base = next(
        t
        for t in tags
        if len(t.split(".")) == 3 and all(part.isdecimal() for part in t.split("."))
    )
    return git("rev-list", f"{base}..HEAD").splitlines()


def main() -> None:
    if sys.argv[1] == "pr":
        base, head = sys.argv[2:]
        result = impacted(git("merge-base", base, head).strip(), head)
    else:
        result = any(impacted(f"{h}^", h) for h in pending())
    value = str(result).lower()
    print(f"frankstate impacted: {value}")
    if "GITHUB_OUTPUT" in os.environ:
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
            print(f"impacted={value}", file=output)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
            print(f"### frankstate\n\nPackage impacted: **{value}**", file=summary)


if __name__ == "__main__":
    main()
