"""Use the same package boundary for version selection and release notes."""

import re
from functools import cached_property

from git import Commit
from impact import impacted, pending
from semantic_release.commit_parser.conventional.parser import ConventionalCommitParser
from semantic_release.commit_parser.token import ParsedMessageResult, ParseResult


class PackageParser(ConventionalCommitParser):
    """Only parse pending commits that changed the published distribution."""

    @cached_property
    def included(self) -> set[str]:
        return {sha for sha in pending() if impacted(f"{sha}^", sha)}

    def parse_message(self, message: str) -> ParsedMessageResult | None:
        title, newline, body = message.partition("\n")
        primary, separator, rest = title.partition(" | ")
        if separator:
            if pr := re.search(r" \(#\d+\)$", rest):
                primary += pr.group()
            message = primary + newline + body
        return super().parse_message(message)

    def parse(self, commit: Commit) -> ParseResult | list[ParseResult]:
        if commit.hexsha not in self.included:
            return []
        return super().parse(commit)
