# Contributing

- Read [docs/ways-of-working.md](docs/ways-of-working.md): layers, commands, commit types and the PR standard.
- The PR title is a Conventional Commit; it becomes the squash commit and decides the release.
- Run `make ci` before pushing: it is exactly what CI runs.
- Ready PRs to `main` are configured for automatic CodeRabbit review. Check its
  status separately from CI: a skipped review means the changes were not reviewed.
- Before merging, resolve all review threads and check that `CI required` and
  `Validate title` pass. CodeRabbit approval is optional.
- Keep the historical `CHANGELOG.md` unchanged. Versions come from Git tags and new notes live in [GitHub Releases](docs/release.md).
- Report vulnerabilities as described in [SECURITY.md](SECURITY.md), not in a public issue.
