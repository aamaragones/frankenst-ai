---
type: Runbook
title: Release
description: Protect main and publish the frankstate distribution from merged pull requests.
tags: [release, semantic-release, pypi, github-actions, runbook]
generated:
    by: OpenCode/gpt-6.3-astra
    at: "2026-12-30T17:12:25Z"
---

# Release

## Activate repository protection

Manage protection directly in GitHub Settings. Enable the PR requirement immediately.
Use a `ci:` title for the adoption PR and let its checks run before requiring them.

1. **Settings → General → Pull Requests**: allow squash merging only, select
   **Pull request title** as the default commit message and enable **Automatically
   delete head branches**. GitHub deletes eligible source branches in this
   repository after merge. Protected branches and forks have separate controls.
2. **Settings → Code security**: enable the dependency graph for Dependency Review,
   Dependabot alerts, security updates, secret scanning and push protection.
3. **Settings → Rules → Rulesets → main**: edit the active default branch ruleset.
   Leave the bypass list empty. Keep deletion and force pushes blocked. Require
   linear history and a PR with zero approvals, resolved conversations and squash
   merging only. Leave **Restrict updates** off so the maintainer can merge.
   Save. Once the adoption PR runs, require **CI required** and **Validate title**
   from GitHub Actions and an up-to-date branch. Save again before merging.
   For tag protection, use a separate tag ruleset targeting `*.*.*` that allows
   creation and blocks updates and deletions.
4. **Settings → Environments → release**: allow deployments from the `main`
   branch only, with no tag patterns or required reviewers. In the PyPI project
   `frankstate`, verify the trusted publisher: owner `aamaragones`, repository
   `frankenst-ai`, filename `release.yaml`, environment `release`. The old
   `release.yml` registration caused `invalid-publisher` for 0.2.2.

## From merge to PyPI

Every PR runs CI. `CI required` checks automation, the SDK Python matrix,
quality, the Azure and Databricks matrix, MCP and security.
The impact summary compares the PR head to its merge base. On `main`, the release
workflow examines pending commits since the latest reachable numeric `X.Y.Z` tag.
It checks the package roots declared in setuptools discovery, build configuration,
distribution metadata under `[project]`, the PyPI readme, license and source
manifest. Changes confined to `[dependency-groups]` or `uv.lock` do not count.
Removing the former installation extras changes public metadata once. Until the
next publication, the existing 0.3.0 artifacts on PyPI still expose those extras.

Python Semantic Release uses the same filter for version selection and notes.
`impacted=true` triggers evaluation. If all eligible commits are maintenance
changes without a version increment, `released=false` and publication is skipped.
Otherwise the highest applicable increment wins:

| Leading type | Bump during 0.x |
| --- | --- |
| `feat`, `!` or a `BREAKING CHANGE:` footer | minor |
| `fix`, `perf`, `revert` | patch |
| `chore`, `build`, `ci`, `refactor`, `docs`, `test`, `style` without a breaking change | none |

Use `!` in the title for breaking changes. Review the final squash title and
body before merging, including any breaking change footer. `allow_zero_version = true` and
`major_on_zero = false` keep the package on 0.x until a deliberate stable release.
Run `make release-test` locally and `make release-preview` on a full `main` checkout.
The preview sees committed history only.

After CI succeeds, `make release` builds with the selected version supplied to
setuptools-scm, checks both archives, tags the merged commit and creates a GitHub
Release. The historical `CHANGELOG.md` stays intact. The old release commit hit
`GH013` on 0.3.0; keep `--no-commit --no-changelog` so branch protection stays on.
The upload job receives only the verified distributions and OIDC permission.
It runs in the same workflow because tags created by `GITHUB_TOKEN` do not start
another workflow. No personal token or PyPI password is needed.

## Recovery

If GitHub has both assets but PyPI is missing a file, run the workflow on `main`
with `dry_run` disabled and `republish_tag` set to the existing version. It verifies
tag ancestry and archive metadata and skips files already published. If GitHub
is missing assets, recover the original build and verify it before attaching the
missing files. Never move a published tag. A manual run with `dry_run` enabled
only previews the pending release.
