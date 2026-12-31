SHELL := /bin/bash
.DEFAULT_GOAL := help

IMAGE_NAME ?= frankenst-ai
CONTAINER_NAME ?= frankenst-ai-mcp
MCP_PORT ?= 8000
FUNCTION_APP_IMAGE_NAME ?= frankenst-ai-functions
FUNCTION_APP_CONTAINER_NAME ?= frankenst-ai-functions-app
FUNCTION_APP_PORT ?= 8080

LINT_PATHS := src tests .github/scripts main.py
FRANKSTATE_TESTS := tests/unit_test/frankstate
COMMENT_RATIO_MAX ?= 0.15
AUDIT_REQUIREMENTS := .audit-requirements.txt
AUDIT_IGNORE :=

.PHONY: help install install-dev install-mcp lock format format-check lint type test test-frankstate test-mcp cov cov-frankstate \
	config comment-ratio yaml-check audit hooks pre-commit build release-prepare release-test release-preview release workflows ci clean mcp-server \
	function-app-build function-app-run function-app-stop function-app-logs \
	docker-build docker-run docker-stop docker-prune docker-rebuild

help: ## Show every target
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-20s %s\n", $$1, $$2}'

install: ## Sync the venv with the locked runtime dependencies
	uv sync --frozen --no-default-groups

install-dev: ## Sync local examples and dev tools without cloud providers
	uv sync --frozen --group examples --group dev

.PHONY: install-azure install-databricks test-azure test-databricks
install-azure: ## Create an isolated Azure demo kernel
	UV_PROJECT_ENVIRONMENT=.venv-azure uv sync --frozen --python 3.13 --group examples --group azure

install-databricks: ## Unity Catalog requires the Python 3.12 connector
	UV_PROJECT_ENVIRONMENT=.venv-databricks uv sync --frozen --python 3.12 --group examples --group databricks

test-azure test-databricks: test-%:
	uv pip check --python .venv-$*/bin/python
	.venv-$*/bin/python -c "import $(if $(filter azure,$*),langchain_azure_ai.chat_models,databricks_langchain)"
	.venv-$*/bin/python -m mypy
	.venv-$*/bin/python -m pytest -q

install-mcp: ## Sync the MCP env: examples, mcp (FastMCP 4) and dev groups
	uv sync --frozen --group examples --group mcp --group dev

lock: ## Refresh uv.lock from pyproject.toml
	uv lock

format: ## Apply ruff format and safe fixes over the whole tree
	uv run ruff format $(LINT_PATHS)
	uv run ruff check --fix $(LINT_PATHS)

format-check: ## Fail if ruff format would change anything
	uv run ruff format --check $(LINT_PATHS)

lint: ## ruff check over the whole tree
	uv run ruff check $(LINT_PATHS)

type: ## Strict mypy over [tool.mypy].files
	uv run mypy

test: ## Run every test
	uv run pytest -q

test-frankstate: ## Run only the published slice's tests
	uv run --locked --no-default-groups --group test pytest -q $(FRANKSTATE_TESTS)

.PHONY: spec-check
spec-check: ## Validate SDK contracts with the OpenSpec CLI
	openspec validate --all --strict

.PHONY: compatibility
compatibility: ## Test the installed package against dependency floors and latest compatible releases
	@set -e; wheel_dir=$$(mktemp -d); \
	trap 'rm -rf "$$wheel_dir"' EXIT; \
	uv build --wheel --out-dir "$$wheel_dir"; \
	for deps in \
		'langgraph==1.3.0 langchain-core==1.6.0 pydantic==2.13.0 typing-extensions==4.14.1' \
		'langgraph==1.3.0 langchain-core==1.9.0 pydantic==2.14.0' \
		'langgraph<2 langchain-core<2 pydantic<3'; do \
		echo "Testing $$deps"; \
		uv run --no-project --isolated --python 3.13 --with "$$wheel_dir"/*.whl --with pytest --with "$${deps// /,}" \
			python -m pytest -q -o pythonpath=. $(FRANKSTATE_TESTS); \
	done

test-mcp: ## Verify the MCP group, then run the whole suite without databricks
	uv run python -c "import fastmcp, langchain.mcp"
	uv run pytest -q

cov: ## Whole-tree coverage against [tool.coverage.report].fail_under
	uv run pytest -q --cov --cov-report=term-missing

cov-frankstate: ## Published slice coverage, the 90% release gate
	uv run --locked --no-default-groups --group test pytest -q $(FRANKSTATE_TESTS) --cov=src/frankstate --cov-report=term-missing --cov-fail-under=90

config: ## Construct settings once, so a broken env fails here and not in a layout
	PYTHONPATH=src uv run python -c "from core_ai_examples.config.settings import get_settings; get_settings()"

comment-ratio: ## Fail when '#' comment lines exceed COMMENT_RATIO_MAX of a file (frankstate reported only)
	uv run python .github/scripts/comment_ratio.py --max $(COMMENT_RATIO_MAX) --report-only src/frankstate src main.py .github/scripts

yaml-check: ## Fail on any .yml file (house rule: .yaml)
	@BAD=$$(find . \( -path './.venv' -o -path './.venv-azure' -o -path './.venv-databricks' \
		-o -path './.venv-mcp' -o -path './.mypy_cache' -o -path './node_modules' -o -path './.git' \) \
		-prune -o -name '*.yml' -print); \
	test -z "$$BAD" || { echo "Use .yaml, not .yml:"; echo "$$BAD"; exit 1; }

audit: ## pip-audit over the locked runtime dependencies (AUDIT_IGNORE lists accepted advisories)
	uv export --quiet --frozen --no-dev --no-emit-project --output-file $(AUDIT_REQUIREMENTS)
	uvx pip-audit --requirement $(AUDIT_REQUIREMENTS) $(AUDIT_IGNORE)

hooks: ## Install the pre-commit hooks
	uv run pre-commit install

pre-commit: ## Run every pre-commit hook over the whole tree
	uv run pre-commit run --all-files

build: clean ## Build wheel + sdist and validate their metadata
	uv build
	uv run --no-default-groups --group release twine check dist/*

release-prepare: ## Build the version selected by semantic-release in an isolated runner
	@test -n "$(VERSION)"
	SETUPTOOLS_SCM_PRETEND_VERSION_FOR_FRANKSTATE=$(VERSION) $(MAKE) build
	python3 .github/scripts/verify_dist.py "$(VERSION)"

release-test: ## Test the package boundary and version rules
	uv run --locked --no-default-groups --group test --group release pytest -q tests/release

release-preview: ## Compute the next version without writing Git refs
	PYTHONPATH=.github/scripts uv run --locked --no-default-groups --group release semantic-release version --print

release: ## Tag the merged commit and publish a GitHub Release (Actions only)
	@test "$$GITHUB_ACTIONS:$$GITHUB_EVENT_NAME:$$GITHUB_REF" = "true:push:refs/heads/main"
	PYTHONPATH=.github/scripts uv run --locked --no-default-groups --group release semantic-release version --no-commit --no-changelog

workflows: ## Validate GitHub Actions
	actionlint

ci: yaml-check workflows release-test lint format-check type comment-ratio cov cov-frankstate compatibility audit build pre-commit ## Local quality and release checks

clean: ## Remove build, dist, cache and audit artifacts
	rm -rf build dist .pytest_cache .ruff_cache .mypy_cache .coverage src/frankstate.egg-info $(AUDIT_REQUIREMENTS)

mcp-server: ## Run the FastMCP HTTP server locally
	PYTHONPATH=src uv run python -m core_ai_examples.services.mcp.server_oaklang_agent

function-app-build: ## Build the Azure Functions image
	docker build -f src/core_ai_examples/services/functions/Dockerfile -t $(FUNCTION_APP_IMAGE_NAME) .

function-app-run: function-app-build ## Run the Azure Functions container
	docker run --rm -it -p $(FUNCTION_APP_PORT):80 --name $(FUNCTION_APP_CONTAINER_NAME) $(FUNCTION_APP_IMAGE_NAME)

function-app-stop: ## Stop the Azure Functions container
	@docker stop $(FUNCTION_APP_CONTAINER_NAME) || echo "Container $(FUNCTION_APP_CONTAINER_NAME) is not running."

function-app-logs: ## Tail the Azure Functions container logs
	docker logs $(FUNCTION_APP_CONTAINER_NAME)

docker-build: ## Build the root image (MCP server)
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build ## Run the root image
	docker run --rm -it -p $(MCP_PORT):$(MCP_PORT) --name $(CONTAINER_NAME) $(IMAGE_NAME)

docker-stop: ## Stop the root container
	@docker stop $(CONTAINER_NAME) || echo "Container $(CONTAINER_NAME) is not running."

docker-prune: ## Remove unused Docker objects
	docker system prune -f

docker-rebuild: docker-prune docker-build ## Prune and rebuild the root image
