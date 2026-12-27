install:
	uv sync --all-groups
	uv run pre-commit install

test:
	uv run pytest

test-integration:
	uv run --group integration pytest tests/integration

install-no-pre-commit:
	uv sync

type-check:
	uv run mypy skeletoken
	uv run ty check skeletoken

lint:
	uv run ruff check skeletoken
	uv run ruff format skeletoken
