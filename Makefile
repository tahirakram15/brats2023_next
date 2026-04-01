.PHONY: help test format lint typecheck precommit inspect ci

help:
	@echo "Targets:"
	@echo "  test       Run pytest"
	@echo "  format     Auto-format (ruff format)"
	@echo "  lint       Lint (ruff)"
	@echo "  typecheck  Type-check (mypy)"
	@echo "  precommit  Run pre-commit on all files"
	@echo "  inspect    Print effective batch + rough memory estimate"
	@echo "  ci         Run format check + lint + typecheck + tests"

test:
	pytest

format:
	ruff format .

lint:
	ruff check .

typecheck:
	mypy src

precommit:
	pre-commit run --all-files

inspect:
	python scripts/inspect_batching.py

ci:
	ruff format --check .
	ruff check .
	mypy src
	pytest
