.PHONY: help lint format typecheck test cov pages

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

lint: ## Run ruff lint and format checks
	uv run ruff check .
	uv run ruff format --check .

format: ## Format code with ruff
	uv run ruff format .

typecheck: ## Run mypy type checks on tvac/
	uv run mypy tvac

test: ## Run unit tests (no dataset required)
	TVAC_DATA=/nonexistent uv run pytest -q

cov: ## Run unit tests with coverage report
	TVAC_DATA=/nonexistent uv run pytest -q --cov=tvac --cov-report=term-missing

pages: ## Regenerate GitHub Pages scoreboard and per-class figures from runs/v7_s0
	uv run python scripts/make_pages_figures.py --run runs/v7_s0 --skip-showcase
