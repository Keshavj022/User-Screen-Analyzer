# Screen Analyzer Makefile

.PHONY: help install install-dev test lint format type-check clean build docs

# Default target
help:
	@echo "Available commands:"
	@echo "  install      Install package and dependencies"
	@echo "  install-dev  Install with development dependencies"
	@echo "  test         Run tests"
	@echo "  lint         Run linting checks"
	@echo "  format       Format code"
	@echo "  type-check   Run type checking"
	@echo "  clean        Clean up build artifacts"
	@echo "  build        Build package"
	@echo "  docs         Generate documentation"

# Installation
install:
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"

# Testing
test:
	pytest

test-verbose:
	pytest -v

test-coverage:
	pytest --cov=screen_analyzer --cov-report=html

# Code quality
lint:
	flake8 screen_analyzer/
	flake8 main.py

format:
	black screen_analyzer/
	black main.py
	black setup.py

format-check:
	black --check screen_analyzer/
	black --check main.py
	black --check setup.py

type-check:
	mypy screen_analyzer/

# Cleanup
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	rm -rf .mypy_cache/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# Build
build: clean
	python setup.py sdist bdist_wheel

# Development workflow
check: format-check lint type-check test

# Quick development setup
dev-setup: install-dev
	@echo "Development environment ready!"
	@echo "Don't forget to:"
	@echo "1. Copy .env.example to .env and configure"
	@echo "2. Set up Google Cloud credentials"
	@echo "3. Enable required APIs"

# Example usage
example:
	@echo "Example usage:"
	@echo "  python main.py example_video.mp4"
	@echo "  python main.py video.mp4 --output-dir ./results --verbose"