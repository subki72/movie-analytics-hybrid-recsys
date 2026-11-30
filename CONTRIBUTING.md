# Contributing Guide

Thank you for contributing to `movie-analytics-hybrid-recsys`!

## Development Setup

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
```

Optional Streamlit UI dependencies can be installed via:

```bash
pip install -e ".[ui]"
```

## Coding Standards

- Target **Python 3.11+** with full type annotations and Google-style docstrings.
- Use `logging.getLogger(__name__)` for structured operational logging rather than raw `print()`.
- Catch specific exception types and never leave empty `except:` blocks.
- Keep functions focused (`< 50` lines) and nesting shallow (`< 3`).

## Pre-Commit & Verification Gates

Before opening a pull request, run all local verification checks:

```bash
python -m ruff check src tests main.py app.py
python -m ruff format --check src tests main.py app.py
python -m flake8 --max-line-length=120 src tests main.py app.py
python -m mypy --explicit-package-bases src main.py --ignore-missing-imports
python -m pytest tests/ -v --cov=src --cov-report=term-missing --cov-fail-under=75
python main.py --health
python main.py --demo
```

## Pull Request Process

1. Create a descriptive feature or fix branch off `main`.
2. Ensure all automated tests run **100% offline** with deterministic fixtures.
3. Update `CHANGELOG.md` and `README.md` if public behavior or configuration changes.
4. Complete the checklist in `.github/PULL_REQUEST_TEMPLATE.md`.
