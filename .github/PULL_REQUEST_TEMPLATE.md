## Summary

Describe the change, motivation, and affected components (`src/movie_recsys/`, `main.py`, `app.py`, `Notebooks/`).

## Type of Change

- [ ] Bug fix
- [ ] Feature addition
- [ ] Documentation / Runbook / ADR update
- [ ] CI / Docker / Tooling change

## Verification Checklist

- [ ] `python -m ruff check src tests main.py app.py` passes with 0 errors
- [ ] `python -m ruff format --check src tests main.py app.py` passes
- [ ] `python -m flake8 --max-line-length=120 src tests main.py app.py` passes
- [ ] `python -m mypy --explicit-package-bases src main.py --ignore-missing-imports` passes
- [ ] `python -m pytest tests/ -v --cov=src --cov-fail-under=75` passes 100% offline
- [ ] `python main.py --health` and `python main.py --demo` succeed cleanly
- [ ] Zero secrets or `.env` files staged
