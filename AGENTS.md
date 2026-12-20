# AGENTS.md

Repository guidance and mandatory standards for `industrial-defect-mlops`. See [.antigravity/rules.md](.antigravity/rules.md) for the full rule set.

## Core Standards
- **Python 3.11+** (local environment locked to **Python 3.13** in `.venv`) with **strict type hints** on all function signatures and return types.
- **Local CLI execution**: always run Python, `pytest`, `ruff`, and `dvc` via `.venv\Scripts\` (Python 3.13), never global `python`.
- **Pydantic v2** (`pydantic>=2.7`) for all data contracts, config models, and API schemas in `src/schemas/`.
- **No hardcoded paths or hyperparameters** — load everything from `configs/params.yaml`.
- **Logging**: use `loguru` instead of `print()`.
- **Separation of concerns**: `src/serving/` must depend only on `onnxruntime` and core utilities (never `torch` or `timm`).

## Directory Structure
- `src/data/` — dataset ingestion, splitting, preprocessing, and DVC utilities
- `src/models/` — model definitions, training, evaluation, and INT8 ONNX export
- `src/serving/` — FastAPI inference service, ONNX Runtime session, and Prometheus metrics
- `src/active_learning/` — uncertainty routing, Grad-CAM generation, and review queue management
- `src/schemas/` — Pydantic v2 data contracts and config validation schemas
- `src/utils/` — configuration loader, structured logging, and shared helpers
- `configs/params.yaml` — single source of truth for paths, splits, model config, thresholds, and serving settings
- `tests/` — unit tests mirroring `src/` (every new module requires unit tests)
- `docs/` — architecture and operational documentation

## Verification Commands
Run before finishing any code change:
- `ruff check .` (must report zero errors)
- `pytest -v` (all tests must pass)

Use `Makefile` targets (`make lint`, `make test`, `make dvc-dag`, `make serve`, `make load-test`) where `make` is available.
