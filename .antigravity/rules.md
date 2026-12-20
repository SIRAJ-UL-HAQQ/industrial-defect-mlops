# Repository Engineering Standards (`industrial-defect-mlops`)

These rules are mandatory for all contributors and AI coding agents operating in this repository.

## 1. Python Version, Environment & Typing
- Target **Python 3.11+** (local environment locked to **Python 3.13** in `.venv`).
- **Always run Python, `pytest`, `ruff`, and `dvc` via `.venv\Scripts\`** (e.g., `.venv\Scripts\python.exe`, `.venv\Scripts\pytest.exe`, `.venv\Scripts\ruff.exe`, `.venv\Scripts\dvc.exe`), never global `python`.
- All functions, methods, and module-level helpers must include **strict type hints** on every parameter and return type (`-> None` where applicable).
- Prefer modern built-in generics (`list[str]`, `dict[str, float]`, `X | None`) over legacy `typing` aliases.
- Use **Pydantic v2** (`pydantic>=2.7`) for all data contracts, configuration validation models, active learning queue metadata, and API request/response schemas under `src/schemas/`.

## 2. Modular `src/` Layout
Every module must reside in its designated package:

- `src/data/` — Dataset ingestion, stratified splitting, preprocessing, and DVC data utilities.
- `src/models/` — Model definitions (`timm`), training loops, evaluation, and INT8 ONNX export.
- `src/serving/` — FastAPI inference service, ONNX Runtime session management, and Prometheus metrics.
- `src/active_learning/` — Uncertainty routing, Grad-CAM overlay generation, review queue management, and relabel merging.
- `src/schemas/` — Pydantic v2 data contracts and configuration schemas.
- `src/utils/` — Shared YAML configuration loader, structured logging (`loguru`), and cross-cutting helpers.

Do not place business logic inside notebooks, scripts at the repository root, or cross-contaminate training code with serving code (`src/serving/` must never import `torch` or `timm`).

## 3. Configuration Management
- **Zero hardcoded file paths or hyperparameters.**
- All paths, dataset class lists, split ratios, model architecture parameters, quantization settings, uncertainty thresholds, and serving parameters must be loaded from `configs/params.yaml` and validated via Pydantic schemas in `src/schemas/`.
- Keep secrets and environment-specific endpoints in environment variables (never committed to Git).

## 4. Testing, Linting & Verification
- **Every new module** added under `src/` requires corresponding unit tests under `tests/` mirroring the package layout (e.g., `src/data/splitter.py` -> `tests/data/test_splitter.py`).
- All code changes must pass both checks before completion:
  - `ruff check .` (zero errors)
  - `pytest -v` (all tests passing)
- Keep code formatted to the repository Ruff configuration (`line-length = 100`, `target-version = "py311"`).

## 5. Logging & Data Versioning
- Use `loguru` for structured application logging; avoid bare `print()` statements in `src/`.
- Track datasets, splits, and exported model artifacts through **DVC** rather than committing raw images or `.onnx` binaries to Git.
