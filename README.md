# `industrial-defect-mlops`

[![CI/CD Pipeline](https://github.com/SIRAJ-UL-HAQQ/industrial-defect-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/SIRAJ-UL-HAQQ/industrial-defect-mlops/actions/workflows/ci.yml)

Production-grade computer vision MLOps pipeline for automated **NEU-CLS 6-class steel surface defect inspection** (`crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete system design, data split contract, and 4-phase roadmap.

## Architecture

```mermaid
flowchart LR
    Raw["Raw NEU-CLS Data"] --> Split["Stratified Splitter (DVC)"]
    Split --> TrainSeed["train_seed (60%)"]
    Split --> Unlabeled["unlabeled_stream (20%)"]
    Split --> Val["val (10%)"]
    Split --> Test["test_holdout (10%)"]

    TrainSeed --> Train["convnext_atto Training + MLflow"]
    Val --> Train
    Train --> Export["FP32 ONNX Export + Parity Gate"]
    Export --> Quant["Static QDQ INT8 Quantization"]
    Val --> Quant
    Quant --> Eval["Holdout Evaluation + Promotion Gate"]
    Test --> Eval

    Quant --> Serve["FastAPI + ONNX Runtime (Micro-Batched)"]
    Serve --> Obs["Prometheus + Grafana"]
    Serve -->|"max softmax in [0.45, 0.65]"| Queue["Active Learning Review Queue"]
    Queue --> Merge["DVC Merge -> train_merged.csv"]
    Merge --> Train
```

## Tech Stack & Key Engineering Decisions

| Area | Choice | Rationale |
| :--- | :--- | :--- |
| **Dataset & Splits** | NEU-CLS (60 / 20 / 10 / 10 stratified CSV manifests) | Relative POSIX paths (`Path.as_posix()`) keep manifests cross-platform (Windows ↔ Linux/Colab) with zero image duplication. |
| **Backbone & Explainability** | `convnext_atto` (`timm`) + native PyTorch Grad-CAM | Selected after ablating `convnext_tiny` for edge-CPU latency; keeps identical `model.stages[-1]` Grad-CAM hooks while eliminating OpenCV/`ttach` bloat. |
| **Inference Runtime** | Static QDQ INT8 ONNX (`Entropy`, `per_channel`, `reduce_range`, `ORT_ENABLE_ALL`) | Shrinks model size by **71.86%** (`12.93 MB` → `3.64 MB`) with **0.0000** macro-F1 drop and **32.42 ms** single-image CPU p95 latency. |
| **Serving Isolation** | Multi-stage `Dockerfile` installing only `.[serve]` | Zero `torch`, `timm`, or `mlflow` dependencies in production containers; enforced automatically in GitHub Actions CI. |
| **Throughput** | `asyncio` dynamic micro-batching | Groups concurrent camera uploads (`max_batch_size: 8`, `batch_timeout_ms: 25`) inside a clean `lifespan`-managed worker task. |
| **Active Learning DAG** | Acyclic `merge_active_learning` -> `train_merged.csv` | Avoids DVC cycles against `prepare_splits` (`train_seed.csv`) while keeping human-relabeled samples reproducible and deduplicated. |
| **Observability** | Prometheus + auto-provisioned Grafana | Tracks `/predict` RPS, p50/p95/p99 latency, class distribution drift, active learning routing rate, and micro-batch sizes out of the box. |

## Benchmark Results

Verified on the untouched `test_holdout` split (`180` images, 30 per class) using [reports/evaluation_metrics.json](reports/evaluation_metrics.json) and [reports/quantization_report.json](reports/quantization_report.json).

| Metric | FP32 ONNX | INT8 ONNX (Static QDQ) | Promotion Gate | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Test Holdout Accuracy** | `0.9944` (99.44%) | `0.9944` (99.44%) | — | — |
| **Test Holdout Macro-F1** | `0.9944` | **`0.9944`** | `>= 0.90` | **PASS** |
| **Quantization Macro-F1 Drop** | — | **`0.0000`** | `<= 0.015` | **PASS** |
| **Model Size (MB)** | `12.93 MB` | **`3.64 MB`** (`-71.86%`) | — | — |
| **CPU Latency p50 (ms)** | `16.16 ms` | `21.65 ms` | — | — |
| **CPU Latency p95 (ms)** | `19.13 ms` | **`32.42 ms`** | `<= 100.0 ms` | **PASS** |
| **Locust Throughput (RPS)** | — | **`18.53 req/s`** (`0.00%` failures) | — | — |

### Quantization & Backbone Optimization Log

| Iteration | Configuration | Macro-F1 (Drop vs FP32) | Model Size | CPU p95 Latency | Gate Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `convnext_tiny` — Naive Static QDQ (MinMax, per-tensor) | `0.7949` (`0.1940` drop) | — | `151.25 ms` | **FAIL** (accuracy & latency) |
| 2 | `convnext_tiny` — Dynamic INT8 | `0.9944` (`-0.0056` drop) | `26.91 MB` (`-74.66%`) | `504.40 ms` | **FAIL** (latency regression) |
| **3 (Production)** | **`convnext_atto` — Static QDQ (`Entropy` + `per_channel` + `reduce_range` + `ORT_ENABLE_ALL`)** | **`0.9944` (`0.0000` drop)** | **`3.64 MB` (`-71.86%`)** | **`32.42 ms`** | **PASS** |

### Containerized Serving Benchmark (Locust)

Workload: `10` concurrent simulated factory cameras (`-u 10 -r 2 -t 60s`) against the containerized INT8 ONNX FastAPI service on local CPU.

| Requests | Failures | Throughput | p50 Latency | p95 Latency | p99 Latency | Dynamic Micro-Batching |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1,088` | `0.00%` | **`18.53 req/s`** | `310 ms` | `700 ms` | `940 ms` | `p50: 2.6–3.5`, `p95: 6.9–7.5` |

## Results & Observability

### Validation Confusion Matrix
![Validation Confusion Matrix](reports/confusion_matrix_val.png)

### Grad-CAM Defect Explainability (`convnext_atto`)
![Grad-CAM Defect Explainability](docs/assets/gradcam_examples.png)

### Live Grafana Serving & Drift Dashboard (Post-Locust)
![Grafana Serving and Drift Dashboard](docs/assets/grafana_dashboard.png)

## Quickstart

### 1. Local Development (Windows `.venv`, Python 3.13)
```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -e ".[train,serve,dev]"

# Verify code quality, unit/API tests, and DVC DAG
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\dvc.exe dag
```

### 2. Data Splitting & GPU Training (e.g., Google Colab)
```bash
pip install -e ".[train]"
python -m src.data.prepare_splits
python -m src.models.train --train-manifest data/manifests/train_seed.csv
python -m src.models.export_onnx
```

### 3. INT8 Quantization, Evaluation & Promotion Gate
```bash
python -m src.models.quantize --mode static --calibration-samples 64
python -m src.models.evaluate
python scripts/check_promotion_gate.py
```

### 4. Production Serving + Observability Stack (Docker Compose)
```bash
docker compose up --build
```
- **FastAPI Serving API & Swagger UI**: `http://localhost:8000/docs`
- **Prometheus Metrics**: `http://localhost:8000/metrics` and `http://localhost:9090`
- **Grafana Dashboard** (`admin` / `admin`, anonymous viewer enabled): `http://localhost:3000`

### 5. Load Testing (Locust)
```bash
locust -f load_tests/locustfile.py --host http://localhost:8000 --headless -u 10 -r 2 -t 60s
```

## Project Structure

```text
├── .github/workflows/ci.yml      # Lint, pytest, Docker isolation check, promotion gate
├── configs/params.yaml           # Single source of truth for paths, splits, and thresholds
├── docs/
│   ├── ARCHITECTURE.md           # Detailed system architecture and roadmap
│   └── assets/                   # Grad-CAM and Grafana dashboard evidence
├── load_tests/locustfile.py      # Concurrent factory camera load test
├── monitoring/                   # Prometheus config + auto-provisioned Grafana dashboard
├── reports/                      # Evaluation metrics, quantization report, confusion matrix
├── scripts/check_promotion_gate.py
├── src/
│   ├── active_learning/          # Thread-safe review queue + DVC merge CLI
│   ├── data/                     # Stratified dataset splitting
│   ├── models/                   # Dataset, ConvNeXt training, Grad-CAM, ONNX export/quantize/eval
│   ├── schemas/                  # Pydantic v2 config & API contracts
│   ├── serving/                  # Async micro-batched FastAPI service (no torch/timm)
│   └── utils/                    # Shared pure NumPy/Pillow preprocessing
├── tests/                        # Unit, smoke, API, quantization, and gate tests
├── Dockerfile                    # Multi-stage serving-only image (non-root appuser)
├── docker-compose.yml            # defect-api + prometheus + grafana stack
└── dvc.yaml                      # Reproducible acyclic ML pipeline DAG
```
