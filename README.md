# `industrial-defect-mlops`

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

    TrainSeed --> Train["convnext_tiny Training + MLflow"]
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
| **Backbone & Explainability** | `convnext_tiny` (`timm`) + native PyTorch Grad-CAM | High accuracy-to-compute ratio for subtle surface defects; native forward/backward hooks eliminate OpenCV/`ttach` bloat and guarantee hook cleanup. |
| **Inference Runtime** | Static QDQ INT8 ONNX + `onnxruntime` CPU | Shrinks model footprint and accelerates CPU inference while enforcing a strict promotion gate on accuracy drop (`<= 0.015` macro-F1). |
| **Serving Isolation** | Multi-stage `Dockerfile` installing only `.[serve]` | Zero `torch`, `timm`, or `mlflow` dependencies in production containers; enforced automatically in GitHub Actions CI. |
| **Throughput** | `asyncio` dynamic micro-batching | Groups concurrent camera uploads (`max_batch_size: 8`, `batch_timeout_ms: 25`) inside a clean `lifespan`-managed worker task. |
| **Active Learning DAG** | Acyclic `merge_active_learning` -> `train_merged.csv` | Avoids DVC cycles against `prepare_splits` (`train_seed.csv`) while keeping human-relabeled samples reproducible and deduplicated. |
| **Observability** | Prometheus + auto-provisioned Grafana | Tracks `/predict` RPS, p50/p95/p99 latency, class distribution drift, active learning routing rate, and micro-batch sizes out of the box. |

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
locust -f load_tests/locustfile.py --host http://localhost:8000
```

## Benchmark Results

| Metric | FP32 ONNX | INT8 ONNX (Static QDQ) | Promotion Gate |
| :--- | :---: | :---: | :---: |
| **Test Holdout Accuracy** | TBD (run Colab training + evaluate.py) | TBD (run Colab training + evaluate.py) | — |
| **Test Holdout Macro-F1** | TBD (run Colab training + evaluate.py) | TBD (run Colab training + evaluate.py) | `>= 0.90` |
| **Quantization Macro-F1 Drop** | — | TBD (run Colab training + evaluate.py) | `<= 0.015` |
| **Model Size (MB)** | TBD (run Colab training + evaluate.py) | TBD (run Colab training + evaluate.py) | — |
| **CPU Latency p50 (ms)** | TBD (run Colab training + evaluate.py) | TBD (run Colab training + evaluate.py) | — |
| **CPU Latency p95 (ms)** | TBD (run Colab training + evaluate.py) | TBD (run Colab training + evaluate.py) | `<= 100.0 ms` |
| **Locust Throughput (RPS)** | — | TBD (run Locust against Docker Compose) | — |

## Project Structure

```text
├── .github/workflows/ci.yml      # Lint, pytest, Docker isolation check, promotion gate
├── configs/params.yaml           # Single source of truth for paths, splits, and thresholds
├── docs/ARCHITECTURE.md          # Detailed system architecture and roadmap
├── load_tests/locustfile.py      # Concurrent factory camera load test
├── monitoring/                   # Prometheus config + auto-provisioned Grafana dashboard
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
