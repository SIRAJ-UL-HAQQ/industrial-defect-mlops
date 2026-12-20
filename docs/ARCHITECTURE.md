# System Architecture — `industrial-defect-mlops`

## 1. System Overview

`industrial-defect-mlops` is a production-grade computer vision MLOps repository for automated **NEU-CLS 6-class steel surface defect inspection**:

- `crazing`
- `inclusion`
- `patches`
- `pitted_surface`
- `rolled-in_scale`
- `scratches`

The system trains a **`convnext_atto`** backbone (`timm`) in PyTorch (selected over `convnext_tiny` after quantization and edge-CPU latency ablation; see `README.md`), tracks experiments and metrics with **MLflow**, generates **Grad-CAM** explainability overlays, and exports the validated model to **INT8-quantized ONNX** for low-latency CPU/edge inference. Production serving uses **FastAPI** backed by **ONNX Runtime** (with zero PyTorch runtime dependency), instrumented with **Prometheus** metrics and load-tested with **Locust**.

```mermaid
flowchart LR
    Raw["Raw NEU-CLS Data"] --> Split["Stratified Splitter (DVC)"]
    Split --> TrainSeed["train_seed (60%)"]
    Split --> Unlabeled["unlabeled_stream (20%)"]
    Split --> Val["val (10%)"]
    Split --> Test["test_holdout (10%)"]

    TrainSeed --> Train["convnext_atto Training (PyTorch / timm)"]
    Val --> Train
    Train --> MLflow["MLflow Tracking & Registry"]
    Train --> Export["ONNX Export + INT8 Quantization"]
    Test --> Eval["Holdout Evaluation Gate"]
    Export --> Eval

    Export --> Serve["FastAPI + ONNX Runtime"]
    Serve --> Metrics["Prometheus Metrics"]
    Unlabeled --> Serve

    Serve -->|"max softmax in [0.45, 0.65]"| Queue["data/review_queue/ (JSON metadata + Grad-CAM)"]
    Queue --> HITL["Human Review & Relabeling"]
    HITL --> Merge["Merge into data/train_seed/"]
    Merge --> DVC["DVC Versioning (dvc add / dvc repro)"]
    DVC --> Train
```

## 2. Data Split Strategy

All raw NEU-CLS images are partitioned using a deterministic stratified split (seed and ratios configured in `configs/params.yaml`):

| Split | Ratio | Directory | Purpose |
| :--- | :---: | :--- | :--- |
| `train_seed` | 60% | `data/train_seed/` | Initial labeled training corpus; grows as reviewed active learning samples are merged. |
| `unlabeled_stream` | 20% | `data/unlabeled_stream/` | Simulated production image stream fed through the serving API to exercise active learning. |
| `val` | 10% | `data/val/` | Hyperparameter tuning, checkpoint selection, early stopping, and INT8 quantization calibration. |
| `test_holdout` | 10% | `data/test_holdout/` | Strictly untouched benchmark dataset used to compare model versions across active learning rounds. |

Raw datasets, splits, and `.onnx` model binaries are excluded from Git and versioned via **DVC**.

## 3. Closed-Loop Active Learning Flow

To continuously improve defect classification accuracy on ambiguous steel surface patterns without manual labeling of high-confidence frames:

1. **Inference & Uncertainty Scoring**:
   - The FastAPI service executes the INT8 ONNX model and computes class softmax probabilities.
   - Predictions whose **maximum softmax probability falls between `0.45` and `0.65`** (inclusive, configured in `configs/params.yaml`) are flagged as uncertain.
2. **Routing to Review Queue**:
   - Flagged inputs are written to `data/review_queue/` along with:
     - Structured JSON metadata (validated via Pydantic v2 in `src/schemas/`): image ID, predicted class, full probability vector, max confidence, model version, and UTC timestamp.
     - **Grad-CAM visual overlays** highlighting the image regions driving the uncertain prediction.
3. **Human-in-the-Loop (HITL) Review & Relabeling**:
   - Domain inspectors examine queued images alongside Grad-CAM heatmaps and confirm or correct the ground-truth defect class.
4. **Merge & DVC-Tracked Retraining**:
   - Approved samples are merged into `data/train_seed/`.
   - Dataset updates are tracked with DVC (`dvc add` / `dvc repro`), triggering a reproducible retraining cycle evaluated against the unchanged `test_holdout` split and logged to MLflow before promoting a new INT8 ONNX model.

## 4. 4-Phase Milestone Roadmap

| Phase | Scope | Key Deliverables |
| :--- | :--- | :--- |
| **Phase 1** | Foundation, Config Schemas, Stratified Data Splitting & DVC Pipeline | `configs/params.yaml`, Pydantic v2 config/data schemas (`src/schemas/`), YAML loader & `loguru` setup (`src/utils/`), stratified splitter (`src/data/`), DVC pipeline stages, unit tests. |
| **Phase 2** | `convnext_atto` Training, MLflow Tracking, Grad-CAM & INT8 ONNX Export | `src/models/` training & evaluation pipeline, MLflow logging, Grad-CAM generator, INT8 ONNX export & parity checks against `val`/`test_holdout`. |
| **Phase 3** | Production FastAPI Serving, ONNX Runtime, Prometheus Metrics & Locust Load Testing | `src/serving/` FastAPI app backed by `onnxruntime`, Pydantic request/response contracts, Prometheus instrumentation, Dockerfile, `load_tests/locustfile.py` benchmarks. |
| **Phase 4** | Closed-Loop Active Learning Queue, Relabeling Merge & Automated Retraining Validation | `src/active_learning/` uncertainty router (`[0.45, 0.65]`), review queue writer with metadata & Grad-CAM overlays, relabel merge utility into `data/train_seed/`, DVC-tracked retraining & holdout regression validation. |
