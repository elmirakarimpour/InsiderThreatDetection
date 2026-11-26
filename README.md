# Insider Threat Detection

An unsupervised, sequence-based insider threat detection research project built around a Bidirectional Long Short-Term Memory (BiLSTM) architecture.

## Research principles

1. **Unsupervised model training:** attack/normal labels must not be used to fit the anomaly detector.
2. **Temporal behaviour modelling:** the primary model learns patterns from ordered user-activity sequences using BiLSTM.
3. **Leakage prevention:** preprocessing parameters are fitted on training data only.
4. **Reproducibility:** experiments must record configuration, random seed, data version, and software versions.
5. **Evidence before complexity:** new objectives (DEC, contrastive learning, user context, and temporal evidence) are added only after the baseline is tested.

## Current project status

This repository is a clean project foundation. It is not yet a reproduction of the previous repository and it does not include the dataset. Dataset-specific ingestion and feature engineering will be implemented after the dataset is placed in `data/raw/` and its schema is inspected.

## Architecture

```text
Raw dataset (user supplied; not committed)
        |
        v
Data validation and ingestion
        |
        v
Behavioural feature engineering
        |
        v
Chronological train / validation / test split
        |
        +---- Fit preprocessing on TRAIN only
        |          |
        |          v
        |     Transform all splits
        |
        v
Per-user temporal sequence construction
        |
        v
BiLSTM Autoencoder (unsupervised training)
        |
        v
Anomaly scores
        |
        +---- Validation: threshold calibration / model selection
        |
        v
Test: final evaluation using labels only
```

## Repository layout

- `configs/`: experiment configuration.
- `data/`: local dataset folders (ignored by Git).
- `docs/`: research protocol, dataset onboarding, and Git workflow.
- `scripts/`: explicit command-line entry points.
- `src/insider_threat_detection/data/`: ingestion, validation, feature engineering, preprocessing, and sequences.
- `src/insider_threat_detection/models/`: neural network architectures.
- `src/insider_threat_detection/training/`: unsupervised training.
- `src/insider_threat_detection/evaluation/`: metrics and threshold utilities.
- `tests/`: automated tests.

## Setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Run tests

```bash
pytest
```

The tests use small synthetic examples. They do not claim that the full research pipeline has been validated against the real dataset.

## Dataset

Place the dataset under `data/raw/`. Do not commit raw data, processed data, model checkpoints, or personally identifiable information. See [docs/DATASET_ONBOARDING.md](docs/DATASET_ONBOARDING.md).

## Research protocol

Read [docs/RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md) before implementing experiments. In particular, labels must remain outside the unsupervised training interface.

## Development workflow

See [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md) for the recommended `main` and improvement-branch workflow.

## Important limitations

- The current foundation contains a minimal BiLSTM autoencoder and reusable data utilities.
- CERT-specific parsing, feature definitions, user metadata handling, DEC, contrastive learning, and final experiment orchestration are intentionally not implemented until the uploaded dataset and its schema are audited.
- No performance result is claimed by this repository foundation.
