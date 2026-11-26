# Insider Threat Detection

An unsupervised learning framework for detecting potential insider threats through behavioral sequence modeling and anomaly detection using Bidirectional Long Short-Term Memory (BiLSTM) Autoencoders.

## Overview

Insider threats are among the challenging security risks faced by organizations because malicious activities may originate from individuals who already have legitimate access to organizational systems and resources.

This research project aims to develop an unsupervised deep learning framework to identify potentially anomalous user behaviors by learning patterns from historical activity sequences.

The primary approach is based on a **Bidirectional Long Short-Term Memory (BiLSTM) Autoencoder**, which learns representations of behavioral patterns and identifies deviations through reconstruction errors.

The framework is designed to support a systematic research process, including data validation, preprocessing, behavioral feature engineering, temporal sequence construction, model training, and anomaly evaluation.

## Research Objectives

The main objectives of this project are:

- Develop an unsupervised approach to insider threat detection.
- Model user behavioral patterns using temporal sequences.
- Implement a BiLSTM-based Autoencoder for anomaly detection.
- Investigate behavioral deviations without relying on attack labels during model training.
- Establish a reproducible experimental pipeline.
- Evaluate detection performance using appropriate metrics.
- Explore advanced approaches to improve detection effectiveness and reliability.

## Core Methodology

The initial research baseline consists of the following stages:

1. **Data Ingestion:** Loading and organizing raw activity data.
2. **Data Validation:** Checking data integrity, missing values, and structural consistency.
3. **Feature Engineering:** Extracting relevant behavioral characteristics.
4. **Preprocessing:** Preparing numerical features while preventing data leakage.
5. **Temporal Sequence Construction:** Creating chronological behavioral sequences for individual users.
6. **Unsupervised Model Training:** Training a BiLSTM Autoencoder using training sequences without attack labels.
7. **Anomaly Scoring:** Measuring reconstruction errors to identify unusual behavioral patterns.
8. **Threshold Selection:** Establishing an anomaly detection threshold using an unsupervised validation strategy.
9. **Evaluation:** Assessing detection performance using labeled data strictly for evaluation.

## Project Structure

```text
InsiderThreatDetection/
├── configs/
│   └── default.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── external/
├── docs/
│   ├── RESEARCH_PROTOCOL.md
│   ├── DATASET_ONBOARDING.md
│   └── GIT_WORKFLOW.md
├── scripts/
│   └── check_environment.py
├── src/
│   └── insider_threat_detection/
│       ├── data/
│       │   ├── ingestion.py
│       │   ├── validation.py
│       │   ├── feature_engineering.py
│       │   ├── preprocessing.py
│       │   ├── splitting.py
│       │   └── sequences.py
│       ├── models/
│       │   └── bilstm_autoencoder.py
│       ├── training/
│       │   └── unsupervised.py
│       └── evaluation/
│           ├── metrics.py
│           └── thresholds.py
├── tests/
├── .gitignore
├── README.md
├── requirements.txt
└── pyproject.toml
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/InsiderThreatDetection.git
cd InsiderThreatDetection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**
```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Dataset

The raw dataset is not included in this repository.

Place the dataset files in the following directory:

```text
data/raw/
```

Dataset-specific ingestion, validation, and feature engineering procedures will be documented as the research pipeline develops.

For additional information, see:

- `docs/DATASET_ONBOARDING.md`
- `docs/RESEARCH_PROTOCOL.md`

## Running Tests

To execute the project tests:

```bash
pytest
```

## Research Principles

The development of this project follows these principles:

- **Unsupervised Learning:** Attack labels are excluded from the model training process.
- **Temporal Modeling:** User activities are analyzed as chronological behavioral sequences.
- **Data Leakage Prevention:** Preprocessing parameters are learned from training data only.
- **Reproducibility:** Experiments use documented configurations and controlled random seeds.
- **Modularity:** Each research component is implemented in a separate, maintainable module.
- **Clean Code:** Code organization, readability, testability, and maintainability are prioritized.

## Current Development Status

The repository currently provides the initial research foundation, including:

- A modular project structure.
- A BiLSTM Autoencoder baseline.
- Unsupervised training functionality.
- Feature preprocessing and chronological splitting components.
- User-level temporal sequence construction.
- Anomaly scoring and threshold selection.
- Initial automated tests.

Dataset-specific processing and advanced research components are planned for subsequent development.

## Future Research Directions

Potential extensions include:

- Deep Embedded Clustering (DEC).
- Contrastive Learning.
- User-specific behavioral representations.
- Behavioral novelty detection.
- Temporal behavioral drift analysis.
- Explainable anomaly detection.
- Comprehensive ablation studies and statistical evaluation.

These extensions will be investigated and integrated incrementally.

## Disclaimer

This repository is an ongoing research project. The current implementation represents an initial experimental foundation and should not be considered a complete or production-ready insider threat detection system.
