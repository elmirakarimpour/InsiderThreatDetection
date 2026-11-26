# Dataset Onboarding

The dataset is intentionally not included in this repository.

## Before processing

1. Put the raw dataset files in `data/raw/`.
2. Preserve original filenames and source files.
3. Do not upload raw data to GitHub.
4. Create a file inventory: filename, size, row count, columns, date range, user identifier, and label availability.
5. Identify which files contain activity events, user metadata, and ground-truth incident labels.
6. Check timestamp formats, missing values, duplicate records, user ID consistency, and dataset version.

## Do not assume the schema

The previous implementation used CERT-style activity logs and user/incident metadata. The new implementation must not hard-code those assumptions until the uploaded files have been inspected.

## Label isolation

Ground-truth incident labels must be loaded through a separate evaluation-only path. They must not enter feature engineering, preprocessing fit, sequence model training, or unsupervised threshold calibration.

## First audit deliverable

Before writing dataset-specific transformations, produce:
- raw file inventory
- schema report for every file
- date and user coverage
- missingness and duplicate report
- label/incident mapping report
- proposed feature dictionary
