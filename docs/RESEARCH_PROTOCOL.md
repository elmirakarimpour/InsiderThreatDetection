# Research Protocol

## 1. Non-negotiable principles

- The anomaly detector is trained without attack/normal labels.
- The primary representation is temporal and user-aware.
- BiLSTM is the primary sequence architecture.
- Ground-truth labels are reserved for evaluation and error analysis.
- Any supervised threshold selection must be explicitly identified as supervised calibration, not unsupervised learning.

## 2. Data separation

1. Audit raw files without modifying them.
2. Define a chronological split protocol before fitting transformations.
3. Fit imputers, encoders, scalers, feature selectors, and statistical baselines on training data only.
4. Apply the fitted transformations to validation and test data.
5. Do not compute global statistics (for example, medians) over the complete dataset before splitting.
6. Keep labels in a separate evaluation object/table. Do not pass labels to the model trainer.

## 3. Sequence protocol

- Sort each user's records by timestamp.
- Build sequences independently per user.
- Record the end timestamp of every sequence.
- Define clearly whether validation/test windows may use historical observations from the preceding split. This can be valid in a causal deployment simulation, but must be documented.
- Overlapping windows are statistically dependent. Do not treat them as independent observations in confidence intervals or significance tests without justification.

## 4. Threshold protocol

Preferred initial protocol: choose a threshold from validation anomaly scores without using validation labels (for example, a fixed quantile). Report the quantile and resulting alert rate.

If a label-informed threshold is also studied, call it supervised calibration, report it separately, and never describe the full system as entirely label-free.

## 5. Model development sequence

1. Establish a BiLSTM autoencoder baseline.
2. Validate the complete data-to-score path.
3. Add DEC as a separate ablation.
4. Add user-context / contrastive objectives only after defining positive and negative pairs, including repeated windows from the same user and unseen users.
5. Add temporal evidence only as a separately evaluated component.
6. Compare all models with identical data splits and transparent compute budgets.

## 6. Required experiment record

Every run should record:
- Git commit and branch
- dataset version and file manifest (never the dataset itself)
- configuration and random seed
- Python and library versions
- split boundaries
- feature list and preprocessing fit scope
- model architecture and training budget
- threshold protocol
- metrics and uncertainty-estimation method
