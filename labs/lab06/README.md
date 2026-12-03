# LAB06 — Sequence Modeling & Time Series Preparation

**Module 6 · Session 18 · 150 minutes**

[Open the notebook](lab06_sequence_modeling_time_series_preparation.ipynb)

This lesson prepares one synthetic daily shipment-volume time series for sequence models. It focuses on data preparation, not neural network training.

| Section | Topic | Minutes |
|---|---|---:|
| 01 | Sequential Data & Time Series | 15 |
| 02 | Sequence Length, Lookback & Forecast Horizon | 20 |
| 03 | Sliding Window & Input/Output Design | 25 |
| 04 | Chronological Split & Temporal Leakage | 25 |
| 05 | Univariate/Multivariate Data & Temporal Scaling | 20 |
| 06 | Sequence Dataset & DataLoaders | 35 |
| 07 | Student Checkpoint | 10 |
| | **Total** | **150** |

## Setup

From the repository root, use the existing Python 3.11 and uv environment.

```bash
uv sync --locked --extra cpu
uv run --extra cpu jupyter lab
```

The existing CUDA profile also works; no GPU or external dataset is required for this lesson. See the [repository README](../../README.md). Open the notebook and run cells in order.

## Applied example

- 240 synthetic daily observations, chronologically split into 144/48/48 rows.
- Historical shipment counts and active vehicle counts.
- Univariate and multivariate inputs, with shipment count as the single target feature.
- Lookback 14, direct forecast horizon 3, stride 1.
- Separate feature and target scalers fitted only on raw training observations.
- Rolling-origin windows assigned by their complete target intervals; boundary-crossing target windows are excluded.
- 128 training, 46 validation and 46 test windows.
- Batch-first tensors: input (B,14,2), target (B,3,1).
- Custom SequenceDataset, TensorDataset and DataLoaders.

Validation/test windows may include previously observed history. This represents rolling-origin forecasting, not fixed-origin forecasting with access to future observations. Training windows are shuffled only under the assumption that windows are independent model inputs, not a stateful batch stream.

## Learning outcomes

Explain sequential data and time series, construct sliding windows, distinguish lookback from forecast horizon, prevent temporal leakage, apply train-only scaling, and prepare sequence batches for later modeling.

Notebook explanations are in Turkish; code identifiers and comments are in English. Synthetic data are not real logistics measurements. No forecasting model is trained or evaluated in this lesson.
