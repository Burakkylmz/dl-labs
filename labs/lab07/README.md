# LAB07 — Recurrent Neural Networks, LSTM & GRU

**Module 7 · Session 19 · 150 minutes**

[Open the notebook](lab07_rnn_lstm_gru.ipynb)

This lesson builds on [LAB06](../lab06/lab06_sequence_modeling_time_series_preparation.ipynb). It teaches recurrent states, gated cells and sequence-to-one forecasting through one synthetic logistics example.

| Section | Topic | Minutes |
|---|---|---:|
| 01 | RNN, Sequential Memory & Hidden State | 25 |
| 02 | RNN Limitations & Vanishing Gradients | 15 |
| 03 | LSTM Cell Architecture & Gates | 25 |
| 04 | GRU & LSTM vs GRU | 20 |
| 05 | PyTorch Recurrent Layers & Sequence-to-One | 20 |
| 06 | Applied Lab — Shipment Volume Forecasting | 35 |
| 07 | Student Checkpoint | 10 |
| | **Total** | **150** |

## Setup

Use the existing Python 3.11 and uv environment from the repository root.

```bash
uv sync --locked --extra cpu
uv run --extra cpu jupyter lab
```

For a compatible NVIDIA GPU, use the existing CUDA profile instead:

```bash
uv sync --locked --extra cuda
uv run --extra cuda jupyter lab
```

See the [repository README](../../README.md). Run cells in order. No external dataset is required.

## Applied example

Recreate LAB06's 240 synthetic daily observations using the same generator and seed. Use a 14-day lookback and a one-day horizon, two historical input features and one shipment-count target. Fit scalers on chronological training observations only. Obtain 130 training, 48 validation and 48 test windows.

Compare single-layer unidirectional RNN, LSTM and GRU models (hidden size 16, Adam, batch size 16, 30 epochs). Restore each best validation state and report original-scale MAE and RMSE with a persistence reference. Final test results use rolling-origin forecasting with observed history, not fixed-origin 48-day forecasting. Identical hidden sizes do not imply identical parameter counts.

## Learning outcomes

- Explain recurrent hidden state, sequential memory and vanishing gradients.
- Describe LSTM cell state, forget/input/output gates and GRU reset/update gates.
- Use PyTorch recurrent layers and interpret output and state shapes.
- Implement sequence-to-one prediction and compare recurrent models with a simple baseline.

Notebook explanations are in Turkish; identifiers and code comments are in English. Synthetic results are for teaching and do not establish production forecasting performance or general architecture superiority.
