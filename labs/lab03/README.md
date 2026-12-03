# LAB03 — Neural Network Training & Training Loops

**Module 3 · Session 15 · 150 minutes**

[Open the notebook](lab03_neural_network_training_loops.ipynb)

This lesson follows [LAB01](../lab01/lab01_deep_learning_fundamentals.ipynb) and [LAB02](../lab02/lab02_pytorch_fundamentals_autograd.ipynb). It uses one small synthetic nonlinear regression problem to teach the complete mini-batch training and validation workflow.

| Section | Topic | Minutes |
|---|---|---:|
| 01 | Deep Learning Training Pipeline | 10 |
| 02 | Dataset, DataLoader & Mini-Batch Training | 30 |
| 03 | Model, Device & Learning Rate | 20 |
| 04 | Forward, Loss, Backpropagation & Optimizer Step | 25 |
| 05 | Training & Evaluation Mode, Validation Loop | 20 |
| 06 | Complete Training Loop & Learning Curves | 25 |
| 07 | Model Checkpointing | 15 |
| 08 | Student Checkpoint | 5 |
| | **Total** | **150** |

## Setup

From the repository root, use the existing Python 3.11 and uv environment.

```bash
uv sync --locked --extra cpu
uv run --extra cpu jupyter lab
```

For a compatible NVIDIA GPU, use the CUDA profile instead:

```bash
uv sync --locked --extra cuda
uv run --extra cuda jupyter lab
```

See the [repository README](../../README.md) for setup details. Open the notebook and run the cells in order. The lesson works with CPU or CUDA and requires no external dataset. Checkpoints are saved to a temporary local directory, not the repository.

## Learning outcomes

- Implement a Dataset and batch it with DataLoader.
- Explain epoch, batch size, iteration and incomplete final batches.
- Move model and batches to the same device.
- Explain forward pass, loss, backward and optimizer update.
- Distinguish train/eval mode and no_grad.
- Implement sample-weighted training and validation loops.
- Interpret online and fixed-state learning curves.
- Save, load and prepare to resume a model checkpoint.

Notebook explanations are in Turkish and identifiers are in English. The energy scores are generated for teaching; they are not real measurements. Validation is used to illustrate training behavior and checkpoint selection, not to claim independent test or production performance.
