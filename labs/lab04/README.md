# LAB04 — Optimization, Regularization & Generalization

**Module 4 · Session 16 · 150 minutes**

[Open the notebook](lab04_optimization_regularization_generalization.ipynb)

This lesson builds on [LAB03](../lab03/lab03_neural_network_training_loops.ipynb). It combines small demonstrations with four controlled training experiments on one synthetic nonlinear regression problem.

| Section | Topic | Minutes |
|---|---|---:|
| 01 | Training Stability & Reproducibility | 10 |
| 02 | Gradient-Based Optimization, SGD, Adam & LR Scheduling | 20 |
| 03 | Vanishing/Exploding Gradients, Initialization & Clipping | 25 |
| 04 | Generalization, L1/L2, Dropout & Batch Normalization | 25 |
| 05 | Early Stopping & Experiment Monitoring | 15 |
| 06 | Applied Lab — Controlled Training Experiments | 45 |
| 07 | Student Checkpoint | 10 |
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

See the [repository README](../../README.md). Run notebook cells in order. No external dataset or extra dependency is required.

## Applied experiment

Compare SGD baseline, Adam baseline, Adam with an explicit L2 penalty and Adam with Dropout. All runs share the initial model state, data partitions, batch-order policy, learning-rate schedule, clipping rule and early-stopping rule. Record fixed-state training and validation MSE, online training MSE, learning rate and pre-clipping gradient norms. Restore the best validation state for each experiment.

The data are synthetic, and the comparison uses one seed and one data split. Validation is used for checkpoint selection, not independent test or production performance claims.

## Learning outcomes

- Explain SGD, Adam and learning-rate scheduling.
- Identify vanishing and exploding gradient behavior, initialization and clipping.
- Explain overfitting, L1/L2 penalties, Dropout and BatchNorm.
- Apply early stopping and restore the best observed model state.
- Compare training experiments using learning curves, gradient norms and learning rates.
- Explain the limitations of reproducibility and validation evidence.

Notebook explanations are in Turkish; code identifiers and comments are in English.
