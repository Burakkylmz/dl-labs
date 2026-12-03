# LAB02 — PyTorch Fundamentals & Automatic Differentiation

**Module 2 · Session 14 · 150 minutes**

[Open the notebook](lab02_pytorch_fundamentals_autograd.ipynb)

This lesson follows [LAB01](../lab01/lab01_deep_learning_fundamentals.ipynb). It focuses on practical PyTorch fundamentals rather than repeating the introductory classification project.

| Section | Topic | Minutes |
|---|---|---:|
| 01 | Deep Learning Ecosystem & PyTorch Architecture | 10 |
| 02 | Tensor Dimensions, Shapes, Data Types & Operations | 30 |
| 03 | CPU & GPU Tensor Operations | 15 |
| 04 | Automatic Differentiation, Autograd & Computational Graph | 35 |
| 05 | Neural Network Layers & nn.Module | 20 |
| 06 | Loss Functions, Optimizers & Applied Regression | 30 |
| 07 | Student Checkpoint | 10 |
| | **Total** | **150** |

## Setup

Use the existing repository environment (Python 3.11, uv). From the repository root:

```bash
uv sync --locked --extra cpu
uv run --extra cpu jupyter lab
```

If you have a compatible NVIDIA GPU, use the CUDA profile instead:

```bash
uv sync --locked --extra cuda
uv run --extra cuda jupyter lab
```

See the [repository README](../../README.md) for environment details. Open the notebook and run cells from top to bottom. CUDA examples are optional; the notebook runs on CPU when CUDA is unavailable. No external dataset is required.

## Learning outcomes

- Create, reshape, index and manipulate tensors; explain shape, rank, dtype and broadcasting.
- Move tensors between CPU and CUDA when available.
- Explain computational graphs, chain rule, gradient accumulation, no_grad and detach.
- Define neural network layers and custom nn.Module classes.
- Choose appropriate loss functions and explain SGD and Adam updates.
- Train and inspect a small synthetic regression model.

Notebook explanations are in Turkish; code uses English identifiers. All examples are educational and use small generated data. No production performance claim is made.
