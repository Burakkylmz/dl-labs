# LAB01 — Deep Learning Fundamentals & Neural Networks

**Module 1 · Session 13 · 150 minutes**

[Open the notebook](lab01_deep_learning_fundamentals.ipynb)

An introductory, hands-on lesson covering artificial neurons, activation functions, multilayer perceptrons, forward propagation, loss, gradient descent and backpropagation. The final exercise builds a small PyTorch classifier for shipment delay prediction. Notebook explanations are in Turkish; code uses English identifiers.

## Lesson schedule

| Section | Topic | Minutes |
|---|---|---:|
| 01 | Deep Learning, ML vs DL, ANN | 10 |
| 02 | Artificial Neuron, Perceptron, Weights & Biases | 20 |
| 03 | Activation Functions | 15 |
| 04 | Feedforward, MLP, Forward Propagation | 20 |
| 05 | Loss Functions | 15 |
| 06 | Gradient Descent & Backpropagation | 20 |
| 07 | Applied PyTorch Classification | 40 |
| 08 | Model Evaluation & Student Checkpoint | 10 |
| | **Total** | **150** |

## Setup

From the repository root, use the existing Python 3.11 and uv environment.

```bash
uv sync --locked --extra cpu
uv run --extra cpu jupyter lab
```

For a compatible NVIDIA GPU, use the CUDA profile instead of the CPU profile:

```bash
uv sync --locked --extra cuda
uv run --extra cuda jupyter lab
```

Open `labs/lab01/lab01_deep_learning_fundamentals.ipynb` and run cells in order. See the [repository README](../../README.md) for environment and dataset setup details.

## Data and practice

The notebook defaults to explicitly labelled synthetic shipment data so that students can run the entire lesson without downloading a dataset. Synthetic results are for learning, not real operational performance.

For the original [E-Commerce Shipping Data](https://www.kaggle.com/datasets/prachi13/customer-analytics), place `Train.csv` at `data/ecommerce_shipping/Train.csv` as described in the repository README. Verify permission for the intended use and follow the dataset setup instructions before setting `use_real_dataset = True`. License and redistribution terms are unverified; the dataset is not distributed with this repository. The real final test cell is disabled by default and is enabled only for an authorized final evaluation.

The positive class is 1 (Late Delivery); 0 means On-time Delivery. The application uses the configured seven features, a stratified 70/15/15 split, train-only fitted preprocessing, an MLP with ReLU hidden layers and a single output logit, BCEWithLogitsLoss, SGD, mini-batch training and fixed-state learning curves. Configuration defaults are educational, not tuned. Evaluation uses the configured threshold, basic classification metrics and a confusion matrix. No production-readiness claim is made.

## Learning outcomes

By the end of the lesson, you should be able to calculate a neuron's output, explain nonlinear activation, trace an MLP forward pass, count trainable parameters, explain the training loop, train a small PyTorch model and interpret learning curves and classification errors.
