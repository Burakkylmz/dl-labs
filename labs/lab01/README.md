# LAB01 — Deep Learning Fundamentals & Neural Networks

## Implementation Status

| Item | Status |
|---|---|
| Environment, Docker CPU/CUDA runtimes, configuration, dataset loading and feature contract | **Implemented and validated** in earlier repository steps (see the [root README](../../README.md)) |
| This document | Curriculum and implementation contract for LAB01 |
| Notebook [`lab01_deep_learning_fundamentals.ipynb`](lab01_deep_learning_fundamentals.ipynb) | **In progress.** Contains Sections 00–06 and the Section 07 milestones 07-A to 07-E (see the Section 07 row). The applied training of Section 06 was validated on 2026-12-01, and its metric history on the real dataset on 2026-12-02 (Local CUDA only). Applied training stays **blocked by default** |
| Section 00 — Environment & Dataset Readiness | **Implemented** (see its [validation scope](#section-00--environment--dataset-readiness)) |
| Section 01 — Deep Learning Introduction & ML vs DL | **Implemented** as Markdown only, with V01 and V02 (see its [implementation status](#section-01--deep-learning-introduction--ml-vs-dl)) |
| Section 02 — Artificial Neurons & Perceptron | **Implemented** with NumPy, Matplotlib and notebook assertions on synthetic data (see its [implementation status](#section-02--artificial-neurons--perceptron)) |
| Section 03 — Weights, Biases & Activation Functions | **Implemented** with NumPy, Matplotlib and notebook assertions on synthetic data (see its [implementation status](#section-03--weights-biases--activation-functions)) |
| Section 04 — Feedforward, MLP & Forward Propagation | **Implemented** with NumPy, Matplotlib, `torch.nn` layers on CPU and notebook assertions on synthetic data (see its [implementation status](#section-04--feedforward-mlp--forward-propagation)) |
| Section 05 — Loss, Gradient Descent & Backpropagation | **Implemented** with NumPy, Matplotlib, PyTorch autograd and SGD on CPU and notebook assertions on synthetic data (see its [implementation status](#section-05--loss-gradient-descent--backpropagation)) |
| Section 06 — Building a Neural Network with PyTorch | **Implemented.** Applied training validated on local CUDA, Docker CPU and Docker CUDA under a project-owner declaration; **blocked by default** by an authorization gate (see its [implementation status](#section-06--building-a-neural-network-with-pytorch)) |
| Sections 07–08 | **Section 07:** the 07-A Evaluation Foundation and the 07-B Learning Diagnostics (subsections 07.01–07.03) are accepted and closed; the 07-C Validation Classification Evaluation (subsections 07.04–07.07, V15) has its core accepted at source level but is not fully closed (F-VC-018, F-VC-019 and F-VC-020 were corrected in 07-F with targeted synthetic evidence and await independent review); the 07-D Probability Calibration (subsection 07.08, V19, Brier Score) was accepted and closed at the development/source-review level with synthetic evidence and documented deferred findings (integrated actual runtime NOT TESTED); the 07-E Protected Test Evaluation (subsection 07.09) was accepted at the independent source-review level (commit `1e833d8b9b7d3b24e59ff8f75ee0896e43a0f6ec`; integrated actual runtime NOT TESTED) and has never been run against the actual protected test partition; the 07-F Model Acceptance & Student Checkpoint (subsection 07.10) is implemented with targeted synthetic validation only and awaits independent source review. **SECTION 07 IMPLEMENTATION COMPLETE; SECTION 07 FINAL INTEGRATED ENGINEERING ACCEPTANCE PENDING.** **Section 08:** pending, not in the notebook yet |
| Curriculum revision for Section 07 (2026-12-01) | **Documentation only** (see the [Curriculum Revision Log](#curriculum-revision-log)) |
| Curriculum synchronization (2026-12-01) | Notebook text, one code comment and the V14 title and legend labels, the root README and a configuration comment follow the revision. The synchronization itself executed no notebook. Remaining differences are listed [here](#known-differences-outside-this-document) |
| Section 06 extension — fixed-state metric history | **Implemented** (2026-12-01) in the notebook. **Synthetic validation** completed in local CPU/CUDA and Docker CPU/CUDA. **Actual dataset runtime validation** completed on **Local CUDA only** (2026-12-02), accepted at report level. No actual extension runtime validation on Local CPU or Docker. **NB-41** and **NB-42** are ACCEPTED. See [Actual dataset runtime validation](#actual-dataset-runtime-validation--metric-history-local-cuda) and [Remaining validation](#remaining-validation) |
| Section 07 — Neural Network Evaluation & Learning Diagnostics, including test evaluation | **PARTIAL.** The 07-A Evaluation Foundation is **accepted and closed** (independent review of commit `d162185`). The 07-B Learning Diagnostics (07.01–07.03, V16 and V18) are **accepted and closed** (independent review of commit `50ef1a9`; see [Learning Diagnostics (07-B)](#learning-diagnostics-07-b)). The 07-C Validation Classification Evaluation (07.04–07.07 and V15) has its core **accepted at source level but is not fully closed** (F-VC-018, F-VC-019 and F-VC-020 were **corrected in 07-F** with targeted synthetic evidence and await independent review; see [Validation Classification Evaluation (07-C)](#validation-classification-evaluation-07-c)). The 07-D Probability Calibration (07.08, V19 and the Brier Score) was accepted and closed at the development/source-review level after independent review of commit `265bfbde9625af1b8793d234e654712b8d3b9859`, with synthetic evidence and documented deferred findings; integrated actual runtime remains NOT TESTED and no new final NB acceptance was assigned (see [Probability Calibration (07-D)](#probability-calibration-07-d)). The 07-E Protected Test Evaluation (07.09) was **accepted at the independent source-review level** (commit `1e833d8b9b7d3b24e59ff8f75ee0896e43a0f6ec`; targeted synthetic validation only; see [Protected Test Evaluation (07-E)](#protected-test-evaluation-07-e)). The 07-F Model Acceptance & Student Checkpoint (07.10) is **implemented** with targeted synthetic validation only and awaits independent source review (see [Model Acceptance & Student Checkpoint (07-F)](#model-acceptance--student-checkpoint-07-f)); no actual dataset run, no integrated runtime evidence. **SECTION 07 IMPLEMENTATION COMPLETE; SECTION 07 FINAL INTEGRATED ENGINEERING ACCEPTANCE PENDING.** Protected test evaluation has not been performed |
| Conventional ML baselines and experimental ML-versus-DL comparison | **Removed from scope** by the curriculum revision |
| Model results, training times, CPU/CUDA training comparisons | **Section 06 epoch-level losses, training and validation accuracy and single-run timings only** (the 2026-12-01 pipeline evidence and the 2026-12-02 metric-history runtime evidence, Local CUDA, instrumented). No classification metric from an actual run beyond the epoch accuracy (the 07-C metrics are validated on synthetic data only), no test result and no CPU/GPU benchmark exists |

Dataset facts in this document were observed during dataset qualification. Apart from the
Section 06 training evidence and the Section 06 metric-history runtime evidence, statements
about model behavior are plans, not observations.

## Overview

| Property | Value |
|---|---|
| Lab ID | LAB01 |
| Title | Deep Learning Fundamentals & Neural Networks |
| Module | Introduction to Deep Learning |
| Training Session | 13 |
| Duration | 160 minutes (including a 10-minute break) |
| Audience | Participants with prior Machine Learning knowledge |
| Domain | Logistics & Supply Chain |
| Business Problem | Shipment Delay Classification |
| Dataset | E-Commerce Shipping Data |
| Framework | PyTorch |
| Mathematical Implementation | NumPy |
| Model | Multilayer Perceptron (MLP) |
| Problem Type | Binary Classification |
| Difficulty | Introductory Deep Learning / Intermediate Machine Learning |

*Training Session 13* counts sessions of the overall program, continuing the earlier Machine
Learning training. *LAB01* is the numbering of this repository, which starts at 1. The two
numbers are independent.

No prior Deep Learning knowledge is assumed. The goal is to explain how and why a neural
network works, not only to obtain a working model.

**Delivery language:** in the planned notebook, teaching explanations are written in Turkish.
Code, comments, identifiers and technical terminology are in English.

## Learning Objectives

**Depth levels:**

- **Core:** practiced and checked during the session.
- **Awareness:** explained and compared, not implemented.

### Conceptual Objectives

| ID | Participants will be able to | Depth | Section |
|---|---|---|---|
| LO-01 | Explain the relationship between Artificial Intelligence, Machine Learning and Deep Learning | Core | 01 |
| LO-02 | Distinguish conventional Machine Learning from Deep Learning | Core | 01 |
| LO-03 | Explain when Deep Learning is useful and when simpler models may be preferable | Core | 01 |
| LO-04 | Describe how artificial neurons relate to biological neurons and where the analogy ends | Awareness | 02 |
| LO-05 | Describe the limitations of a single-layer perceptron | Core | 02 |
| LO-06 | Explain why nonlinear activation functions are required | Core | 03 |
| LO-07 | Describe Feedforward Neural Networks and Multilayer Perceptrons | Core | 04 |
| LO-08 | Distinguish CNN, RNN, LSTM and Transformer architectures conceptually | Awareness | 08 |

### Mathematical Objectives

| ID | Participants will be able to | Depth | Section |
|---|---|---|---|
| LO-09 | Explain the mathematical structure of an artificial neuron | Core | 02 |
| LO-10 | Calculate weighted sums and neuron outputs by hand | Core | 02 |
| LO-11 | Explain the roles of weights and biases | Core | 03 |
| LO-12 | Compare Step, Sigmoid, Tanh and ReLU activation functions | Core | 03 |
| LO-13 | Explain how a loss function measures prediction error | Core | 05 |
| LO-14 | Describe the purpose of Gradient Descent | Core | 05 |
| LO-15 | Explain Backpropagation and the role of the chain rule | Core (single neuron); Awareness (multilayer derivation) | 05 |
| LO-16 | Perform a simple manual parameter update | Core | 05 |

### Practical Objectives

| ID | Participants will be able to | Depth | Section |
|---|---|---|---|
| LO-17 | Perform a small forward propagation calculation with NumPy | Core | 04 |
| LO-18 | Use PyTorch tensors and automatic differentiation | Core | 05, 06 |
| LO-19 | Build a small binary classification neural network (guided) | Core | 06 |
| LO-20 | Read, run and explain a basic PyTorch training loop (guided) | Core | 06 |
| LO-21 | Explain epochs, batches and learning rate | Core | 05, 06 |

### Engineering Objectives

| ID | Participants will be able to | Depth | Section |
|---|---|---|---|
| LO-22 | Explain how tabular data is prepared for neural network training without data leakage | Core | 06 |
| LO-23 | Evaluate a neural network with classification metrics | Core | 07 |
| LO-24 | Diagnose the learning behavior and generalization of a neural network from its loss and accuracy histories | Core | 07 |
| LO-25 | Explain basic CPU and CUDA execution differences | Awareness | 00, 06 |

The 2026-12-01 curriculum revision changed the meaning of LO-24 and removed Section 07 from
LO-03 (see the [Curriculum Revision Log](#curriculum-revision-log)).

## Prerequisites

| Category | Expected knowledge |
|---|---|
| Python & Programming | Python fundamentals, functions, lists and dictionaries, NumPy arrays, Pandas DataFrames, basic Object-Oriented Programming |
| Mathematical Foundations | Scalars, vectors, matrices, matrix multiplication, basic functions, basic probability, a conceptual understanding of derivatives |
| Machine Learning Foundations | Supervised learning, classification, feature selection, train-validation-test separation, feature scaling, categorical encoding, Logistic Regression, Random Forest, classification metrics, data leakage |

Advanced calculus, advanced linear algebra and prior PyTorch experience are **not** required.
The necessary mathematics is introduced with small controlled examples. An NVIDIA GPU is not
required.

## Business Problem

**Shipment Delay Classification:** using operational features of a shipment, predict the
probability that it is delivered late.

Questions such a prediction could support in a logistics organization include shipment delay
risk identification, proactive customer communication, logistics exception management,
operational prioritization and service-level monitoring. These are motivating scenarios.
They are **not** validated capabilities of any model built in this lab.

> **Prediction-time assumption:** predictions are assumed to be made **before shipment
> dispatch**. The dataset does not independently prove that every selected feature is
> available at that moment. This is an explicit educational assumption.

## Dataset

| Property | Value |
|---|---|
| Dataset | E-Commerce Shipping Data |
| Source | Kaggle — [`prachi13/customer-analytics`](https://www.kaggle.com/datasets/prachi13/customer-analytics) |
| File | `Train.csv` |
| Local path | `data/ecommerce_shipping/Train.csv` |
| Rows | 10999 |
| Raw columns | 12 |
| Selected raw features | 7 |
| Missing values | 0 |
| Duplicate IDs | 0 |
| Exact duplicate rows | 0 |
| Target | `Reached.on.Time_Y.N` |
| Positive class | 1 |
| Negative class | 0 |

SHA-256 of the validated local file:

```text
dcdc3fd8f0507ec400174ef70d88d634321cc2ce8f4ea11bf4e8c847fdd325b3
```

The expected value is stored in [`config/settings.yaml`](../../config/settings.yaml) under
`dataset_integrity`, and Section 00 verifies the file against it before loading. Never update
it to make a different file pass.

A matching fingerprint shows that the file bytes are identical to the validated file. It does
not prove that the data or labels are correct, verify the license or guarantee that results
generalize.

The file is not in this repository and is not downloaded automatically. Follow
[Manual Placement](../../README.md#manual-placement) in the root README.

### Dataset Governance

- This is an educational dataset. It has **not** been verified to be production data.
- Its license and redistribution permission are **not verified**.
- The repository's [MIT License](../../LICENSE) covers the repository only. It does **not**
  apply to the dataset.
- The dataset is not committed to GitHub; each user obtains it manually.
- Terms of use must be verified separately before corporate training use.
- A matching file fingerprint is **not** a permission to use the data.
- The dataset was already used in the earlier Machine Learning training (`ml-labs`). Earlier
  use, a matching fingerprint and public availability are **not** evidence of permission.
- **Section 06 development (2026-12-01):** the code was first written without training on the
  real dataset, because no written basis was found in the repository. Later the same day the
  project owner **declared** a basis for using the dataset for **local and Docker development
  validation only**. The declaration was not independently verified; no license text or written
  permission was reviewed.
- **Section 06 metric-history validation (2026-12-02):** the project owner declared the use of
  the dataset for **one** Local CUDA execution of the notebook (one main training run and one
  controlled learning-rate experiment), as development validation of the metric history. The
  declaration was not independently verified. It covered **only** that completed execution and
  has been **consumed**. It is not extended to future training runs, to actual-dataset runtime
  validation of Section 07, to protected test inference, to corporate training or to
  redistribution.

| Authorization | Status |
|---|---|
| Dataset license | **UNVERIFIED** |
| Local and Docker development validation | **OWNER-DECLARED** (2026-12-01, not independently verified) |
| Section 06 metric-history Local CUDA validation (one execution) | **OWNER-DECLARED** (2026-12-02, not independently verified; consumed by the completed execution) |
| Corporate training authorization | **UNVERIFIED** |
| Redistribution authorization | **UNVERIFIED** |
| Applied model training in the committed notebook | **BLOCKED** by default |

The declarations cover only those validations. They do not authorize other users of this
repository, corporate training or redistribution. They must also not be assumed to cover later
real-data work: before any further real-data run, in particular for Section 07 or the
protected test evaluation, the scope must be confirmed again
(see [Open Decisions](#open-decisions-for-notebook-implementation)).

**Training authorization gate:** the notebook defines `s06_training_authorized = False` in
subsection 06.07. It exists only in memory and is deliberately **not** a `settings.yaml` key.
Setting it to `True` **verifies no license and grants no legal permission**; it only records
that the project owner states the use has been authorized. Do not enable it before that
authorization is actually confirmed: the owner then sets it in memory after the authorization
cell, and the notebook is never committed with `True`. The gate prevents unintended training;
it is not a security boundary. Training authorization does **not** authorize test evaluation,
which needs its own [default-deny opt-in](#test-evaluation-opt-in) (planned).

## Target Semantics

| Value | Meaning | Count | Percentage |
|---|---|---:|---:|
| 1 (positive class) | Late Delivery — did **NOT** reach on time | 6563 | 59.67% |
| 0 | On Time | 4436 | 40.33% |

Despite the column name `Reached.on.Time_Y.N`, the value `1` means **late**.

The classes are moderately imbalanced, and the positive class is the majority. Accuracy alone
is not a sufficient evaluation metric.

## Feature Selection Contract

The feature lists come from [`config/settings.yaml`](../../config/settings.yaml). The approved
membership of each list is enforced by [`src/config_loader.py`](../../src/config_loader.py).

| Type | Features (in `X` order) |
|---|---|
| Categorical | `Warehouse_block`, `Mode_of_Shipment`, `Product_importance` |
| Numerical | `Cost_of_the_Product`, `Prior_purchases`, `Discount_offered`, `Weight_in_gms` |

| Mandatory exclusion | Rationale |
|---|---|
| `ID` | Identifier; not a meaningful model input |
| `Customer_care_calls` | Prediction-time availability is not verified |
| `Customer_rating` | Potential post-outcome information |
| `Gender` | No documented operational justification; fairness risk |

Exclusion is a precaution. It does not claim that these columns lack predictive value or that
leakage is proven. The target is never part of the feature matrix.

**Mandatory interface:** the notebook must build `X` and `y` only through
`select_lab01_features()` in [`src/data_loading.py`](../../src/data_loading.py). Selecting
model inputs manually from the DataFrame would bypass the contract and is not allowed.

### Input Dimension

Dataset qualification observed 5 `Warehouse_block`, 3 `Mode_of_Shipment` and 3
`Product_importance` categories. With 4 numerical features, the expected width after
preprocessing is 5 + 3 + 3 + 4 = **15**, but only if:

- `OneHotEncoder` uses `drop=None`;
- every observed category is present in the training split;
- no other feature transformation is applied.

**The network input dimension must never be hard-coded**, neither as 7 nor as 15. It is read
from the shape of the preprocessed training matrix.

## Training Schedule

| Section | Topic | Duration |
|---|---|---:|
| 01 | Deep Learning Introduction & ML vs DL | 10 min |
| 02 | Artificial Neurons & Perceptron | 15 min |
| 03 | Weights, Biases & Activation Functions | 20 min |
| 04 | Feedforward, MLP & Forward Propagation | 20 min |
| 05 | Loss, Gradient Descent & Backpropagation | 25 min |
| — | Break | 10 min |
| 06 | Building a Neural Network with PyTorch | 25 min |
| 07 | Neural Network Evaluation & Learning Diagnostics | 25 min |
| 08 | CNN, RNN, LSTM & Transformer Overview | 10 min |
| **Total** | | **160 min** |

- This is 150 minutes of instruction plus a 10-minute break.
- **Section 00 is a pre-session checkpoint.** Environment installation, Docker image builds and
  dataset download are completed before the session and are not part of the 160 minutes.
- Core implementation is an **instructor-guided notebook walkthrough** over prepared cells.
  Participants are not expected to write the whole training pipeline from scratch.
- [Optional advanced sections](#optional-advanced-sections), independent practice and
  subsection 07.08 (supporting independent-study material) are outside the schedule.

> **Feasibility note:** the schedule is dense and has **not been timed in a live or rehearsal
> delivery**, including the revised Section 07. Sections 05, 06 and 07 carry the highest risk.
> Each section therefore separates a core path from supporting material. If time runs short,
> supporting material is shown briefly or moved to independent practice; mandatory topics are
> not dropped.

## Notebook Section Architecture

Notebook: [`lab01_deep_learning_fundamentals.ipynb`](lab01_deep_learning_fundamentals.ipynb).
It currently contains **Sections 00–06** and the Section 07-A Evaluation Foundation (a preliminary
engineering checkpoint, see [Evaluation Foundation (07-A)](#evaluation-foundation-07-a)); the
contracts for subsections 07.01–07.10 and Section 08 are plans. The
[Section 06 metric history](#fixed-state-metric-history) is implemented, validated on
synthetic data in four environments and, on the real dataset, on Local CUDA only (see
[Actual dataset runtime validation](#actual-dataset-runtime-validation--metric-history-local-cuda)).

Each section contract below defines the same items. Formulas are numbered M1–M11 in
[Mathematical Foundations](#mathematical-foundations). Visualizations are listed with their
priority in the [Visualization Plan](#visualization-plan).

### Section 00 — Environment & Dataset Readiness

- **Duration:** pre-session checkpoint (not timed).
- **Learning objectives:** confirm a working environment; support LO-25.
- **Conceptual scope:** environment validation and dataset validation are **separate** checks.
  Installed accelerator build, CUDA availability and the selected device are three different
  facts.
- **Mathematical scope:** none.
- **Planned implementation** (now implemented, subsections 00.01–00.11):
  - Environment: project root discovery, configuration loading, Python and library versions
    compared with `uv.lock`, installed accelerator build, CUDA availability, device selection
    policy with CPU fallback, runtime configuration, a reproducibility demonstration and a
    small tensor computation on the selected device.
  - Dataset: path resolution, SHA-256 verification against `dataset_integrity` **before**
    loading, schema validation, feature and target contract checks, index alignment.
  - A readiness table built from the checks that actually passed.

  ```python
  config = load_config()
  device = configure_runtime(config)  # src/runtime.py
  dataframe = load_ecommerce_shipping(config)
  X, y = select_lab01_features(dataframe, config)
  ```

- **Planned visualizations:** none.
- **Expected learning evidence:** the participant's readiness cells run without errors and
  report the active device.
- **Student checkpoint:** state which PyTorch build is installed, which device is active and why.
- **Engineering considerations:** `torch.cuda.is_available() == True` says CUDA can be used; it
  guarantees nothing about training performance. A CPU fallback is valid for `auto` only.
- **Notebook state for later sections:** `PROJECT_ROOT`, `config`, `device`, `dataframe`, `X`
  and `y` (plus `dataset_path`, `dataset_fingerprint`, `runtime_summary`, `readiness_summary`).
  No splits, preprocessed features or models exist after Section 00.
- **Stale-state protection:** each check first discards its own and all later results, and
  requires every earlier check to have passed. After a failure, the summary cannot report
  `READY` from variables left over from an earlier run.
- **Random state isolation:** later synthetic examples advance the global random state, and so
  does re-running cells. Section 06 must call `set_random_seed(config["random_seed"])`
  immediately before creating the MLP, and must shuffle its `DataLoader` with an explicitly
  seeded `torch.Generator`.
- **Execution validation scope:** fresh-kernel execution on local Windows (`auto` with CUDA,
  from the repository root, `labs/` and `labs/lab01/`), Docker CPU and Docker CUDA (Docker
  Desktop with WSL2). Explicit `cpu` (local and Docker) and explicit `cuda` (local and Docker
  CUDA) ran on temporary copies. Simulated GPU query failures must not block a CPU run or hide
  a CUDA computation failure. Negative scenarios (missing dataset, fingerprint mismatch,
  invalid device policy, unavailable CUDA, invalid seed, invalid integrity metadata, start
  outside the repository) must never report `READY`. Native Linux hosts and other GPUs were
  not tested. The committed notebook has cleared outputs.

### Section 01 — Deep Learning Introduction & ML vs DL

- **Duration:** 10 minutes.
- **Learning objectives:** LO-01, LO-02, LO-03.
- **Conceptual scope:** AI, Machine Learning, Deep Learning; representation learning; explicit
  feature engineering versus learned feature representations; benefits and limitations of Deep
  Learning; data, compute and interpretability considerations.

  | Dimension | Conventional ML | Deep Learning |
  |---|---|---|
  | Feature engineering | Often explicit | May learn intermediate representations |
  | Data requirements | Often lower | Often higher |
  | Computational cost | Often lower | Often higher |
  | Unstructured data | Depends on representation | Major application area |
  | Interpretability | Model-dependent | Often more difficult |
  | Tabular data | Frequently competitive | Not automatically superior |

  These are tendencies, not rules. Logistics examples: freight cost estimation, shipment delay
  classification, demand forecasting, warehouse image inspection, document understanding.
- **Mathematical scope:** none.
- **Planned implementation:** none; discussion.
- **Planned visualizations:** V01 AI–ML–DL relationship; V02 conventional ML versus Deep
  Learning pipeline.
- **Implementation status:** **Implemented** as Markdown cells (subsections 01.01–01.07), with
  no code cells. V01 and V02 are text diagrams. The notebook expands the comparison table above
  with additional dimensions.
- **Objective coverage:** the content addresses LO-01, LO-02 and LO-03. The core checkpoint
  directly exercises LO-03 and, through its justification, parts of LO-02; it does not directly
  exercise LO-01. Covering an objective is not evidence that participants have achieved it, and
  no learner evidence has been collected. Since the 2026-12-01 curriculum revision, LO-03 is
  taught in this section only.
- **Delivery validation:** the 10-minute duration has not been timed, and the rendering has not
  been visually checked in JupyterLab or on GitHub.
- **Expected learning evidence:** a justified model-family choice for a given logistics case.
- **Student checkpoint:** for a given logistics problem, explain whether a conventional ML or a
  Deep Learning model is a reasonable starting point.
- **Engineering considerations:** start from a baseline; model complexity must be justified.

### Section 02 — Artificial Neurons & Perceptron

- **Duration:** 15 minutes.
- **Learning objectives:** LO-04, LO-05, LO-09, LO-10.
- **Conceptual scope:** biological and artificial neuron, inputs, weights, bias, weighted
  summation, activation, output, perceptron, decision boundary, linear separability. The
  biological neuron is only a **simplified inspiration**; artificial neural networks are not
  copies of the brain.
- **Mathematical scope:** M1 (with M2 Step).
- **Planned implementation:** manual computation on synthetic logistics-style inputs; scalar
  weighted sum; NumPy dot product; step activation; basic perceptron prediction; linear decision
  boundary.
- **Planned visualizations:** V03 neuron diagrams; V04 perceptron decision boundary on linearly
  separable data, with XOR shown as the counterexample.
- **Expected learning evidence:** a hand calculation that matches the NumPy result.
- **Student checkpoint:** compute a weighted sum and perceptron output; name each component.
- **Engineering considerations:** synthetic inputs must be labeled synthetic. The XOR
  *limitation* is core; implementing a solution is [Advanced A](#advanced-a--xor--nonlinear-decision-boundaries).
- **Implementation status:** **Implemented** (subsections 02.01–02.06). V03 is a pair of text
  diagrams; V04 is one Matplotlib figure with two panels (linearly separable data and XOR). A
  weighted sum text diagram and a step function plot are supporting illustrations.
- **Mathematical implementation evidence:** M1 and, **from M2, the Step function only**
  (`z = 0` gives `1`). Sigmoid, Tanh and ReLU are not part of Section 02; they are implemented in
  Section 03. Notebook assertions compare results with hand-calculated expected values: weighted
  sum, element-wise and dot products, scalar and vectorized step, perceptron cases including the
  boundary case, a six-point synthetic linearly separable set, the XOR targets and the plotted
  boundary. The XOR limitation is argued geometrically, with an algebraic proof as supporting
  material. All data is synthetic; matching predictions are not evidence of model performance.
  No parameters are learned.
- **Objective coverage:** the content addresses LO-04 (awareness), LO-05, LO-09 and LO-10.
  The checkpoint asks participants to calculate an output (LO-10), name the components (part of
  LO-09) and explain the XOR limitation (LO-05); it does not exercise LO-04. No learner
  evidence has been collected.
- **Execution validation scope:** fresh-kernel execution of the whole notebook on local Windows
  and in the existing Docker CPU image (headless), with identical Section 02 numerical results
  and no change to the Section 00 configuration, data, device or random state. Docker CUDA was
  not run for Section 02, which has no CUDA workload. The 15-minute duration has not been
  timed, and the rendering has not been visually checked in JupyterLab or on GitHub.

### Section 03 — Weights, Biases & Activation Functions

- **Duration:** 20 minutes.
- **Learning objectives:** LO-06, LO-11, LO-12.
- **Conceptual scope:** trainable parameters, weight initialization, bias, linear versus
  nonlinear transformation, saturation, vanishing-gradient intuition, dying-ReLU intuition,
  hidden-layer activation selection, binary output semantics. Without a nonlinearity, stacked
  linear layers reduce to a single linear (affine) transformation.
- **Mathematical scope:** M2: ranges, behavior, differentiability, gradients, common uses. The
  step function has zero derivative everywhere except at its jump, where it is undefined, so it
  gives gradient-based learning no useful signal and is not a standard hidden activation.
- **Planned implementation:** NumPy activation functions; controlled weight and bias changes;
  output comparison.
- **Planned visualizations:** V05 activation curves; V06 derivative curves; V07 effect of
  weights and bias on output and decision boundary.
- **Expected learning evidence:** correct activation outputs and an explanation of one change
  in a weight or bias.
- **Student checkpoint:** for the same weighted input, calculate and compare Sigmoid, Tanh and
  ReLU outputs.
- **Engineering considerations:** the ReLU derivative at zero is an implementation convention;
  state the one used (PyTorch uses 0). Initialization is explained at intuition level only.
- **Implementation status:** **Implemented** (subsections 03.01–03.07). V05 and V06 are 2×2
  Matplotlib figures (V06 with a shared y-axis); V07 is a two-panel supporting figure of
  decision boundaries.
- **M2 implementation status:** Step, Sigmoid (formulated to avoid positive-exponent
  overflow), Tanh and ReLU are implemented in NumPy, with derivatives for Sigmoid, Tanh and
  ReLU. The step derivative is explained and plotted (zero away from the jump, undefined at it)
  but not implemented as a function. At `z = 0` the ReLU derivative code returns `0` as a
  convention; the function is not differentiable there. No parameters are learned and no
  initialization method is implemented.
- **Numerical validation evidence:** notebook assertions cover controlled weight and bias
  changes, affine and ReLU composition, special points, six-decimal reference values, extreme
  inputs up to ±1000 under a local `np.errstate`, monotonicity and symmetry, derivative values,
  central-difference agreement (`rtol=1e-6`, `atol=1e-8`; `z = 0` excluded for ReLU),
  saturation values, an all-inactive ReLU example and the V07 boundary residuals. All inputs are
  synthetic; nothing was measured from a trained network.
- **Objective coverage:** the content addresses LO-06, LO-11 and LO-12. The core checkpoint
  exercises part of LO-12 (computing and comparing outputs); the supporting follow-up question
  supports LO-11, and LO-06 has only an optional oral question. No learner evidence has been
  collected.
- **Execution validation scope:** fresh-kernel execution of the whole notebook on local Windows
  and in the existing Docker CPU image (headless), with Section 03 numerical results compared
  between the two and no change to the configuration, data, device, random state or Section 02
  objects. Section 03 reuses `step_activation()` and the Section 02 sample points, and reads
  model defaults and the decision threshold from the configuration, so the notebook must run
  from the top. Docker CUDA was not run for Section 03, which has no CUDA workload. The
  20-minute duration has not been timed, and the rendering has not been visually checked in
  JupyterLab or on GitHub.

### Section 04 — Feedforward, MLP & Forward Propagation

- **Duration:** 20 minutes.
- **Learning objectives:** LO-07, LO-17.
- **Conceptual scope:** input, hidden and output layers; dense (fully connected) layers;
  feedforward network; MLP; forward propagation; learned representation; matrix and batch
  dimensions; trainable parameter count.
- **Mathematical scope:** M3, M4.
- **Planned implementation:** a **small** network on a synthetic input matrix: one hidden layer,
  ReLU, output logit, shape checks, parameter count, comparison with `torch.nn.Linear` using
  identical weights.
- **Planned visualizations:** V08 MLP architecture; V09 forward data flow with tensor shapes and
  parameter count breakdown.
- **Expected learning evidence:** NumPy and `nn.Linear` outputs agree within a stated floating
  point tolerance.
- **Student checkpoint:** calculate the trainable parameter count of a small network and explain
  the output tensor shape.
- **Engineering considerations:** make the weight-matrix transpose between the NumPy convention
  and `nn.Linear` explicit.
- **Implementation status:** **Implemented** (subsections 04.01–04.07) with a fixed `2 → 3 → 1`
  network, hand-chosen parameters and one hidden ReLU layer; the output is a raw logit. This
  network is not the applied LAB01 MLP, which Section 06 builds. V08 and V09 are
  Matplotlib schematics; V09 reads its shapes, logits and parameter counts from executed arrays.
  No loss, gradient, optimizer or parameter update is implemented.
- **M3 implementation evidence:** batch-first forward propagation in NumPy for one sample and a
  four-sample batch, reusing `s03_relu()`. Intermediate matrices and logits are compared with
  hand-calculated references (`rtol=0.0`, `atol=1e-12`), with checks for shapes, bias
  broadcasting, batch versus single-sample results, row order and an exact zero pre-activation.
- **M4 implementation evidence:** 9 + 4 = 13 parameters, counted with NumPy `.size` and PyTorch
  `.numel()`. The applied `d → 16 → 8 → 1` count (`16d + 161`, 401 **if** `d = 15`) is a
  conditional example; preprocessing has not been performed, so `d` is not verified. The
  configuration-driven count has no assertion tied to the configured values.
- **NumPy–PyTorch parity evidence:** two `nn.Linear` layers receive the same parameters
  (transposed weights), whose values are verified before the forward pass. Hidden
  pre-activation, hidden activation and logits match NumPy and the hand-calculated references
  within `atol=1e-12`; the observed maximum absolute differences were 0 in the local and Docker
  CPU runs. This uses small exactly representable values and does not guarantee bitwise equality
  for other platforms, dtypes or computations.
- **Demonstration scope:** the PyTorch part runs explicitly on **CPU** with `float64`, also when
  Section 00 selects CUDA. The `float32` contract of Section 06 is unchanged. Layers are created
  inside `torch.random.fork_rng(devices=[])`, and the notebook asserts that the CPU RNG state is
  unchanged and that the forward pass leaves the parameters unchanged. This is not CUDA
  validation or a benchmark.
- **Objective coverage:** the content addresses LO-07 and LO-17. The core checkpoint
  (parameter count and output shape of a `3 → 4 → 2` network) exercises neither LO-07's
  description nor LO-17's calculation directly; a supporting exercise covers a forward
  propagation calculation (LO-17), and no checkpoint asks for the LO-07 description. LO-18
  (automatic differentiation) is not covered here. No learner evidence has been collected.
- **Execution dependencies:** Section 04 uses `s03_relu()` (Section 03), `plt` (Section 02) and
  `np`, `pd`, `torch`, `display` and `config` (Section 00), so the notebook must run from the
  top. No new package is required.
- **Execution validation scope:** fresh-kernel execution of the whole notebook on local Windows
  (CUDA build; Section 00 selected CUDA) and in the existing Docker CPU image (headless, no
  rebuild), with bit-identical Section 04 values. State comparisons around Section 04 found no
  change to the configuration, data, runtime settings, random states or earlier notebook
  objects; the local run showed no new CUDA allocation or CUDA RNG change. Docker CUDA was not
  run. The 20-minute duration has not been timed, and the rendering has not been visually
  checked in JupyterLab or on GitHub.

### Section 05 — Loss, Gradient Descent & Backpropagation

- **Duration:** 25 minutes.
- **Learning objectives:** LO-13, LO-14, LO-15, LO-16, LO-18, LO-21.
- **Conceptual scope:** prediction error, loss and objective function, Binary Cross-Entropy,
  gradients and partial derivatives, chain rule, Gradient Descent, learning rate,
  Backpropagation, optimization; epoch, batch and iteration.
  **Backpropagation computes gradients. The optimizer uses gradients to update parameters.**
- **Mathematical scope:** M5–M8.
- **Planned implementation:** small loss calculation; one-dimensional Gradient Descent; manual
  gradient and update for a single neuron; loss before and after the update; comparison with
  PyTorch autograd; gradient reset; role of `optimizer.step()`.
- **Planned visualizations:** V10 loss landscape; V11 Gradient Descent trajectory with learning
  rate effect; V12 forward/backward computation graph and gradient flow.
- **Expected learning evidence:** manual gradients match autograd within a stated tolerance.
- **Student checkpoint:** perform one parameter update and distinguish the jobs of
  Backpropagation and the optimizer.
- **Engineering considerations:** a single update is **not** guaranteed to reduce the loss (for
  example with a large learning rate, or when a mini-batch update is measured on other data).
  PyTorch accumulates gradients, so they must be reset. A full multilayer Backpropagation
  implementation is optional ([Advanced B](#advanced-b--neural-network-from-scratch-with-numpy)).
- **Implementation status:** **Implemented** (subsections 05.01–05.08) on synthetic data: a
  one-dimensional quadratic objective and a single two-input sigmoid neuron with one SGD update.
  No real data, applied MLP, multilayer Backpropagation, `DataLoader` or training loop is
  implemented. V10 (supporting), V11 and V12 (core) are Matplotlib figures; V10 and V12 are
  conceptual and V11 plots executed trajectories.
- **M5 and stable BCE evidence:** probability-based BCE (validated for interior probabilities)
  and logit-based BCE (`np.logaddexp`, binary labels only) in NumPy. Notebook assertions cover
  six reference losses, agreement of the two forms for logits in `[-4, 4]`, a controlled failure
  of the probability form on a saturated sigmoid, and finite non-negative losses for logits up
  to ±1000. Benign underflow to `0.0` and the rounding of `p − y` to zero are documented
  limitations.
- **M6 evidence:** eight updates on `½(w − 2)²` for learning rates 0.1, 1.0, 1.5 and 2.2, with
  assertions for monotonic convergence, one-step arrival, oscillating convergence and
  divergence. The convergence condition `0 < η < 2` is stated for this objective only.
- **M7 and M8 evidence:** the chain rule and the `p − y` simplification are derived in Markdown.
  Manual gradients (`[-0.25, -0.50]` for the weights, `-0.50` for the bias) match
  hand-calculated values and a central-difference check using `s03_central_difference()`
  (`rtol=1e-6`, `atol=1e-8`; observed maximum difference about `2.3e-12`). The batch mean
  gradient formula is documented as supporting material; the notebook verifies only the
  gradient with respect to the logits, on a two-sample example.
- **Autograd and SGD evidence:** a new `nn.Linear(2, 1)` with the same parameters and
  `BCEWithLogitsLoss(reduction="mean")` on raw logits. Autograd gradients match the manual ones
  within `atol=1e-12`, and `backward()` leaves the parameters unchanged. One plain SGD step
  (no momentum or weight decay) gives `[1.525, -0.45]` and `-0.20`, matching the manual update;
  logit, probability and loss also match. The loss decreases in this controlled example, which
  is not a general guarantee and says nothing about generalization.
- **Gradient accumulation and reset evidence:** two backward passes double the gradients;
  `zero_grad(set_to_none=True)` sets them to `None`; clean single-step gradients are rebuilt
  before the update. The update cell checks its preconditions first, so re-running it alone
  raises an error instead of applying a second update.
- **Demonstration scope:** PyTorch work runs explicitly on **CPU** with `float64` (also when
  Section 00 selects CUDA); the `float32` contract of Section 06 is unchanged. The layer is
  created inside `torch.random.fork_rng(devices=[])`. The synthetic learning rate `0.10` is
  independent of the configured `learning_rate`. This is not CUDA validation or training.
- **Objective coverage:** the content addresses LO-13, LO-14, LO-15 (single neuron core,
  multilayer awareness), LO-16, LO-18 and LO-21. The core checkpoint exercises a manual update
  (LO-16) and the difference between Backpropagation and the optimizer (part of LO-15). It does
  not require LO-13, LO-14, LO-18 or LO-21, and the optional supporting questions cover them
  only partly. LO-18 and LO-21 continue in Section 06; applied training competence is not
  covered yet. No learner evidence has been collected.
- **Execution dependencies:** Section 05 uses `s03_sigmoid()`, `s03_sigmoid_derivative()` and
  `s03_central_difference()` (Section 03), `plt` (Section 02) and `np`, `pd`, `torch` and
  `display` (Section 00). No new package is required.
- **Execution validation scope:** fresh-kernel execution of the whole notebook on local Windows
  (CUDA build; Section 00 selected CUDA) and in the existing Docker CPU image (headless, no
  rebuild), with bit-identical Section 05 values. State comparisons around Section 05 found no
  change to the configuration, data, runtime settings, random states or earlier notebook
  objects, including the Section 04 layer parameters, gradients and `requires_grad` flags; the
  local run showed no new CUDA allocation or CUDA RNG change. Docker CUDA was not run. The
  25-minute duration has not been timed, and the rendering has not been visually checked in
  JupyterLab or on GitHub.

### Section 06 — Building a Neural Network with PyTorch

- **Duration:** 25 minutes (instructor-guided walkthrough over prepared cells).
- **Learning objectives:** LO-18, LO-19, LO-20, LO-21, LO-22, LO-25.
- **Conceptual scope:** the earlier mathematics applied to the real classification problem;
  `torch.Tensor`, `torch.autograd`, `nn.Module`, `nn.Linear`, `nn.ReLU`,
  `nn.BCEWithLogitsLoss`, `torch.optim.SGD`, `TensorDataset` (or a simple `Dataset`),
  `DataLoader`.
- **Mathematical scope:** M3–M8 as used by the library.
- **Planned implementation:**
  1. Load configuration and dataset.
  2. Extract approved features and target.
  3. Create a stratified train-validation-test split.
  4. Fit preprocessing on the training split only.
  5. Transform validation and test data without refitting.
  6. Convert model inputs and targets to tensors.
  7. Create a `TensorDataset` or simple `Dataset`.
  8. Create `DataLoader` instances.
  9. Resolve the execution device.
  10. Initialize an MLP with `nn.Module`.
  11. Define `BCEWithLogitsLoss`.
  12. Define the SGD optimizer.
  13. Implement a basic training loop.
  14. Evaluate training and validation loss.
  15. Track learning curves.
  16. Preserve the final candidate model state for evaluation.

  Steps 1–5 reuse concepts participants already know and are walked through quickly; the time
  budget concentrates on steps 6–15.

  **Tensor contract:**

  | Item | Requirement |
  |---|---|
  | Feature dtype | `float32` |
  | Target dtype | `float32` (required by `BCEWithLogitsLoss`) |
  | Input shape | `batch_size × input_dim` |
  | Output shape | `batch_size × 1` |
  | Target shape | Identical to the output shape; never rely on accidental broadcasting |

  **Logit contract:** the output layer emits one raw logit. No Sigmoid is placed before
  `BCEWithLogitsLoss`. `torch.sigmoid` is applied only to convert logits to probabilities.

  The training steps must stay visible (illustrative contract, not an implementation):

  ```python
  model.train()

  optimizer.zero_grad()
  logits = model(inputs)
  loss = loss_function(logits, targets)
  loss.backward()
  optimizer.step()
  ```

  **Validation:** `model.eval()` and `torch.no_grad()` or `torch.inference_mode()`; no gradient
  updates and no optimizer step. `model.eval()` and disabling gradients are different things.
  This architecture has no Dropout or BatchNorm, but the mode calls remain mandatory practice.

  **Epoch loss:** the last batch may be smaller. Report the sample-weighted mean,
  `sum(batch_mean_loss × batch_size) / number_of_samples`, not the unweighted mean of batch
  means. State whether training loss is accumulated during the epoch or recomputed after it.

- **Planned visualizations:** V09 (reused with real shapes) and the preprocessing/training
  workflow with device placement (V13); V14 training and validation loss curves.
- **Expected learning evidence:** the participant can explain each line of the training loop and
  read the loss curves.
- **Student checkpoint:** change **one** training parameter in a controlled example, predict the
  effect first, then compare. The change is made in memory for the exercise; `settings.yaml`
  stays unchanged. Comparisons use validation data only.
- **Engineering considerations:** no hyperparameter search or experiment grid in the core
  session. Losses and gradients are checked to be finite. Before creating the MLP, re-apply the
  seed with `set_random_seed(config["random_seed"])`, so that model initialization does not
  depend on how often earlier cells ran; shuffle with an explicitly seeded `torch.Generator`.
- **Implementation status:** **Implemented** (subsections 06.01–06.09). The complete notebook,
  including training, V14, the learning-rate experiment and the handoff, was executed on the
  real dataset on 2026-12-01 under the owner declaration in
  [Dataset Governance](#dataset-governance). Authorization was enabled only in in-memory
  notebook copies; the committed default is `False` and no outputs are committed. The student
  comparison with an own prediction has no learner evidence.
- **Split procedure:** two stratified `train_test_split` calls on sample positions, both with
  `random_seed`: first train against a holdout of size `validation_ratio + test_ratio`, then
  the holdout into validation and test with `test_size = test_ratio / (validation_ratio +
  test_ratio)`. Observed with the defaults: 7699 / 1650 / 1650 samples (class 0 / class 1:
  3105 / 4594, 665 / 985, 666 / 984). Membership and ordered SHA-256 fingerprints of positions
  and IDs (little-endian `int64`) are computed in the notebook and were identical in the three
  environments. Identity with the split of the earlier ML labs was not checked and is not
  claimed.
- **Preprocessing policy:** `ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore",
  drop=None)` and `StandardScaler`, **fitted on the training split only**, dense `float32`
  output. Observed width with the defaults: 15, read from the transformed matrix. The three
  matrices were bit-identical in the three environments and equal to an independent NumPy
  reconstruction made by the validation harness.
- **Tensor and model contracts:** `float32` features and targets, targets `(B, 1)`, batches
  moved to the selected device one at a time; `S06ShipmentMLP` built from the configuration,
  one raw logit, no Sigmoid. Observed with the defaults: batches 121 (last 19) for training and
  26 (last 50) for validation, and 401 trainable parameters.
- **Training configuration and loop:** values come from `lab01.training`; plain SGD and
  `BCEWithLogitsLoss(reduction="mean")`, with no fallback for other values. Gradients are
  checked before every optimizer step, validation runs in `eval()` and `inference_mode()` and
  is checked not to change parameters, and epoch losses are sample-weighted. Training loss is
  accumulated during the epoch; validation loss is computed after it. The
  [fixed-state metric history](#fixed-state-metric-history) adds training evaluation loss and
  accuracy and validation accuracy, measured after the training phase on the same fixed state.
- **Candidate policy:** the **final epoch** of the main configured run, declared before
  results; no best-epoch selection and no early stopping. `s06_train_one_epoch()` refuses to
  update the published candidate's parameters, also through a wrapper module, a submodule or
  another optimizer, before anything changes.
- **Run lifecycle:** it is part of `s06_run_training()`, so direct calls have it too. A new main
  run first discards the previous handoff, run, candidate, history and experiment results and
  marks old handoff references `NOT_READY`. `label="experiment"` keeps the main run and its
  candidate and discards only the handoff and the previous experiment outcome.
- **Controlled experiment:** only the learning rate changes (`2 × configured learning_rate`),
  in memory, with a new model, optimizer and loaders. Its outcome (a result, or a reported
  numerical failure) is published only after all consistency checks pass. It is not a
  hyperparameter search and cannot replace the candidate.
- **Training authorization gate:** `s06_require_training_authorization()` raises unless the
  flag is exactly `True`, after discarding earlier Section 06 results. It runs in
  `s06_run_training()`, `s06_train_one_epoch()` and as the first statement of the experiment
  and handoff cells. Changing the flag alone deletes nothing; the next guarded call does.
- **Section 07 handoff contract:** the in-memory dictionary `s06_handoff` carries the dataset
  and configuration identity, split positions and fingerprints, raw and transformed train and
  validation partitions, the protected test partition, the fitted preprocessor, feature names,
  data-state fingerprints, input dimension, architecture, initial and final model states
  (independent CPU copies), history, separate timing values, device, candidate rule, test
  status and `section_06_status`. The handoff cell first checks authorization, then requires a
  published experiment outcome and verifies that the split, preprocessor state, data content,
  initial state and candidate belong to the main run, and that the metric history is complete
  and consistent. It is `READY` only after every check;
  nothing is saved to disk.
  - `READY` exists **only in that kernel**. Section 07 needs a new authorized run that recreates
    it.
  - `READY` describes the moment it was set. Before later use, authorization and current state
    must be verified again (re-run the handoff cell). `fitted_preprocessor` is the same object,
    not a copy.
  - The handoff has no separate candidate fingerprint field. The consumer-side verification
    that Section 07 must perform is planned
    ([Handoff Verification](#handoff-verification)).
- **Data-state fingerprint:** `s06_data_state_fingerprint()` hashes the fitted preprocessing
  statistics, categories, feature names, raw partitions, matrices, tensors and targets. It must
  not change during a run, and the handoff compares it with the main run's value.
- **Test set protection:** the test partition is split, audited for stratification,
  transformed and hashed. It is never given to the model. The status is `NOT_EVALUATED`.
  This status describes Section 06 only. The 06.02 code cell assigns it again every time it
  runs, so it is **not** the planned
  [test evaluation lifecycle state](#test-evaluation-lifecycle) and cannot prevent a repeated
  evaluation.

#### Section 06 corrective implementations

| ID | Correction |
|---|---|
| F-001 | Fail-closed training authorization gate |
| F-004 | The run lifecycle moved into `s06_run_training()`: a failed direct run can no longer leave an older `READY` handoff |
| F-005 | The handoff cell checks authorization before any other check |
| F-006 | The experiment outcome is published only after its consistency checks; a failed check can no longer be accepted by the handoff cell |
| Candidate protection | Direct training of the published candidate is refused |
| Data state | Content fingerprints replace reliance on preprocessor object identity |

F-004, F-005, F-006 and the candidate mutation were reproduced on the previous notebook with
synthetic data before they were corrected.

#### Applied training evidence (2026-12-01)

Environments: local Windows (CUDA, `torch 2.14.1+cu126`), Docker CPU (`torch 2.14.1+cpu`) and
Docker CUDA (`torch 2.14.1+cu126`) on one machine (AMD Ryzen 7 7445HS, about 15 GiB usable RAM,
NVIDIA GeForce RTX 4050 Laptop GPU, 6 GiB). Existing Docker images, no rebuild, no network.
Default configuration: seed 42, 20 epochs, batch size 64, SGD, `deterministic: false`.

| Run (BCE loss) | Learning rate | Updates | Training: epoch 1 → 20 | Validation: epoch 1 → 20 | Minimum validation (epoch) |
|---|---:|---:|---:|---:|---:|
| Main run (candidate) | 0.01 | 2,420 | 0.689973 → 0.542639 | 0.682177 → 0.543994 | 0.543994 (20) |
| Controlled experiment | 0.02 | 2,420 | 0.684217 → 0.527219 | 0.673183 → 0.531159 | 0.531159 (20) |

These six-decimal values were the same in the three environments; the unrounded values were
not bit-identical.

- **Observed curves (main run):** training and validation loss fell at every epoch. Validation
  loss was below training loss through epoch 17 and above it from epoch 18; the final gap was
  about `0.0014`. The minimum is the last epoch, so the curves had not flattened into a minimum
  when the run ended.
- **Interpretation limits:** within these 20 epochs there is no sign of the usual overfitting
  pattern (rising validation loss). This does not show convergence, and without a reference
  model it does not show whether this loss level is good. Training loss is accumulated while
  the model changes, which may explain a lower validation loss in earlier epochs; this was not
  tested.
- **Measurement note (added by the 2026-12-01 curriculum revision; the recorded values are
  unchanged):** in this table and in V14, training loss is the **online** loss, accumulated
  while the parameters change within the epoch, and validation loss is measured on the fixed
  end-of-epoch model. The difference between them, including the change of order between
  epochs 17 and 18, must **not** be read as a generalization gap.
- **Experiment:** at `0.02` both losses were lower than at `0.01` at every epoch. This is one
  run per setting on one split and seed: not model selection and not evidence that a larger
  learning rate is generally better. The candidate remains the `0.01` run, as declared before
  the results.
- **Independent checks** (instrumented fresh kernel in each environment): every epoch fetched
  each training sample exactly once in a shuffled order and each validation sample once in
  order; all logits, losses and gradients were finite; every batch made one real update that
  matched `p - lr * grad` within `6e-8`; validation changed neither parameters nor gradients;
  each epoch loss matched an independent per-sample BCE within `2.2e-8` and the
  sample-weighted batch mean (the unweighted batch mean differed by up to `8.9e-4`); model,
  batches, logits and gradients were on the selected device; the candidate fingerprint was the
  same before and after the experiment; the 21 handoff checks passed; earlier-section state was
  unchanged. Both CUDA environments allocated GPU memory (peak 17,069,056 bytes during the main
  run, measured in the instrumented run, so it includes the harness's own GPU copies).
- **No test inference:** established from object identity and provenance, not from the status
  string. Only the train and validation `TensorDataset` objects were built, and every
  `DataLoader` used one of them. All fetched indices map to train or validation positions
  (no test position). All 5,882 model forwards in a full instrumented execution were
  attributed: 5,880 epoch batches, each rebuilt exactly from its fetched indices, and 2
  smoke-test slices of the training tensor; no call reached the input layer outside the model's
  `forward`. A feature-value comparison agreed but is only supplementary.

#### Repeatability and cross-environment agreement

Tolerances were fixed before the real-data runs: same environment, losses and final parameters
within `1e-6`; across environments, `rtol=1e-4`, `atol=1e-5` for preprocessed values, initial
parameters and a forward pass with identical parameters and 64 training rows.

- **Repeatability (local CUDA):** two independent clean fresh kernels under the same conditions
  produced identical sample order, loss history and final parameters (bit-identical).
- **Instrumentation parity:** in each environment the instrumented and clean runs were also
  bit-identical, including the experiment. This describes these runs on this machine and
  software; `deterministic: false` does not guarantee it.
- **Across environments:** dataset, partitions, feature names, architecture and update counts
  were identical, and so were the preprocessed values. Initial parameters were bit-identical
  between Docker CPU and Docker CUDA; local Windows differed in 147 of 401 values by at most
  `3.0e-8` (cause not investigated). The fixed-state forward was bit-identical between local
  and Docker CUDA; CPU and CUDA differed by at most `4.8e-7`.
- **Full trajectories (measured, no pass threshold):** losses differed by at most `2.5e-8` and
  main-run final parameters by at most `1.2e-7`; final parameter fingerprints differ between
  the three environments.

#### Timing (one clean run per environment)

| Seconds | Local CUDA | Docker CPU | Docker CUDA |
|---|---:|---:|---:|
| Preprocessing | 0.068 | 0.028 | 0.030 |
| Model initialization | 0.004 | 0.004 | 0.009 |
| Model fitting, main run | 7.03 | 1.38 | 9.92 |
| Validation, main run | 0.54 | 0.12 | 0.80 |
| Model fitting, experiment | 7.69 | 1.37 | 10.08 |
| Full notebook (with kernel start and shutdown) | 32.2 | 12.6 | 32.5 |

Fitting time excludes validation. It includes data loading, batch transfer, the per-batch
correctness checks (which synchronize with the GPU), sample-order hashing and CUDA
synchronization around the timers. In these measured runs the CPU was faster than CUDA for this
401-parameter model; the cause was not profiled. These are not benchmarks, speedup evidence or
a hardware ranking.

#### Synthetic failure tests

Random synthetic data in disposable project copies; the real data directory was blocked (local)
or not mounted (Docker). In local CUDA, local CPU, Docker CPU and Docker CUDA, 51 scenarios
passed, covering F-004, F-005, F-006, candidate protection, data-state tampering, failures
injected into the real code path, non-finite gradients (no update for the failing batch) and
epoch-loss weighting; the F-001 tests also passed. On local copies, deliberately weakened
versions of the corrections were detected. In the real runs all gradients were finite, so the
non-finite protection was exercised only by synthetic injection. This is **not training
evidence**.

#### Remaining limitations

- The checks catch accidental misuse. A person with kernel access can change the flag, write an
  own training loop or reassign objects; this is not a security boundary.
- The notebook's own coverage check counts samples and steps; unique sample visitation was
  verified by the external harness, not by a notebook assertion.
- Section 07 must re-verify the handoff before use; no consumer-side check exists yet.
- Run All with the default flag still runs the split and the preprocessing fit on the dataset
  before it stops; the gate blocks training only.
- One split, one seed and one machine. No classification metric exists beyond the epoch
  accuracy, and the [fixed-state metric history](#fixed-state-metric-history) has no real-data
  evidence yet (the state when this list was written; since 2026-12-02 see
  [Actual dataset runtime validation](#actual-dataset-runtime-validation--metric-history-local-cuda)).
- Execution used `nbclient` in fresh kernels. JupyterLab and GitHub rendering were not checked,
  and the 25-minute duration has not been timed.
- **Thread policy:** `runtime.num_threads` sets PyTorch intra-op threads through
  `configure_runtime()`. Section 06 adds no thread limit for Scikit-learn.
- **Objective coverage:** the content addresses LO-18, LO-19, LO-20, LO-21, LO-22 and LO-25
  (awareness). LO-20's "run" part requires the learner to have their own authorization. No
  learner evidence has been collected.

#### Fixed-state metric history

**Status: IMPLEMENTED in the notebook (2026-12-01). Synthetic validation completed in four
environments. Actual dataset runtime validation completed on Local CUDA only (2026-12-02),
accepted at report level.** It is a minimum-scope extension of the existing training pipeline
that Section 07 depends on. The synthetic evidence and the actual runtime evidence are kept in
separate subsections below; no actual extension runtime validation exists on Local CPU or
Docker (see [Remaining validation](#remaining-validation)). All Section 06 evidence above,
including the recorded losses, timings, repeatability results and the `DataLoader` and
forward-pass counts, was produced **without** it and is not evidence for it.

The existing `train_loss` keeps its **online** semantics: the sample-weighted loss accumulated
during the epoch, each batch measured before its own update. `validation_loss` keeps its
meaning. Each epoch history row keeps its original seven fields and gains four fields:

| New field | Meaning |
|---|---|
| `train_eval_loss` | Sample-weighted loss of the training partition on the fixed end-of-epoch model |
| `train_accuracy` | Accuracy of the training partition on the same fixed state. Although the name has no `eval`, it is **not** an online measurement |
| `validation_accuracy` | Accuracy of the validation partition on the same fixed state, from the same forward pass as `validation_loss` |
| `train_evaluation_duration_s` | Duration of the additional training-partition evaluation |

Rules:

- **Same fixed state:** training evaluation and validation evaluation use the parameters after
  the last update of the epoch and before the first update of the next one.
- Both use `model.eval()` and `torch.inference_mode()`.
- The training evaluation `DataLoader` is **separate** from the shuffled training loader.
- Evaluation must not advance the training sampler, and must not change the model, gradients,
  optimizer state or training sample order.
- **Loss:** sample-weighted, `sum(batch_mean_loss × batch_size) / number_of_samples`.
- **Accuracy:** correct predictions counted **per sample**, divided by the number of samples
  ([M9](#mathematical-foundations)). Batch accuracies are never averaged without weighting by
  sample count.
- **Predictions:** positive when `probability >= threshold`, with the threshold read from
  `lab01.evaluation.decision_threshold`, never hardcoded.
- **Timing:** training evaluation is timed separately and is not part of model fitting time.
  Because validation also counts correct predictions, new validation durations and total run
  times are not directly comparable with the recorded ones.
- **History is regenerated through fresh training.** Historical accuracy is never derived from
  the final model, which represents the last epoch only.
- **Unchanged:** the final-epoch candidate rule (no best-epoch selection, no early stopping),
  the single learning-rate experiment, the authorization gate and test set protection. The new
  values are diagnostics. The test partition is not evaluated.

**Why two training losses?** The online loss summarizes batches that were measured while the
parameters kept changing. The fixed-state loss measures every training sample with the same
parameters that are used for validation, so only the fixed-state pair is suitable for reading
a train–validation gap. This architecture has no Dropout or BatchNorm, so in this lab the
difference does not come from training versus evaluation mode but from the parameters changing
during the epoch.

**Implementation (cells in Section 06):**

- `s06_evaluate_one_epoch()` replaces `s06_validate_one_epoch()`. One forward pass per batch
  yields the sample-weighted loss and the per-sample accuracy; it returns plain Python floats.
  It rejects a threshold outside `(0, 1)`, a prediction shape different from the `(B, 1)`
  targets (a `(B,)` comparison would broadcast to `(B, B)`) and an evaluation that does not
  cover every sample.
- `s06_build_train_evaluation_loader()` builds the separate loader: the existing training
  tensors, `shuffle=False`, `drop_last=False`, the configured batch size and worker policy, and
  **its own seeded CPU generator**. This matters: in the installed PyTorch, iterating a
  `DataLoader` draws a base seed from its generator on every `iter()`, from the global random
  state when there is none, **even without shuffling**.
- Epoch order: training phase, model state snapshot, training evaluation, validation
  evaluation, comparison of the state after both evaluations with the snapshot, history row.
  No optimizer update happens between the two evaluations.
- `s06_decision_threshold` is read from `lab01.evaluation.decision_threshold`.
- `s06_check_history()` rejects a malformed history: epoch count and order, required fields,
  finite plain Python numbers (no tensors or booleans), non-negative losses and durations,
  accuracies within `[0, 1]` that are whole-sample fractions, optimizer step counts and
  consistent timing totals. The main correctness cell, the controlled experiment and the
  handoff cell call it, so a malformed history never becomes a `READY` handoff.
- The run records `train_evaluation_time_s` separately; `fit_time_s` stays the sum of the
  training phases only. The handoff carries `train_evaluation_time_s` and the extended history.
- The controlled experiment produces the same history schema. Its results table now labels
  `Final online training loss` and shows the fixed-state loss and accuracy values on separate
  rows. The V14 annotation and printed labels use the online and end-of-epoch terminology.

#### Synthetic validation of the metric history

**Scope: synthetic data only.** The real dataset was not opened, hashed or used; local kernels
ran with an audit hook that rejects any access to the real data directory, and the Docker
containers did not mount it. The fixture is a disposable 600-row table with **random labels**,
so the model stays near chance level: it exercises the code path, **not** model quality. The
accuracy and loss values of these runs are not results. Authorization was enabled only in
in-memory notebook copies; the committed default is `False`.

| Environment | PyTorch | Baseline vs extension | Metric unit checks | Regression |
|---|---|---|---|---|
| Local CPU | 2.14.1+cu126 | bit-identical, max abs diff 0.0 | 95, 0 failed | 63 scenarios, 304 checks, 0 failed |
| Local CUDA | 2.14.1+cu126 | bit-identical, max abs diff 0.0 | 96, 0 failed | 63 scenarios, 304 checks, 0 failed |
| Docker CPU | 2.14.1+cpu | bit-identical, max abs diff 0.0 | 95, 0 failed | 63 scenarios, 304 checks, 0 failed |
| Docker CUDA | 2.14.1+cu126 | bit-identical, max abs diff 0.0 | 96, 0 failed | 63 scenarios, 304 checks, 0 failed |

- **Baseline versus extension:** the notebook of commit `e74e08c` and the extended notebook ran
  in separate fresh kernels on the same fixture, configuration and hardware. The tolerance
  (`1e-6`, maximum absolute difference) was fixed before the runs and never changed. The
  fixture matrices, split positions, initial parameters, architecture, batch counts, training
  sample order at every epoch, optimizer update counts, the training generator state and the
  global Python, NumPy and PyTorch random states at every epoch entry were identical. The
  online training loss, the validation loss and the final parameters of the main run and of
  the controlled experiment were bit-identical. The extension adds exactly the evaluation
  forwards (280 over the two runs) and no backward pass or optimizer step.
- **Non-interference** (instrumented run, 80 evaluation calls per environment): parameters,
  buffers, gradients, optimizer state, the training generator state and the global random
  states (and the CUDA random state in CUDA runs) were unchanged around every call, no
  optimizer step or backward pass happened, and every evaluation forward ran in evaluation
  mode and inference mode. Training and validation evaluation of an epoch measured an
  identical model state, and the state advanced between epochs. A CPU run did not create a
  CUDA context. Instrumented and uninstrumented runs were bit-identical.
- **Independent recomputation:** every epoch's own state snapshot was evaluated again with a
  float64 NumPy forward pass. The loss differed by at most `7.2e-8`, and the correct-prediction
  counts were equal in every call. The near-chance fixture put some probabilities within
  `1e-5` of the threshold (12 of 80 calls per environment, minimum margin `7.5e-8`); under the
  rule declared before the runs, exactness is not claimed for those calls, although the counts
  matched. The threshold semantics are established by the controlled fixtures below.
- **Controlled metric fixtures** (expected values computed independently): perfect, all-wrong
  and mixed predictions; a probability exactly equal to the threshold; thresholds `0.5`, `0.3`
  and `0.8`; batch size 1; an unequal final batch with sample-weighted loss and accuracy that
  differ from the unweighted batch means; invalid target shape, dtype and values; non-finite
  logits and loss; an incomplete loader; no gradient, optimizer, parameter, buffer or random
  state change; a loader that owns its generator and a control showing that a generator-less
  unshuffled loader does consume the global random state.
- **Configured threshold:** a run with `decision_threshold: 0.3` in the disposable
  configuration changed the accuracies, left the training numerics unchanged and matched the
  independent counts in all four environments.
- **Test isolation:** only the train and validation tensor datasets were created and every
  `DataLoader` used one of them. The following numbers are different measurements and are not
  interchangeable; each was identical in all four environments:
  - **510 unique dataset positions** were fetched (420 training and 90 validation) out of the
    600 fixture positions. This counts distinct positions, not fetches. **Zero** of the 90
    test positions were fetched.
  - **37,200 total sample fetches** during training and evaluation (16,800 training, 16,800
    training evaluation and 3,600 validation, summed over both runs and all epochs). This
    total is derived from the per-call index counts in the instrumented reports;
    `summary_all.json` does not store it.
  - **640 training and evaluation forward calls** (280 training batches, 280 training
    evaluation batches and 80 validation batches), each attributed to a loader call. No
    forward was unattributed after training started.
  - **2 additional pre-run smoke-test forwards** (06.05), giving **642 total forward calls**.
  - The two smoke-test inputs were verified by **source inspection** (the cell forwards only
    rows `[:size]` of the training tensor), **not** by partition-level harness
    instrumentation: the harness counts these two forwards but does not map their inputs to
    partitions.
- **Regression:** the authorization gate (F-001), the run lifecycle (F-004), handoff
  authorization (F-005), experiment publication (F-006), published candidate protection
  (F-007), data state, non-finite gradients and sample-weighted loss scenarios pass in the new
  code. Twelve new scenarios show that a malformed metric history is neither published as a
  controlled experiment outcome nor becomes a `READY` handoff, with a positive control.
- **Regression evidence limitations:** the F-006 and AC-66 regression expectations were
  **updated after the extension was implemented**, and these adjustments were **not
  preregistered**. Only the numerical tolerances were preregistered separately
  (`PREREGISTERED.json`, written before the runs).
  - F-006, "optimizer steps" case: the expected failure changed from `AssertionError` to
    `S06TrainingError` (the message must name the optimizer step count), because the new
    history check now runs first in the experiment cell. The old `assert` is still present
    after it.
  - AC-66: recorded forward calls are now split by call position (training, training
    evaluation, validation) instead of by the train-mode flag, because the training
    evaluation runs in evaluation mode. A separate check asserts that only the online phase
    runs in train mode.
  - According to the available regression evidence, the original engineering invariants remain
    protected: the unchanged invariant assertions (outcome not published, previous handoff not
    `READY`, handoff cell refuses) pass in all four environments, the original suite passed on
    the previous notebook (51 scenarios, 264 checks), and the weakened-code controls for F-006
    and AC-66 were detected (local environment only).
  - The original failure log from running the pre-extension regression suite against the
    extended notebook is **unavailable**. The reason for each adjustment comes from comparing
    the two test files with the code; it was **not independently verified** against that log.
- **Mutation testing** (disposable copies only). Two separate campaigns were run, **locally
  only** (local CPU); they were **not** repeated in local CUDA, Docker CPU or Docker CUDA. The
  unmutated local CPU control passed all 95 unit checks. The campaigns must not be summarized
  as 100% detection: the unit-level campaign detected every mutant, the end-to-end campaign
  did not.
  - **Unit-level mutation testing: 8 of 8 detected.** The mutants were unweighted batch
    accuracy, a hardcoded threshold, `>` instead of `>=`, a wrong target broadcast, a shared
    training generator, a generator-less evaluation loader, a skipped `eval()` and a skipped
    `inference_mode`.
  - **End-to-end synthetic mutation testing: 10 of 11 detected.** The eleven mutants were the
    eight above plus an extra optimizer update during evaluation, a missing history field and
    a forwarded test partition. **The `>` instead of `>=` mutant was not detected by the
    end-to-end synthetic run.** The end-to-end fixture contained no probability exactly equal
    to the decision threshold (smallest distance between a probability and the threshold:
    `7.6e-8`), so `>` and `>=` produced identical predictions.
  - **The `>` mutant was detected by the unit-level fixtures S04, S05 and S07, with four
    failed checks.** These fixtures contain a probability exactly equal to the threshold
    (logit 0.0 at threshold 0.5, and a float32 probability used as its own threshold): S04
    expected 0.75 and observed 0.25 (two checks), S05 and S07 expected 0.6 and observed 0.4.
- **Across environments** (measured, no threshold): losses differed by at most `6e-8` and the
  accuracies were identical.
- **Timing:** the new durations are separate fields. The synthetic runs are tiny, so their
  timings are not benchmarks. Validation durations now include the accuracy count and are not
  comparable with earlier ones.
- **V14:** the relabeled figure was rendered on synthetic data and checked visually. The figure
  was not generated from the real dataset.

#### Actual dataset runtime validation — metric history (Local CUDA)

**Status: COMPLETED on Local CUDA only (2026-12-02). The actual runtime evidence was accepted
at report level.** The acceptance rests on the runtime engineering report and its aggregate
evidence. No independent runtime execution and no independent inspection of the local evidence
archive took place for that acceptance. This subsection is separate from the applied training
evidence of 2026-12-01 (which predates the extension) and from the synthetic validation above;
it replaces neither.

- **Scope:** one complete notebook execution on the real dataset, under the owner declaration
  for one execution (see [Dataset Governance](#dataset-governance)): one main training run
  (learning rate `0.01`) and one controlled learning-rate experiment (`0.02`). No additional
  training, no automatic retry, no protected test inference and no repository modification
  during the validation. Validated source commit: `db45481026f36ed7d428634b7082fa566fe5bfc5`.
  Authorization was enabled only in an in-memory notebook copy; the committed default is
  `False` and no executed notebook was retained.
- **Environment:** Python 3.11.15; PyTorch 2.14.1+cu126 (CUDA build 12.6 shipped with
  PyTorch); NVIDIA GeForce RTX 4050 Laptop GPU, compute capability 8.9; selected device `cuda`.
  Local CPU and Docker environments were not used for this execution.
- **Dataset and model:** 10,999 records, 12 original columns, 7 approved raw features, 15
  transformed input features; training 7,699, validation 1,650 and protected test 1,650
  samples. MLP 15 → 16 → 8 → 1 with 401 trainable parameters; 20 epochs; batch size 64; SGD;
  `BCEWithLogitsLoss`; decision threshold `0.5`; seed 42.

**Learning history.** First and final epoch of each run. Changes are derived from the
unrounded epoch history values (accuracy changes in percentage points).

Main run (candidate policy: main configured run, final epoch):

| Metric | First Epoch | Final Epoch | Change |
|---|---:|---:|---:|
| Online Training Loss | 0.689973 | 0.542639 | -0.147335 (-21.35%) |
| Fixed-State Training Loss | 0.682984 | 0.541467 | -0.141517 (-20.72%) |
| Validation Loss | 0.682177 | 0.543994 | -0.138183 (-20.26%) |
| Training Accuracy | 0.5968 | 0.6548 | +5.79 pp |
| Validation Accuracy | 0.5964 | 0.6533 | +5.70 pp |

Controlled experiment (learning rate `0.02`; not the candidate):

| Metric | First Epoch | Final Epoch | Change |
|---|---:|---:|---:|
| Online Training Loss | 0.684217 | 0.527219 | -0.156999 (-22.95%) |
| Fixed-State Training Loss | 0.674022 | 0.526593 | -0.147429 (-21.87%) |
| Validation Loss | 0.673183 | 0.531159 | -0.142024 (-21.10%) |
| Training Accuracy | 0.5967 | 0.6619 | +6.52 pp |
| Validation Accuracy | 0.5970 | 0.6624 | +6.55 pp |

The complete 20-epoch histories of both runs (CSV and JSON), with the other aggregate
evidence, are kept in a local engineering evidence archive outside the repository; they are
not repeated here.

**Learning diagnostics** (observations from the archived epoch histories):

- The online training loss and the fixed-state training loss use different measurement
  semantics. The online loss is accumulated while the parameters change within the epoch; it
  was higher than the fixed-state training loss in every epoch of both runs. Only the
  fixed-state pair is suitable for reading a training-validation gap.
- The fixed-state training loss and the validation loss decreased at every epoch in both runs.
- In the main run the training accuracy stayed between `0.5967` and `0.5970` during the first
  ten epochs while the loss decreased; the positive-class rate of the training partition is
  `0.5967`.
- The minimum observed validation loss is the final epoch's in both runs.
- The final fixed-state gaps are small: loss gap (validation minus fixed-state training)
  `+0.0025` in the main run and `+0.0046` in the experiment; accuracy gap (training minus
  validation) `+0.14` pp and `-0.05` pp.
- The experiment produced a lower final validation loss than the main run (`0.531159` against
  `0.543994`). It is one run per setting on one split and seed; the candidate policy is
  unchanged: **main configured run, final epoch**.
- These observations do **not** show that the model has converged, that overfitting cannot
  occur, that the model is ready for production, that learning rate `0.02` is optimal or that
  independent production generalization has been established. An accuracy above the
  positive-class rate is not, by itself, model quality acceptance.

**Independent metric verification.** The counts in this subsection are totals over **both
runs** (main and experiment) unless stated otherwise; per run, 60 calls were captured: 20
online epoch measurements, 20 training-evaluation calls and 20 validation calls.

- **Coverage:** 80 evaluation calls (training evaluation and validation, 40 per run) and 40
  online training-epoch measurements (20 per run).
- **Method:** the notebook's metric function was not reused. References were a NumPy float64
  recomputation from the model's own captured float32 logits, a full float64 forward pass from
  each epoch's own state snapshot, and a float32 decision-rule replica. Absolute loss
  tolerance (preregistered before the execution): `1e-6`.
- **Results:** 80/80 evaluation calls agreed exactly on the correct-prediction count; the
  maximum independent BCE difference was `2.19e-8` and the maximum online loss difference
  `1.11e-8`.
- **Non-interference:** 80/80 evaluation calls left the parameters bitwise unchanged (the
  model has no buffers) and also left gradients, optimizer state, the training generator state
  and the global random states unchanged; no optimizer step or backward pass happened during
  evaluation. Training evaluation and validation measured the same fixed model state in each
  epoch, and the historical epoch metrics were not reconstructed from the final model.
- **Limits:** the independent recomputation verifies the metric calculation. It is **not** an
  independent verification of model quality, and label correctness was not tested.
  Threshold-near observations: 17 sample probabilities lay within `1e-5` of the threshold
  (14 calls), none within `1e-7`, the smallest margin was `1.59e-6`, and float32 and float64
  decisions did not differ. On the real dataset, **exact threshold equality
  (`probability == threshold`) and alternative thresholds did not occur**; for them the
  [synthetic validation](#synthetic-validation-of-the-metric-history) evidence remains the
  only evidence.

**Batch and optimizer evidence** (expected and observed counts were equal):

| Operation | Per Run | Two Runs |
|---|---:|---:|
| Training forward batches | 2,420 | 4,840 |
| Training evaluation forward batches | 2,420 | 4,840 |
| Validation forward batches | 520 | 1,040 |
| Total training/evaluation forwards | 5,360 | 10,720 |
| Backward calls | 2,420 | 4,840 |
| Optimizer updates | 2,420 | 4,840 |

Two additional pre-run smoke-test forwards are reported separately; the total Section 06
model forward count was 10,722. The final batch sizes were 19 (training), 19 (training
evaluation) and 50 (validation), and every sample was covered once per relevant epoch phase.

- **Test isolation:** **zero protected test positions were fetched** (9,349 unique positions
  fetched: 7,699 training and 1,650 validation) and **no protected test inference** took
  place: only the training and validation tensor datasets were created, and every one of the 23
  `DataLoader` objects used one of them. The existing split, preprocessing and fingerprint
  operations on the test partition remain within the approved contract. The status
  `NOT_EVALUATED` was not used as the only evidence. The two smoke-test forwards used only
  training rows.

**Timing.** *Instrumented single-run measurements — not a controlled benchmark.* Disposable,
observation-only instrumentation ran inside the notebook timers; its duration was **not**
subtracted, and no clean duration was derived.

| Measurement | Main Run | Controlled Experiment |
|---|---:|---:|
| Model fitting | 9.916 s | 10.056 s |
| Training evaluation | 4.294 s | 4.422 s |
| Validation | 0.920 s | 0.941 s |
| Total run | 15.159 s | 15.445 s |
| Training evaluation / fitting | 43.30% | 43.97% |

Total notebook execution: approximately 45.12 seconds, including the kernel start.
Training evaluation time is excluded from the model fitting time. The ratio is not the
overhead of the whole notebook, and no CPU/GPU speedup, performance regression or benchmark
claim is made. The historical timing evidence above is unchanged and is not directly
comparable.

**V14 and handoff.** V14 was rendered from the actual Local CUDA results. The labels *Online
Training Loss* and *End-of-Epoch Validation Loss* and the plotted values (equal to the
executed history) were verified; the figure was archived outside the repository and is not
committed. V16, V18 and V19 remain planned. During the accepted execution the handoff showed
`section_06_status = READY` and `test_evaluation_status = NOT_EVALUATED`; the candidate
fingerprint was unchanged, the extended history was available, the configuration snapshot was
consistent with the threshold used and the selected device was `cuda`. This is a historical
observation of that execution: the archived report does **not** establish that any currently
running notebook kernel holds a `READY` handoff. Trained weights and executed notebook
outputs were not retained, so Section 07 must verify the handoff again
([Handoff Verification](#handoff-verification)).

**Acceptance.** The runtime report's own criteria RV-01–RV-26: **26 PASS, 0 FAIL, 0 BLOCKED,
0 NOT TESTED** at criterion level; the sub-scenario limits above (exact threshold equality,
alternative thresholds, label correctness, Local CPU and Docker) remain. **NB-41: ACCEPTED**
(actual Local CUDA runtime evidence, supported by the synthetic validation and the independent
source review). **NB-42: ACCEPTED** (actual Local CUDA runtime non-interference evidence,
supported by the synthetic validation and the independent source review). This does **not**
accept NB-01–NB-47 as a whole, Section 07, V16, V18, V19, a classification quality evaluation
or the protected test evaluation.

**Deferred engineering findings** (documentation only; the notebook is not changed):

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-MT-005 | Low | History validation strictness: strict integer type validation of the `epoch` field and format validation of the `sample_order_sha256` string are incomplete. No runtime failure was observed | **DEFERRED** |
| F-MT-006 | Low | Decision threshold traceability: the run result has no explicit threshold field. The threshold actually used (`0.5`) was consistent with the configuration and the handoff snapshot; no runtime inconsistency was observed | **DEFERRED** |
| F-MT-007 | Low | Runtime harness retention: the runtime validation harness scripts were not part of the original evidence archive | **RESOLVED** with documented limitations: the exact scripts are retained in a separate supplemental evidence folder with a manifest and SHA-256 checksums. The three preregistered scripts match their preregistered hashes; the post-execution readout and analysis scripts are not preregistered and keep machine-specific absolute paths. The harness is not to be rerun without a new owner declaration |

#### Remaining validation

- **Completed:** synthetic validation (local CPU, local CUDA, Docker CPU and Docker CUDA) and,
  on 2026-12-02, actual dataset runtime validation on Local CUDA (accepted at report level).
  NB-41 and NB-42 are ACCEPTED.
- **Not performed:** actual extension runtime validation on Local CPU or Docker; real-data
  exact threshold equality and alternative threshold scenarios (synthetic evidence only);
  repeated seeds, splits or machines; a controlled timing benchmark; any protected test
  evaluation; Section 07, V16, V18 and V19.
- The owner declaration for the completed execution is consumed (see
  [Dataset Governance](#dataset-governance)). Any further real-data run needs a new scope
  decision (see [Open Decisions](#open-decisions-for-notebook-implementation)). The default
  stays `s06_training_authorized = False`.
- Historical note: before 2026-12-02 this subsection recorded that no real-dataset run had
  been made with the extension and that the acceptance of NB-41 and NB-42 needed real-data
  validation.

### Section 07 — Neural Network Evaluation & Learning Diagnostics

**Status: PARTIAL.** The [07-A Evaluation Foundation](#evaluation-foundation-07-a) (a
preliminary engineering checkpoint before subsection 07.01) is accepted and closed, and the
[07-B Learning Diagnostics](#learning-diagnostics-07-b) (07.01–07.03) were accepted and closed
after the independent review of commit `50ef1a9`. Subsections 07.04–07.07 are **IMPLEMENTED** as
the [07-C Validation Classification Evaluation](#validation-classification-evaluation-07-c) with
targeted synthetic validation only; its core is accepted at source level but it is **not fully
closed** at the time of its review (its findings F-VC-018, F-VC-019 and F-VC-020 were corrected in 07-F with targeted synthetic evidence and await independent review). Subsection 07.08 and V19 are
**IMPLEMENTED** as the [07-D Probability Calibration](#probability-calibration-07-d). Section
07-D was accepted and closed at the development/source-review level after independent review of
commit `265bfbde9625af1b8793d234e654712b8d3b9859`, with synthetic evidence and documented deferred
findings. Integrated actual runtime remains NOT TESTED. No new final NB acceptance was assigned.
Subsection 07.09 is **IMPLEMENTED** as the
[07-E Protected Test Evaluation](#protected-test-evaluation-07-e) with targeted synthetic
validation only and was accepted at the independent source-review level (commit
`1e833d8b9b7d3b24e59ff8f75ee0896e43a0f6ec`; integrated actual runtime NOT TESTED): no protected test evaluation has been
performed and the actual dataset was neither accessed nor hashed during validation. Subsection
07.10 is **IMPLEMENTED** as the [07-F Model Acceptance & Student
Checkpoint](#model-acceptance--student-checkpoint-07-f) with targeted synthetic validation only;
it awaits independent source review. **SECTION 07 IMPLEMENTATION COMPLETE. SECTION 07 FINAL
INTEGRATED ENGINEERING ACCEPTANCE PENDING:** no integrated actual run, no actual protected test
evaluation and no independent integrated review exist. Section 08 is not implemented and LAB01 as
a whole is not complete.

- **Duration:** 25 minutes (instructor-guided). Subsection 07.08 is supporting
  independent-study material outside these 25 minutes.
- **Purpose:** teach neural network learning behavior, predictive performance and
  generalization. No conventional ML estimator is trained, and no models are compared or
  selected.
- **Learning objectives:** LO-23, LO-24.
- **Prerequisites:** the [metric history extension](#fixed-state-metric-history)
  and a fresh, authorized Section 06 run in the same kernel.

| Subsection | Topic | Duration | Evidence used |
|---|---|---:|---|
| 07.01 | Training & Validation History | 2 min | Training and validation history |
| 07.02 | Accuracy & Loss Learning Curves | 3 min | Training and validation history |
| 07.03 | Generalization, Overfitting & Underfitting | 3 min | History and conceptual figures |
| 07.04 | Logits, Probabilities & Decision Threshold | 2 min | Validation |
| 07.05 | Classification Metrics | 3 min | Validation |
| 07.06 | Confusion Matrix & Error Analysis | 3 min | Validation |
| 07.07 | ROC & Precision–Recall Curves | 3 min | Validation |
| 07.08 | Probability Calibration & Reliability Diagram | Supporting | Validation |
| 07.09 | Protected Test Set — Final Evaluation | 4 min | One test prediction result |
| 07.10 | Model Acceptance & Student Checkpoint | 2 min | Recorded results |
| **Core total** | | **25 min** | |

- **Required order:** [handoff verification](#handoff-verification) → validation diagnostics →
  frozen candidate and declared protocol → [test opt-in](#test-evaluation-opt-in) → one test
  inference → all final test metrics from that one prediction result. Validation diagnostics
  are complete **before** test predictions are accessed.
- **Conceptual scope:** online versus fixed-state measurements; healthy learning, potential
  underfitting, potential overfitting and optimization instability; logits, probabilities and
  the decision threshold; classification and ranking metrics; error types and their business
  meaning; probability calibration (supporting); protected test evaluation. Policies are
  defined in [Model Evaluation Strategy](#model-evaluation-strategy).
- **Mathematical scope:** M5 and M9–M11.
- **Visualizations:** V16 fixed-state loss and accuracy curves and V18 conceptual learning
  patterns are implemented (07-B); V14 is reused as the online loss diagnostic. V15 confusion
  matrix, ROC curve and Precision–Recall curve is implemented for validation predictions (07-C,
  synthetic validation only). V19 reliability diagram (supporting) is implemented for validation
  predictions (07-D, synthetic validation only).
- **Expected learning evidence:** a written conclusion that cites actual validation and final
  test results and their limitations.
- **Student checkpoint:** diagnose the learning behavior from the recorded histories, citing
  the fixed-state curves; explain one business consequence each of a False Positive and a False
  Negative using the confusion matrix; and state one limitation of the evidence.
- **Engineering considerations:** no performance threshold is an acceptance criterion. A
  curve pattern is a possible diagnosis, not proof; one run on one split and seed limits every
  conclusion.

#### Evaluation Foundation (07-A)

**Status: IMPLEMENTED in the notebook; validated on synthetic data only (Local CPU and Local
CUDA). No actual dataset run has been made with it.** The foundation is an engineering
prerequisite, not a curriculum topic: it is a preliminary checkpoint before subsection 07.01 and
does not change the numbering, the learning objectives or the 25-minute allocation of
07.01–07.10. It builds a fail-closed consumer boundary between Section 06 and Section 07.
Section 07 must not consume an unverified, incomplete, stale or inconsistent Section 06 handoff.

**Scope.** Implemented: handoff verification, candidate integrity, an evaluation context, a
prediction result contract, an independent evaluation model, final epoch metric consistency, a
reusable validation prediction result and a repeatable foundation lifecycle. **Not** implemented:
subsections 07.01–07.10, V15, V16, V18, V19, the classification metric suite, calibration,
protected test inference, the test opt-in and lifecycle, threshold selection and Section 08.
Protected test evaluation has not been performed, and Section 07 is not complete.

**Notebook cells.** Sixteen cells were appended after the final Section 06 cell (nine Markdown,
seven code; IDs `s07-overview` and `s07a-*`); the first 219 cells are unchanged, and the
notebook holds no outputs and no execution counts. The functions use the `s07_` prefix and the
dedicated exception `S07EvaluationError`; critical guards raise explicitly and do not rely on
`assert`. Section 06 utilities are reused and not modified. Run All with the default
`s06_training_authorized = False` stops at subsection 06.07, so the foundation cells run only
after an authorized, fresh Section 06 run.

| Function | Responsibility |
|---|---|
| `s07_verify_handoff()` | HV-01 to HV-12, with no model forward pass |
| `s07_build_context()` | An unpublished context with an isolated evaluation model |
| `s07_collect_predictions()` | Training or validation predictions only |
| `s07_verify_prediction_result()` | Contract and internal consistency of a prediction result |
| `s07_verify_final_epoch()` | HV-13: the final history row is reproduced |
| `s07_require_ready_context()` | Freshness and integrity at the time of consumption, with no inference |
| `s07_prepare_evaluation()` | Orchestration and lifecycle |
| `s07_invalidate_context()` | Invalidates a published context in place |

**Handoff verification.** HV-01 to HV-12 run before any model forward pass; any failure
raises and no `READY` context is published. They cover the current authorization (the Section 06
gate is reused; it also invalidates Section 06 when authorization is missing), the handoff
schema and `READY` status, dataset identity at the time of use, the configuration snapshots and
`protect_test_set`, split fingerprints, partition alignment, preprocessing and data-state
fingerprints, the candidate architecture, the candidate fingerprints, the metric history and
the decision threshold. For the history, `s06_check_history()` is reused and a consumer-side
check requires `epoch` to be exactly `int` (booleans and floats are rejected), sequential, and
`sample_order_sha256` to hold 64 hexadecimal characters. The threshold is compared across the
configuration, `s06_decision_threshold` and both snapshots; this does not prove the threshold
used in every historical epoch, because the Section 06 run result has no threshold field.
HV-13 necessarily needs training and validation inference.

**Candidate isolation.** The only candidate is the final epoch of the main configured run; the
controlled experiment is never a candidate, and no model selection, best-epoch selection, early
stopping or additional training happens. The evaluation model is an independent deep copy in
evaluation mode with no gradient tracking and no optimizer; it shares no parameter storage with
the candidate, and `s06_build_model()` is not used because it reseeds the global random states.
The original candidate (parameters, buffers, gradients, mode, optimizer state) is compared
before and after.

**Prediction result.** One function collects `training` or `validation` predictions; any other
partition name, the protected test partition included, is rejected before a loader is built or a
forward pass runs. The arrays come from verified copies in the context, never from the caller.
Each batch makes one forward pass; the `(B, 1)` output shape is checked before the logits are
reduced to one dimension, probabilities come from the raw logits, and predictions use
`sigmoid(logit) >= decision_threshold` with the configured threshold. The loader uses
`shuffle=False`, `drop_last=False` and its own seeded CPU generator. A result holds the
partition, sample count, batch size, sample positions, split and candidate fingerprints,
threshold, logits, probabilities, predictions, targets, duration and a content fingerprint. The
content fingerprint is type-aware: every array contributes its field name, its actual dtype, its
shape and its exact bytes, with no conversion before hashing, so a different dtype or shape can
never produce the same fingerprint. Every consumption revalidates the complete result (schema,
dtypes, shapes, finite values, binary labels, probability and logit consistency, threshold,
alignment, provenance and the stored content fingerprint) without a model forward pass; the
read-only flag on the arrays is only a hint against accidental edits.

**Final epoch consistency.** The final history row is reproduced from the verified candidate;
earlier epochs are never derived from the final model. The rules were declared before the
synthetic validation results were observed:

| Verification | Rule |
|---|---|
| Training and validation loss | Maximum absolute difference `1e-6` |
| Training and validation correct count | Exact equality |
| Sample order | Exact equality |
| Candidate fingerprint | Exact equality |

The loss uses the raw logits, `BCEWithLogitsLoss` and sample weighting that includes an
incomplete final batch. A probability is also checked against `sigmoid(logit)` with an absolute
tolerance of `1e-6`, which covers device-specific rounding; predictions against probabilities
are exact. This is a consistency check of the accepted history, not a model quality evaluation.

**Validation prediction reuse.** One preparation makes one training and one validation
prediction collection (the forward passes equal the number of training batches plus the number
of validation batches). The training result is discarded after the consistency check; the
validation result is kept for later milestones, so validation is not predicted again for each
metric.

**Lifecycle and freshness.** The lifecycle is `NOT_READY → VERIFYING → READY | FAILED`. It is
repeatable and independent of the future protected test lifecycle, which is neither initialized
nor reset here. A new preparation first invalidates the previous context (in place, so a
retained reference becomes invalid too), builds the new context privately and publishes `READY`
only after every verification succeeded; a failed or interrupted preparation leaves no `READY`
context. The consumer guard `s07_require_ready_context()` rejects a missing, non-`READY`,
invalidated or modified context, revoked authorization, a handoff that is no longer `READY`, a
rerun of Section 06 (also when the fingerprints are identical), and a changed candidate,
configuration, threshold, preprocessing state or partition. It also compares the notebook's
in-memory dataset fingerprint with the verified context, the handoff and the configured value;
a missing, malformed or differing value invalidates the context permanently (no dataset file is
hashed during consumption, and no model forward pass runs). A run is identified by retained
references to the main run and the handoff plus a signature that binds the complete ordered
history (all eleven epoch fields with exact types), not by fingerprints alone.

Integrity failures of the published context invalidate it permanently and in place: a changed
cached prediction result, a changed candidate snapshot (the main-run `final_state`, the context's
candidate state or the evaluation model), a history that differs between the main run, the
published history, the handoff and the context, and a changed run or handoff identity or context
digest. Restoring the changed value does not reactivate the context; a fresh successful
preparation is required. Reversible conditions keep their earlier behavior and do not invalidate
the context: a revoked authorization, a handoff that is no longer `READY`, a changed
configuration, threshold, data state or partition, and a Section 06 rerun reference mismatch.
Passing an unrelated stale context reference never invalidates the valid published context.
This is notebook-level integrity protection against mistakes; it is **not** a security boundary
against a user with arbitrary kernel access.

**Synthetic validation (2026-12-02).** Disposable synthetic data only (random labels, 600 rows);
the real data directory was blocked by an audit hook, and authorization was enabled only in
in-memory notebook copies. The fixture metrics are engineering results, not model quality
evidence.

| Fixture | Environment | Configuration | Scenarios |
|---|---|---|---|
| FX-A | Local CPU | batch size 64, threshold 0.5, incomplete final batch | 63 executed, 63 passed |
| FX-B | Local CPU | batch size 1, threshold 0.3 | 62 executed, 62 passed, 1 not applicable (N27) |
| FX-C | Local CUDA | batch size 64, threshold 0.5 | 63 executed, 63 passed |

In total 188 scenarios were executed and 188 passed; one (N27) was not applicable. Each campaign
defines 14 positive and lifecycle scenarios and 49 negative scenarios (189 defined in total).
The executed negative scenarios are 49 (FX-A), 48 (FX-B) and 49 (FX-C). N27 (incomplete
prediction coverage, simulated by dropping the last incomplete batch) cannot apply at batch size
1 because there is no incomplete batch, so it did not execute on FX-B; the same rejection is
exercised on FX-A and FX-C, which have an incomplete final batch. The original result
files of the campaigns were not rewritten; the corrected interpretation is kept in a separate
supplemental evidence archive. The positive
scenarios cover a `READY` context, candidate identity and isolated storage, coverage, the
forward-pass formula, final epoch reproduction with an independent NumPy float64 recomputation,
prediction reuse and freshness with zero forward passes, a non-default threshold, threshold
equality on a hand-built candidate, batch size 1, an incomplete final batch, repeatable
preparation, non-interference (global Python, NumPy and PyTorch CPU and CUDA random states,
original model, optimizer state, a Section 06 training generator, tensors, preprocessing state,
history and configuration) and device placement. The negative scenarios cover a missing, false,
non-`READY` or malformed handoff, dataset, configuration, split and partition mismatches,
preprocessing and tensor mutations, wrong architecture, candidate mutation and experiment
substitution, malformed histories (including boolean and floating-point epochs and an invalid
SHA-256), a changed threshold, invalid logit shapes, non-finite logits, invalid targets,
incomplete coverage, wrong sample order, misaligned or mutated cached results, final epoch loss
and accuracy discrepancies, stale contexts (after a Section 06 rerun, after an identical-fingerprint
rerun and after revoked authorization), a failed preparation after a successful one, and direct
protected test or unsupported partition requests. Structural failures raised before any model
forward pass, DataLoader construction, backward call or optimizer step.

Section 06 outputs (history values, fingerprints and sample order) were bitwise identical with
and without the Section 07 cells in the kernel, on Local CPU and on Local CUDA.

**Targeted mutation testing** (Local CPU, in-memory copies, FX-A): ten mutants were attempted;
nine are reported as valid detections and one (M6) is **inconclusive**. The unmutated control
passed. The mutants skipped the authorization check, the candidate fingerprint verification,
the final epoch verification, the stale-run identity check, the prediction shape verification
and the cached-result integrity check; published `READY` before verification completed;
allowed the protected test partition name (M6); replaced `>=` by `>` (M8); and shared a
training generator. M6 is inconclusive: its recorded failure appears to be an artifact of the
harness (re-executing the state cell created a new exception class, so an exception-type check
failed even for requests the mutation does not affect), and the archived result cannot separate
that from a real behavioral difference. M6 does not demonstrate a protected-test isolation
failure: the context holds no test data and a second guard rejects such a request before any
loader or inference. M8 was detected indirectly, by the secondary result verification that
rejected the inconsistent predictions, not by the scenario's own assertion. The mutation
campaign was not repeated.

**Remaining validation and limits.** There is no actual dataset runtime evidence for the
foundation. Mutation testing ran on Local CPU only, and no Docker validation was run. The
synthetic scenario, mutation and parity campaigns (CPU and CUDA) belong to the implementation of
commit `72127b0` and, before that, to the notebook that preceded the dataset-identity
correction and the integrity correction below; they were **not** rerun against the corrected
notebook. The corrections were verified with targeted synthetic regressions (Local CPU only, one
fixture, no repeated campaign). The
evaluation context is a notebook-level protection. Final epoch consistency verifies the accepted
history, not model quality. NB-44 has implementation and synthetic evidence only and is **not**
accepted. Later milestones (history and learning diagnostics, classification metrics, error
analysis, ranking and calibration, and the protected test evaluation) are separate planned work.

**Protected test handoff limitation.** The evaluation context holds no protected test arrays
directly, but it retains a reference to the source handoff, which does contain them, so they
remain indirectly reachable. Existing fingerprint checks can hash the protected partition
contents without running inference, but 07-A does **not** establish that the handoff's protected
test arrays equal the currently verified protected partition. This is deferred to the protected
test evaluation milestone (07-E), which must verify the dataset file SHA-256 afresh before any
test inference, verify the integrity and alignment of the handoff's protected test arrays, and
verify the candidate and the evaluation protocol before the lifecycle transition. None of this
is implemented in 07-A.

**Integrity correction (2026-12-02, findings F-EF-007 to F-EF-009).** A source review of commit
`72127b0` found three integrity gaps, all confirmed in the source and corrected in the appended
Section 07-A cells only:

| Finding | Gap at `72127b0` | Correction |
|---|---|---|
| F-EF-007 | The prediction digest converted arrays to fixed dtypes before hashing, so an `int64` array `[256, 257]` and a `uint8` array `[0, 1]` (or a reshaped array with the same bytes) produced the same digest; the consumer guard did not rerun the result validator. This is lossy normalization, not a SHA-256 collision. | Type-aware array and tensor fingerprints (field name, actual dtype, shape, exact bytes); the guard revalidates the cached validation result with `s07_verify_prediction_result()` before returning the context. |
| F-EF-008 | HV-10 did not include the fingerprint of `run["final_state"]`, which is copied into the context, and nothing compared it at consumption. | Six candidate sources including the main-run final state snapshot and the published candidate state, with a structural check before any fingerprint; the context's candidate snapshot is an independent copy that is verified before publication (never overwritten to fit) and rechecked at consumption. |
| F-EF-009 | The run signature omitted `epoch`, `optimizer_steps`, `train_accuracy` and `validation_accuracy`; the handoff signature did not bind the history; the guard did not compare the source histories with the context. | The complete ordered history (eleven fields, exact types, row positions) is bound to the run and handoff signatures; the main-run, published, handoff and context histories are compared by content fingerprint at preparation and at every consumption. |

Targeted validation of the corrected working-tree notebook (disposable synthetic data, Local
CPU, no CUDA, no Docker; the previous campaigns were not repeated). Evidence levels are kept
apart. *Unit level*: pure NumPy fixtures, history dictionaries and an untrained model, 8
scenarios, all passed; the digest of commit `72127b0` reproduced the lossy equality on the same
fixtures. *Isolated guard and integrated level*: 34 scenarios on one synthetic fixture
(batch size 64, threshold 0.5, three epochs) passed, covering cached results, candidate
snapshots, history copies, the preserved authorization and stale-reference behavior, and the
unavailable protected test inference; a real second Section 06 execution with identical
fingerprints was still rejected as a stale run. Every consumption and rejected preparation showed
zero model forward calls (rejected preparations hash the file once, as before), zero backward
calls, zero optimizer steps, zero DataLoader constructions, unchanged random states and an
unchanged original candidate and optimizer. Three complete Section 06 executions (six model
trainings) were needed; one of them repeated the group of candidate snapshot scenarios after a
harness defect was found and logged in the evidence archive.

Targeted mutation testing used function-level mutants in the running kernel (the exception
class is never re-created). Single-layer mutants that are shadowed by a second layer are
reported as redundant, not as detected: restoring the lossy digest alone (detected by the unit
level, redundant at consumer level), removing the revalidation (detected: the stored content
fingerprint and an invalid duration), both together (detected: the original gap is reproduced),
removing the final state snapshot term (detected after publication; the pre-publication layer is
redundant), additionally removing the pre-publication verification (detected), restoring the
previous signatures (redundant) and additionally removing the history comparison (detected). No
mutant escaped and none was inconclusive. These results belong to the corrected working-tree
notebook and are not evidence for commit `72127b0`.

Remaining limitations: the correction was validated on synthetic data and Local CPU only; there is
no actual dataset, CUDA or Docker evidence for it; F-EF-002 remains **PARTIALLY RESOLVED** and
F-EF-006 remains **DEFERRED TO 07-E**; NB-41 and NB-42 acceptance is unchanged and NB-44 final
acceptance remains pending until a post-commit source review. Section 07 is not complete.

#### Learning Diagnostics (07-B)

**Status: IMPLEMENTED in the notebook; targeted synthetic validation only. No integrated notebook
runtime, no actual dataset run, no protected test evaluation.** Section 07-A was accepted and
closed after the independent review of commit `d162185`. 07-B implements subsections 07.01–07.03
(2 + 3 + 3 minutes, unchanged), the figures **V16** (fixed-state loss and accuracy learning
curves) and **V18** (four conceptual patterns), and reuses **V14**. The scope statements of the
07-A subsection above describe what 07-A itself does not implement. Section 07 is not complete,
and 07-B is not independently accepted before the post-commit source review.

**Closure (2026-12-03).** Section 07-B was accepted and closed after the independent review of
commit `50ef1a9`. The status paragraph above is the historical state at implementation and is
kept. The closure covers the 07-B scope only: no integrated runtime evidence (level I) exists,
NB-43 is not accepted, and no new final NB acceptance is assigned.

**Notebook cells.** Eight cells were appended after the last Section 07-A cell (`s07-01-history`,
`s07-01-history-code`, `s07-01-summary-code`, `s07-02-curves`, `s07-02-curves-code`,
`s07-03-generalization`, `s07-03-patterns-code`, `s07-03-interpretation`): 243 cells in total,
140 Markdown and 103 code. The first 235 cells (Sections 00–06 and 07-A) are unchanged; there are
no outputs and no execution counts. The functions use the `s07_` prefix and the existing
`S07EvaluationError`; Section 06 and 07-A code is not modified, and no dependency is added.

**Verified context consumption.** Every cell that shows actual results calls the existing 07-A
guard `s07_require_ready_context()` immediately before consuming the history and uses only the
`training_history` of the context it returns, never `s06_history`, `s06_main_run["history"]`,
`s06_handoff["main_training_history"]` or an earlier cell's variables. The guard result is held
in a function-local variable; the published `s07_context` is never assigned or modified. Derived
results live in one dictionary, `s07_diagnostics`, stamped with the context id and the history
fingerprint they came from; a failed guard, or a newer context, withdraws everything derived from
an earlier one, and every table and figure prints that provenance. A missing or stale context
stops the cell before anything is published. Python cannot withdraw outputs that Jupyter has
already rendered; the provenance line identifies them. The Section 06 V14 cell reads the
unverified Section 06 history, is unchanged, and is therefore not fresh 07-B evidence.

**History table and summary.** `s07_build_history_table()` returns an independent six-column
table (`epoch`, `train_loss`, `train_eval_loss`, `validation_loss`, `train_accuracy`,
`validation_accuracy`) from a history that satisfies the 07-A eleven-field contract (it reuses
`s07_history_digest()` and `s07_history_strict_check()`, and additionally requires finite
metrics and accuracies within `[0, 1]`); order, precision and the source history are preserved,
and nothing is sorted, filled or repaired. `s07_summarize_history()` reports, per series, the
first (epoch 1, after the first training epoch, not an untrained baseline) and final value and
the signed absolute change; for losses `relative_reduction_pct = (first − final) / first × 100`
(negative when the loss increased; undefined with an explicit reason when the first loss is
zero); for accuracies `accuracy_change_pp = (final − first) × 100` in percentage points. The
online `train_loss` is summarized in a separately labeled row.

**Generalization gaps and the minimum validation loss.** `loss_gap = validation_loss −
train_eval_loss` and `accuracy_gap_pp = (train_accuracy − validation_accuracy) × 100`, per epoch
and as the final value, both fixed-state, signed and never clamped; the online loss is not used.
The minimum validation loss and its epoch (the earliest epoch on an exact tie) are a historical
diagnostic only: they never select a candidate, restore a checkpoint or stop training, and the
candidate remains the final epoch of the main configured run.

**Figures.** V16 is one figure with two panels, drawn from the verified main-run history only: the
fixed-state training and validation loss (`train_eval_loss`, `validation_loss`) and the accuracy
(`train_accuracy`, `validation_accuracy`, axis `[0, 1]`), with the actual epochs only, no
smoothing, interpolation, fit, best-epoch marker, online loss, experiment series or test curve.
V18 is a separate 2 × 2 figure of deterministic mathematical curves (healthy learning, potential
underfitting, potential overfitting, optimization instability) without model, metric values or
numeric ticks and with the disclaimer *Conceptual illustrations — not measured model results*;
it does not use the evaluation context. The Markdown reads the curves as observations first and
possible explanations second; there is no automatic diagnosis, no threshold and no new
acceptance gate, and the 07.10 checkpoint is unchanged.

**Validation methodology and strict execution budget.** The milestone was validated without any
model execution. *Unit level (U):* pure functions on deterministic history fixtures with
independently derived exact arithmetic (10 scenarios). *Visualization level (V):* exact plotted
data, labels, legends, limits and the conceptual disclaimer of the figure objects, plus rendered
synthetic images inspected for readability (7 scenarios). *Isolated caller integration (G):* the
real cell sources executed with a test double in place of the guard, which validates the callers
only and **not** the real 07-A guard (7 scenarios). All 24 scenarios passed. Five plausible
regressions were checked as six targeted mutants (loss gap from the online loss; V16 from the
online loss; reversed accuracy-gap direction; missing percentage-point conversion in the accuracy
change and in the accuracy gap; missing guard call with a stale history): all six were detected
by an arithmetic, figure-data or call-count assertion, none by an error message alone. The
observed counts of the prohibited operations are all **zero**: Section 06 executions, model
trainings, forward calls, optimizer updates, backward calls, foundation preparations, dataset
accesses, dataset file hashes, CUDA runs and Docker runs; the validation process never imported
`torch` or the project package. The validation harness itself ran three times because of two
harness and candidate defects found during the work, which the evidence archive documents (the
first run is retained unchanged).

| Criterion group | Evidence level | Status |
|---|---|---|
| LD-01, LD-02 (verified context required, missing or stale context rejected) | G, S | PASS in the targeted scope |
| LD-03 to LD-10 (ordered and unchanged history, first and final values, loss and accuracy changes, gaps, minimum epoch) | U | PASS |
| LD-11 (V14 reused and interpreted) | S | PASS |
| LD-12, LD-13 (V16 series), LD-14 (V18 patterns), LD-15 (separation) | V, G | PASS |
| LD-16 (no unsupported diagnostic claims), LD-17 (no training or inference), LD-18 (235 cells preserved) | S, counters | PASS |
| Integrated runtime (I) | none authorized | **NOT TESTED** |

**Limitations and deferred validation.** There is no integrated runtime evidence: the real 07-A
guard, the real Section 06 history and a rendering from an actual run were not exercised, and
this validation does not replace them. NB-43 has implementation and targeted synthetic evidence
and is **not** accepted; NB-33 and NB-44 receive supporting evidence only; no new final NB
acceptance is assigned, and the NB-41 and NB-42 acceptance is unchanged. F-EF-002 remains
**PARTIALLY RESOLVED** and F-EF-006 **DEFERRED TO 07-E**. Two further findings of the earlier
engineering reviews, **F-EF-010** (a documented process deviation) and **F-EF-011** (a deferred
validation efficiency improvement), had not been documented in this repository before; they are
recorded here by their review classification only.

#### Validation Classification Evaluation (07-C)

**Status: IMPLEMENTED in the notebook; targeted synthetic validation only (levels U, V, G, S).
Integrated runtime validation (I) is NOT TESTED. No actual dataset run, no protected test
evaluation, no new final NB acceptance.** 07-C implements subsections 07.04–07.07 (2 + 3 + 3 + 3
minutes, unchanged) and the figure **V15** on the **validation** prediction result that the 07-A
foundation stores. The change awaits independent review.

**Notebook cells.** Twelve cells were appended after `s07-03-interpretation` (the first 243
cells are unchanged in full JSON representation): `s07c-overview`, `s07-04-logits`,
`s07c-primitives-code`, `s07c-evaluation-code`, `s07-04-scores-code`, `s07-05-metrics`,
`s07-05-metrics-code`, `s07-06-confusion`, `s07-06-confusion-code`, `s07-07-curves`,
`s07-07-curves-code` and `s07-07-checkpoint`. The notebook holds 255 cells (146 Markdown, 109
code) without outputs or execution counts. No dependency is added and no existing cell is edited.

**Guarded consumption without reuse.** `s07_acquire_validation_evaluation` is the only function
that calls the 07-A guard `s07_require_ready_context()`, once per call. The guard already
revalidates the cached validation prediction result, so 07-C does not verify it a second time.
Every display entry point takes the cached result of **that** call, recomputes all lightweight
metrics and publishes derived results (`s07_validation_evaluation`) only after every computation
and consistency check succeeded. Published derived results are for inspection only and are never
read back as a source; a guard or computation failure clears them. The provenance has seven
fields: context id, dataset fingerprint, candidate fingerprint, validation split fingerprint,
prediction content fingerprint, configured decision threshold and history fingerprint. There is
no completion flag.

**Metric contract.** Positive class `1 — Late Delivery`. Results carry one of four statuses:
`DEFINED`, `UNDEFINED`, `INFINITE` or `NOT_APPLICABLE`, with a reason and a JSON-safe
representation; an undefined value is never replaced by 0 or 1. Metrics: Binary Cross-Entropy,
Accuracy, Precision, Recall, F1, Specificity, Balanced Accuracy, ROC-AUC (primary) and Average
Precision. F1 is `2·TP / (2·TP + FP + FN)` and is undefined only when that denominator is zero (an
undefined Precision does not make a defined F1 undefined). ROC-AUC needs both classes. Average
Precision needs at least one positive: with only positives it is 1.0 by construction and carries a
limitation (class discrimination cannot be established). Ranking metrics use the raw logits, never
hard predictions or saturated probabilities. Brier Score and the Matthews Correlation Coefficient
are not part of 07-C (Brier Score is deferred to 07-D; the coefficient is deliberately excluded).

**Analytical references.** Arithmetic only. The majority class and the constant probability come
from the verified **training** targets (positive prevalence above one half selects class 1; an
exact tie selects class 0). Constant-prevalence BCE is `INFINITE` (`+Infinity`, no clipping) when
the training prevalence is 0 or 1 and the evaluated partition contains the other class, and 0 when
it does not. The constant-score Average Precision and the random-ranking ROC-AUC references are
`NOT_APPLICABLE` when the evaluated partition contains one class only. References are never
acceptance thresholds.

**Binary Cross-Entropy.** `s07_bce_from_logits` is a standalone CPU float32 utility that keeps the
original `(N, 1)` shape, batch partitioning and sample-weighted accumulation (incomplete final
batch included) and has no dependency on Section 06 globals; `s07_weighted_loss` is unchanged.
Three evidence tiers are kept apart: (1) equivalent-CPU-implementation parity with the existing
utility (exact equality expected and observed on the synthetic cases), (2) an independent float64
oracle (absolute `1e-6` for moderate logits, relative `1e-6` for logits of magnitude up to 1000,
because float32 cannot reach an absolute `1e-6` at a loss near 150), and (3) consistency with the
verified final history on an actual run, which is **NOT TESTED**. `S07_LOSS_TOLERANCE = 1e-6` is
unchanged and is not claimed for all finite logits or across devices. The recomputed correct
count must equal the history accuracy and the final-epoch verification record exactly.

**Visualization V15.** Fixed-threshold confusion matrix (raw counts as the primary annotation;
rows are the actual and columns the predicted class), continuous-logit ROC curve and
continuous-logit Precision–Recall curve, applicable reference lines only and a provenance line. A
curve that is not defined is explained in text and not drawn. No operating-point marker is drawn
and no threshold is searched, selected or recommended.

**Targeted synthetic validation (2026-12-03).** CPU only; fixture families CF-A to CF-J
(32 tests: unit U, visualization V, isolated guard-caller G), a static verification S (46
notebook checks and 4 README checks) and exactly eight mutations M21–M28 with the unmutated control retained. The unmutated
control passed 32 of 32 tests; all eight mutations were classified **DETECTED**; the prohibited
execution counters were zero (Section 06 executions, model constructions and training, model
inference, backward calls, optimizer updates, DataLoader iterations, foundation preparations,
actual dataset access and hashing, protected test operations, CUDA and Docker). The first run
(preregistered harness) failed one visualization test because the Precision–Recall oracle
assumed a truncated curve that scikit-learn 1.9.1 does not return; that run, the preregistered
scripts and both dated amendments (the oracle, and a text-matching false positive in a static
check) are retained unchanged in the evidence archive outside the repository, and the mutation
campaign was executed only after the amended control was clean. The earlier unapproved
scratchpad implementation was not used as evidence.

| Criterion group | Evidence level | Status |
|---|---|---|
| VC-01, VC-02 (verified context required, missing or stale context rejected), VC-03 (cached predictions reused) | G, S | PASS in the targeted scope |
| VC-04 to VC-07 (positive class, configured threshold, confusion orientation and counts) | U, V | PASS |
| VC-08, VC-10 to VC-12 (BCE from raw logits tiers 1–2, Accuracy, Precision, Recall, F1, Specificity, Balanced Accuracy) | U | PASS |
| VC-09 (BCE consistency with the final history) | U for the check itself | tolerance unchanged; actual-run consistency **NOT TESTED** |
| VC-13 to VC-18 (explicit undefined results, ROC-AUC, Average Precision, references and boundaries) | U, G | PASS |
| VC-19, VC-20 (V15 matrix, ROC and Precision–Recall data) | V, G | PASS |
| VC-21 to VC-23 (assumption wording for business errors, no threshold selection, zero prohibited executions) | S, counters | PASS |
| VC-24 (243 existing cells preserved) | S | PASS |
| Integrated runtime (I) | none authorized | **NOT TESTED** |

**Limitations and deferred validation.** The real 07-A guard, the real Section 06 run and
actual dataset values were not exercised; the guard was a stand-in and the figures were rendered
from synthetic data. Business error costs are assumptions for discussion. NB-29 has
implementation and synthetic evidence only and is **not** accepted; NB-27, NB-28, NB-33 and NB-46
receive supporting evidence only; no new final NB acceptance is assigned. Earlier findings are
unchanged (F-EF-002 PARTIALLY RESOLVED, F-EF-006 DEFERRED TO 07-E, F-EF-010 and F-EF-011
recorded). The 07-C review findings **F-VC-001** (authorization deviation: implementation was
started in a scratch area before explicit engineering approval and was not used as evidence),
**F-VC-002** to **F-VC-013** (F1 semantics, Average Precision conditions, scope, references,
BCE evidence tiers, validation contract, provenance, redundant verification, mutation M21,
saturation fixture, derived-result freshness, single-class Precision–Recall policy) are
addressed in this implementation and await the independent review.

**Correction note (07-F, 2026-12-03; limited exception to append-only).** The two cells
`s07-04-scores-code` and `s07-07-curves-code` were corrected and the execution-evidence wording
above is clarified. **F-VC-018:** the Precision–Recall curve is now drawn with `step(where="post")`;
recall is returned in descending order and `precision[i]` holds across the recall interval to the
left of point `i`, which is exactly the Average Precision step sum, and no trapezoidal area is
presented as Average Precision (targeted synthetic evidence: the drawn step area equals Average
Precision within `1e-12`, and the pre-correction rendering is reproduced as a negative control
whose area equals the trapezoid). **F-VC-019:** the 07-C provenance text now shows all seven
fields, adding the candidate fingerprint and the validation split fingerprint prefixes (negative
control: the pre-correction text lacked both). **F-VC-020 (evidence wording):** in the paragraph
above, the 07-C validation reported the prohibited counters as zero without separating instrumented
from static evidence. The retained 07-C archive (`execution_counts.json` and the pre-commit
record) shows that the **instrumented counters** were DataLoader iterations, `Tensor.backward`,
optimizer constructions, `nn.Linear` and `nn.Sequential` constructions (not every `nn.Module`),
`torch.cuda` lazy initialization, subprocess launches and dataset-path opens (all 0), whereas
Section 06 executions, model inference, foundation preparations, dataset hashing and protected
test operations were **static or procedural** conclusions (forbidden names absent from the new
code; no notebook cell executed), not counters. Everything else in this subsection keeps its
implementation-time wording.

#### Probability Calibration (07-D)

**Status: IMPLEMENTED in the notebook; targeted synthetic validation only (levels U, V, G, S).
Integrated runtime validation (I) is NOT TESTED. No actual dataset run, no protected test
evaluation, no calibration fitting, no new final NB acceptance.** 07-D implements subsection
**07.08** (supporting independent-study material outside the 25-minute core; no duration changes)
with the binary Brier Score, ten fixed probability bins, bin statistics and the figure **V19** on
the **validation** prediction result that the 07-A foundation stores. The change awaits
independent review. The 07-C subsection above keeps its implementation-time wording; its current
status is stated in the Section 07 status paragraph.

**Notebook cells.** Six cells were appended after `s07-07-checkpoint` (the first 255 cells are
unchanged in full JSON representation): `s07-08-calibration`, `s07-08-brier`,
`s07-08-brier-code`, `s07-08-binning-code`, `s07-08-v19-code` and `s07-08-interpretation`. The
notebook holds 261 cells (149 Markdown, 112 code) without outputs or execution counts. No
dependency is added, no existing cell is edited and `s06_training_authorized` remains `False`.

**Brier Score.** `Brier = (1/N) Σ (p_i − y_i)²` over the stored validation probabilities and
binary targets, computed in float64; never from logits or hard predictions. The range is
`[0, 1]`; single-class targets and a single sample are valid and carry a stated limitation.
Invalid input (empty, non-1-D, length mismatch, non-finite, outside `[0, 1]`, non-binary targets,
unsupported dtypes) is rejected and **never clipped or repaired**. A scikit-learn cross-check
(float64 arrays, positional call with `pos_label=1`) must agree within `1e-12`. The Brier Score
reflects calibration **and** discrimination; it is not a calibration measure on its own and no
acceptance threshold is defined.

**Fixed binning.** The edges are `np.arange(11, dtype=np.float64) / 10`: B0 `[0.0, 0.1)` to B8
`[0.8, 0.9)` and B9 `[0.9, 1.0]`. Membership uses `np.searchsorted` over the internal edges with
`side="right"`, so `0.0` belongs to B0, `1.0` to B9 and a value equal to an internal edge to the
upper bin. There is no epsilon, rounding, clipping, adaptive or quantile binning. Probabilities
are stored as float32 and compared as exact float64 values, so `float32(0.7)` and `float32(0.9)`
fall below their float64 edges and land in B6 and B8; this is intentional and documented, not
corrected. Each bin reports `bin_id`, edges, `sample_count`, `positive_count`,
`mean_probability`, `observed_positive_rate` and the signed `calibration_gap`
(`observed_positive_rate − mean_probability`). An **empty bin** has zero counts, three `None`
values and status `NOT_APPLICABLE`; it is never reported as an observed zero. No Expected or
Maximum Calibration Error, Brier decomposition or skill score is computed.

**Guarded consumption without reuse.** `s07_acquire_calibration_evaluation` is the only function
that calls the 07-A guard `s07_require_ready_context()`, once per display invocation, and it does
not verify the cached result a second time. The display takes the cached `probabilities` and
`targets` of **that** call, recomputes everything, builds the figure and publishes the derived
result (`s07_publish_calibration_evaluation`) **only after** every step succeeded; a failure before
publication clears the published container and closes the partial figure (a failure of the display
after publication is distinguished, see the 07-F correction note below). The published container is never
read back as a source. The 07-C acquisition and container are not used. Seven provenance fields
(context, dataset, candidate, validation split, prediction content, configured threshold and
history) are published and the displayed provenance carries every fingerprint prefix; the
threshold is identity metadata and never influences a value. Jupyter output that was already
rendered cannot be withdrawn by Python.

**V19.** Two panels: the reliability diagram (non-empty bins only, mean predicted probability
against observed positive rate, ideal diagonal, no connecting line, fit or interpolation, both
axes `[0, 1]`, bin labels) and the raw sample count of every bin, including empty ones. The
legend sits outside the data area. Figures were rendered from synthetic data only and each
retained render was inspected visually.

**Validation (synthetic only).** A frozen preregistration, 24 targeted tests, a static
verification and five mutations (M29–M33) were run with no model, no Section 06 execution, no
foundation preparation, no DataLoader iteration, no dataset access and no calibration fitting.
The independent oracles are hand-derived values, an exact-rational (`fractions.Fraction`) Brier
and bin oracle against the actual float64 edges, `math.fsum` and scikit-learn. The largest
observed absolute difference to any oracle was below `1e-15` (tolerance `1e-12`). All five
mutations were detected. **Measured counters:** `torch` not imported, no subprocess launch, no
dataset-like path opened, no `sklearn.calibration` module loaded. The remaining zero-execution
statements are static or procedural conclusions, not counters. The first visual inspection found
legend, label and tick defects that the structural assertions had not caught; amendment A-01
fixed them and the full campaign was repeated (the first run is retained in the evidence archive).

| Criterion group | Evidence | Result |
|---|---|---|
| CAL-01, CAL-02 (verified context required, missing or stale context rejected) | G, S, M33 | PASS in the targeted scope |
| CAL-03 (cached probabilities and targets reused) | G, S | PASS |
| CAL-04, CAL-05, CAL-06 (Brier value, range, single-class semantics, invalid inputs) | U, G, M29 | PASS |
| CAL-07, CAL-08 (ten fixed bins, boundary assignment including float32 values) | U, V, S, M30 | PASS |
| CAL-09, CAL-10 (sample and positive count conservation) | U, V | PASS |
| CAL-11, CAL-12 (bin mean and observed rate, empty bins) | U, V, M31, M32 | PASS |
| CAL-13 (V19 coordinates and support counts) | V | PASS |
| CAL-14 (fresh derived results and provenance) | G, S | PASS |
| CAL-15 (no calibration fitting and no unsupported claim) | S | PASS |
| CAL-16 (zero prohibited executions, existing cells preserved) | measured counters, S | PASS |
| Integrated runtime (I) | none authorized | **NOT TESTED** |

**Limitations and deferred items.** The real 07-A guard, the real Section 06 run and actual
validation predictions were not exercised; the guard was a stand-in and every figure came from
synthetic data. One split and one seed are limited evidence; low-support bins are noisy. NB-47
has implementation and synthetic supporting evidence only and is **not** accepted; no new final
NB acceptance is assigned. Not implemented: Expected and Maximum Calibration Error,
recalibration, subsections 07.09 and 07.10 and the protected test evaluation; Section 07 is not
complete. The 07-C findings **F-VC-018** (Precision–Recall curve rendering convention),
**F-VC-019** (incomplete displayed provenance in the 07-C formatter; 07-D displays every
fingerprint prefix in its own formatter) and **F-VC-020** (execution-evidence wording) remain
**OPEN AND DEFERRED**; 07-C was not modified (historical 07-D wording; the 07-F corrections are
recorded in the notes of the 07-C and 07-D subsections).

**Correction note (07-F, 2026-12-03; F-CAL-008).** The cell `s07-08-v19-code` was corrected. The
guarantees are now exactly these. (1) Every call withdraws any earlier published calibration
result **first**, so a failed or interrupted call can never leave a stale result that looks newly
calculated. (2) A failure or interruption (including `KeyboardInterrupt`) in the guard, the
computation, the figure construction or the publication clears the container and closes the
partial figure; ordinary failures are re-raised as `S07EvaluationError` stating that no result was
published, interruptions propagate unchanged. (3) A failure of the display (table, text or
`plt.show()`) **after** publication is reported as a display failure: the published derived result
is valid and unchanged and the figure is closed in a `finally` clause. (4) The figure is always
closed. Python cannot withdraw output that Jupyter already rendered. Targeted synthetic evidence
(Agg rendering; success, display failure after publication, figure failure, stale or failing
guard, and interruptions in the guard, the figure and the display) with negative controls that
reproduce the two pre-correction defects (a stale result surviving an interrupted guard and a figure
leaking on an interrupt) is in the 07-F evidence archive; the actual runtime is NOT TESTED.

#### Protected Test Evaluation (07-E)

**Status: IMPLEMENTED in the notebook; targeted synthetic validation only (levels U, V, G, S).
Integrated runtime validation (I) is NOT TESTED. The protected test partition has NOT been
evaluated, the actual dataset was neither accessed nor hashed, no neural network was constructed
or run, and no new final NB acceptance is assigned.** 07-E implements subsection **07.09**
(within the existing 4 minutes; no duration changes) as a default-deny, single-use evaluation
lifecycle. The independent source review accepted this milestone (commit `1e833d8b9b7d3b24e59ff8f75ee0896e43a0f6ec`; integrated actual runtime NOT TESTED); the later 07-F wording corrections of some of its cells are listed in the 07-F subsection. The 07-D subsection above keeps its
implementation-time wording. Section 07-D was accepted and closed at the development/source-review
level after independent review of commit `265bfbde9625af1b8793d234e654712b8d3b9859`, with
synthetic evidence and documented deferred findings. Integrated actual runtime remains NOT TESTED.
No new final NB acceptance was assigned.

**Notebook cells.** Twelve cells were appended after `s07-08-interpretation` (the first 261 cells
are unchanged in full JSON representation): `s07-09-overview`, `s07e-lifecycle`,
`s07e-state-code`, `s07e-validation-code`, `s07e-protocol`, `s07e-protocol-code`,
`s07e-preflight-code`, `s07e-prediction-code`, `s07e-execution-code`, `s07-09-results`,
`s07e-results-code` and `s07-09-limitations`. The notebook holds 273 cells (154 Markdown, 119
code) without outputs or execution counts. No dependency is added and no existing cell is edited.
`S07_PARTITIONS`, the 07-A collector, verifier and context are unchanged, `s06_training_authorized`
remains `False` and `s06_test_evaluation_status` is not assigned. This paragraph states the 07-E inventory; 07-F later made the
narrowly scoped corrections listed in its own subsection to some of these cells.

**Opt-in and entry point.** Only `s07_run_protected_test_evaluation(protocol_fingerprint,
authorize=False)` can start the protected inference. It is **defined but never called by any
notebook cell**, so Run All cannot reach it. It needs the exact boolean `True` (omission, `False`,
`1`, `"yes"`, `np.True_`, `[True]` and `None` are all refused), a 64-character hexadecimal protocol
fingerprint and then the full preflight. The opt-in is methodological: it is not authentication,
it verifies no license, and using it on the actual dataset needs the project owner's separate
authorization ([Dataset Governance](#dataset-governance)).

**Lifecycle.** `NOT_EVALUATED` → `IN_PROGRESS` → `COMPLETED` or `FAILED`; the transition table
`S07E_TRANSITIONS` is the single authority and `s07e_transition` the only writer. There is **no
reset, retry or force option**. The state is initialized only if it does not exist, so re-running
the initialization cell, Section 06 or the foundation does not reset it. A deterministic SHA-256
seal detects **accidental** modification only; an unknown, malformed or inconsistent state fails
closed and is never repaired, and a corrupted `COMPLETED` record rejects consumption without
restoring any right. Changing the protocol, context, candidate or splits never restores a consumed
right. A separate transient invocation guard rejects overlapping and reentrant calls, also during
preflight, without queueing; releasing it never resets the lifecycle. No thread-safety and no
cross-kernel claim is made. **`s06_test_evaluation_status` is the historical Section 06 handoff
field; it stays `NOT_EVALUATED`, is not modified and is not this lifecycle.**

**Candidate freeze and protocol.** `s07e_build_protocol` builds a plain 29-field protocol from one
verified 07-A context: candidate, run, handoff, dataset and configuration identities, the split and
data-state identities, the test sample count (positions only), the frozen training reference counts
(`samples`, `positives`), the validation completion evidence, the threshold and its convention,
batch size, device, architecture and the metric, reference, figure, calibration, forward,
immutability and repeat policies. Its fingerprint is a SHA-256 over a strict canonical encoding
(`s07e_canonical_bytes`: no `default=str`, NumPy scalars rejected). The fingerprint is an **audit
identity, not a permission key**. `context_id` is part of it, so re-preparing the foundation
invalidates an earlier protocol and the new fingerprint must be copied; this never grants a new
evaluation.

**Validation completion.** `s07e_validation_completion` recomputes the 07-B history diagnostics,
the 07-C classification evaluation and the 07-D calibration report from the verified context with
the existing pure functions. No published container is read, no figure is rendered and no
prediction is made. It shows that the diagnostics **can be reproduced** from the verified context;
it does **not** prove that anybody inspected them. Preflight verifies again that the frozen
evidence still belongs to the current verified context.

**Preflight order.** Lifecycle eligibility; **one** call of the 07-A guard; `protect_test_set`;
fresh validation evidence; the protocol is rebuilt and compared with the authorized fingerprint;
evaluation-model checks; a **fresh SHA-256 of the dataset file compared with all five identity
sources** (configuration, notebook, handoff, context, protocol; the first file access); the
**protected partition verification** (23 comparisons: ordered positions, uniqueness, overlap and
coverage, split and data-state identities, raw index, order and content, transformed feature
content, dtype, shape and finiteness, reproduction by the fitted preprocessor, target content, dtype,
index and order, and the combined target identity), followed by an **independent read-only
snapshot** that shares no storage with a source array; a non-interference baseline; and a second
eligibility check immediately before `IN_PROGRESS`. Any failure leaves the lifecycle unchanged and
no forward call is made.

**Inference.** `IN_PROGRESS` is set **before** the first forward call. The collector needs the
execution-scoped capability of the active invocation (direct, forged and replayed calls are
refused; methodological only). It slices the snapshot in order with exactly one `model(batch)` call
site, `ceil(N / batch_size)` forward calls, `torch.inference_mode()`, no `DataLoader`, no shuffle,
no dropped final batch, no backward pass, no optimizer and no retry. Every batch is checked (shape
`(B, 1)`, float32, finite, input unmodified) and the observed forward count is compared with the
expected count.

**Record and publication.** After the 13-field result verification and the non-interference checks
(original training state, isolated evaluation model, gradients, optimizer state and RNG state), one
atomic update publishes the complete record together with `COMPLETED`. `s07_result_digest` is
unchanged; a separate record-level digest binds the protocol, the content digest, the duration, the
counts, the frozen training reference counts, the identities and the historical metadata. An
interruption after `IN_PROGRESS` leaves `FAILED` or a blocking `IN_PROGRESS`. A metric or display
failure after `COMPLETED` never downgrades the state, and a retry uses only the same verified
stored result. **(07-F, F-PTE-011)** After a failure past `IN_PROGRESS` a **best-effort failure-path
non-interference comparison** against the baseline already captured is recorded in the failure
text as `VERIFIED_UNCHANGED`, `CHANGE_DETECTED` or `COULD_NOT_COMPLETE`. It never repairs anything,
never retries, never restores `NOT_EVALUATED`, never downgrades `COMPLETED` and never hides the
original exception; it does not claim that no change occurred when it could not be completed.

**Final test metrics.** `s07e_show_protected_test_results` consumes only the verified stored record
and never calls the guard, the collector, the model or the entry point. Metrics: Binary
Cross-Entropy, Accuracy, Precision, Recall, F1-Score, ROC-AUC and Average Precision (core) and
Specificity, Balanced Accuracy and the Brier Score (supporting), plus the seven analytical
references from the frozen training counts and the integer confusion matrix, with undefined,
infinite and not-applicable statuses preserved. No test-side figure, reliability diagram, bin,
Expected or Maximum Calibration Error, recalibration, threshold analysis or recommended threshold
exists. **(07-F, F-PTE-009)** The stored record is identified by the context id, the candidate
fingerprint, the run signature, the dataset fingerprint, the history digest and the handoff
signature, never by the candidate fingerprint alone. It is **current** only when every field equals
the available context **and** the caller states that the context was verified in this kernel (the
results display makes no guard call, so it reports matching identifiers as *not re-verified*); with
no usable context it is reported as unrelated to any current candidate; if any field differs it is
a **historical result** and is never relabelled as the current candidate or run, even when the
candidate fingerprints are identical.

**Validation (synthetic only).** A frozen preregistration, 117 targeted fixtures (families PT-A to
PT-L; 1358 recorded assertions), a static verification and ten mutations (M34–M43) were run with a
deterministic recording **callable** that returns predefined logits (a plain class, not an
`nn.Module`), tiny synthetic CPU arrays, a controlled stand-in for the file-hashing operation and
for the 07-A guard, and the production definitions of everything else. **No neural network was
constructed or run, no Section 06 execution took place, the actual dataset was neither opened nor
hashed and no protected test evaluation was performed.** Two harness launches were used of the
approved three. Launch 1 passed 110 of 117 fixtures; the seven failing fixtures (PT-I1 to PT-I7) all
failed the same single assertion, a wrong preregistered expectation (a refused repeat request
enters preflight once and is refused at its first step; the guard, the hash provider and the
collector were correctly not reached). Amendment A1 corrected that expectation and two classifier
details, and launch 2 passed all 117 fixtures. Both runs and the amendment are retained in the
evidence archive. The measured orchestration totals
equalled the preregistered totals exactly (132 entry-point attempts, 119 protocol declarations, 22
result displays, 160 synthetic-callable invocations; these are not neural-network forward calls).
The independent pure-Python oracle (`fractions.Fraction`, `math.fsum`) agreed with the notebook
within `1e-12` for threshold, ranking and reference values (observed `1.1e-16`) and within `1e-6`
for the float32 BCE and Brier Score (observed `6.6e-8`). All ten mutations were **detected**.
Attribution to the intended defect was reviewed from the retained outcomes: in M34–M36, M38–M40,
M42 and M43 the mutant exhibited the intended defect (a refusal removed, or a state, record or
counter observably wrong; in M40 two fixtures were stopped later by a downstream collector check,
after the lifecycle had already been consumed); M37 reached the guard and the file-hash provider
that the intended rule must prevent (the transition table then still refused the transition); **M41 was
detected through a second, independent invariant of the collector** (the collector itself refuses to
run unless the state is `IN_PROGRESS`), so the observation "state at the first forward call" could
not be produced by that mutant. **Measured counters:** `nn.Module` construction and call, `DataLoader`
construction, backward calls, optimizer construction, CUDA calls and subprocess launches were all 0,
no dataset-like path was opened and no `sklearn.calibration` module was loaded. The remaining
zero-execution statements are static or procedural conclusions, not counters.

| Criterion group | Evidence | Result |
|---|---|---|
| PTE-01 to PTE-05 (verified context, fresh validation evidence, candidate freeze, canonical protocol) | U, G, S, M38 | PASS in the targeted scope |
| PTE-06, PTE-07 (default deny, exact boolean opt-in, never called by a cell) | G, S, M34 | PASS |
| PTE-08, PTE-09, PTE-20 to PTE-23 (lifecycle, no reset or retry, new protocol grants nothing) | G, M35, M36, M37 | PASS |
| PTE-10 (fresh dataset identity against five sources) | G, M39 | PASS (hash provider stand-in only) |
| PTE-11, PTE-12 (partition content verification, overlap and duplicates) | U, G, M40 | PASS |
| PTE-13 to PTE-15 (`IN_PROGRESS` before inference, ordered coverage, `ceil(N / B)` forward calls) | G, M41 | PASS (recording callable only) |
| PTE-16 to PTE-19 (result verification, non-interference, atomic publication, interruptions) | U, G, M42 | PASS |
| PTE-24 to PTE-27 (one stored result, metrics, historical consumption, display retry) | U, V, G, M43 | PASS |
| PTE-28, PTE-29 (no tuning, threshold search, figure or calibration; documentation) | S | PASS (static) |
| PTE-30 (zero prohibited executions, existing cells preserved) | measured counters, S | PASS |
| Integrated runtime (I) | none authorized | **NOT TESTED** |

**Findings.**

- **F-EF-006** (the handoff `protected_test` copies were never compared with the current partition,
  and the dataset file was hashed only at preparation): **IMPLEMENTED — TARGETED SYNTHETIC EVIDENCE —
  ACTUAL RUNTIME NOT TESTED — INDEPENDENT SOURCE REVIEW PENDING.** It is not declared resolved.
- **F-EF-002** (07-A mutation evidence; the historical mutation M6 was inconclusive): remains **PARTIALLY RESOLVED**. The historical
  mutation M6 was not rerun; 07-E adds a regression check that the unmodified 07-A collector and
  verifier still reject the test partition and that `S07_PARTITIONS` is unchanged, and its own
  mutations are classified by observed values rather than by exception class.
- **F-VC-018**, **F-VC-019** and **F-VC-020** remain **OPEN AND DEFERRED**; 07-C was not modified.
- **F-CAL-006** (LOW, **INDEPENDENTLY UNVERIFIED**): the 07-D report referenced run4, but the
  complete execution inventory, the harness and source versions, the total validation workload and
  the failed shell command during evidence verification were not independently established.
- **F-CAL-007** (LOW, **INDEPENDENTLY UNVERIFIED**): M29, M30 and M32 were reported DETECTED through
  production fail-closed invariant exceptions; the attribution to the intended injected defects was
  not completed.
- **F-CAL-008** (LOW, **OPEN AND DEFERRED**): in `s07_show_calibration_evaluation()` the figure
  construction and publication are guarded, but the final display and `plt.show()` /
  `plt.close(figure)` are outside a `try`/`finally`. A display failure may leave a figure open, and
  the 07-D wording that any failure clears the published container is too broad. 07-D was not
  modified.

**Update (07-F).** The F-VC, F-CAL and F-EF statements above are the 07-E-time statuses; their
current dispositions are in the findings register of the 07-F subsection. The protocol declaration
runs the existing 07-A data-state integrity checks (the guard fingerprints partition content); it
performs **no** test inference and **no** test metric calculation, and the Section 06 field
`s06_test_evaluation_status` is not this lifecycle (07-F, F-PTE-008).

**Limitations and deferred items.** The real 07-A guard, the real Section 06 run, the real model and
optimizer, the actual dataset hash and the actual protected partition were not exercised, so actual
integrated non-interference is not claimed. The lifecycle lives in kernel memory: a restart, another
kernel, a copy of the notebook or a person with kernel access bypasses it, and the seal is not a
security boundary. The collector capability and the invocation guard are methodological, not
security mechanisms. NB-30, NB-31, NB-32, NB-45, NB-46 and NB-47 have implementation and synthetic
supporting evidence only and are **not** accepted; no new final NB acceptance is assigned. Not
implemented in 07-E: subsection 07.10 (implemented later by 07-F, see below) and any actual
protected test evaluation, which has not been performed.

#### Model Acceptance & Student Checkpoint (07-F)

**Status: IMPLEMENTED in the notebook; targeted synthetic validation only (levels U, V, G, S).
Integrated runtime validation (I) is NOT TESTED. The protected test partition has NOT been
evaluated, the actual dataset was neither accessed nor hashed, no neural network was constructed or
run, and no new final NB acceptance is assigned.** 07-F implements subsection **07.10** (2
minutes; the 25-minute core is unchanged) and makes narrowly scoped corrections to existing 07-C,
07-D and 07-E cells. **SECTION 07 IMPLEMENTATION COMPLETE. SECTION 07 FINAL INTEGRATED ENGINEERING
ACCEPTANCE PENDING.** The change awaits independent source review. LAB01 as a whole is not
complete and Section 08 is not implemented. 07-E was accepted at the independent source-review
level (commit `1e833d8b9b7d3b24e59ff8f75ee0896e43a0f6ec`; integrated actual runtime NOT TESTED).

**Notebook cells.** Four cells were appended after `s07-09-limitations`: `s07-10-overview`,
`s07f-acceptance-code`, `s07-10-student-checkpoint` and `s07-10-summary` (the Markdown is Turkish,
the code, comments, runtime messages and this document are English). Ten existing cells received
**narrowly scoped corrections** (a limited exception to append-only: cell IDs and order are
preserved and every other existing cell is JSON-identical to the 07-E commit): code cells
`s07-04-scores-code`, `s07-07-curves-code`, `s07-08-v19-code`, `s07e-protocol-code`,
`s07e-preflight-code`, `s07e-execution-code` and `s07e-results-code`, and Markdown cells
`s07e-protocol`, `s07-09-results` and `s07-09-overview`. `s07e-state-code` and
`s07e-prediction-code` were inspected and needed no change. The notebook holds 277 cells (157
Markdown, 120 code) without outputs or execution counts. Sections 00–06, 07-A and 07-B,
`S07_PARTITIONS`, the 07-A collector, verifier and context are unchanged, `s06_training_authorized`
remains `False` and no cell calls the protected entry point.

**Acceptance philosophy.** Acceptance is an **engineering** decision about the evaluation process
and its evidence. It sets no performance threshold, is not production approval and changes no
dataset authorization. Every criterion carries one status: `PASS`, `FAIL`, `BLOCKED`, `NOT TESTED`
or `NOT APPLICABLE`. A criterion is `PASS` only on evidence observed in the current kernel; an
implementation that merely exists is `NOT TESTED`, and an unavailable prerequisite is `BLOCKED`.
The overall status printed by the notebook can only be `FAIL PRESENT` or `PENDING`: human review and
an integrated actual runtime are not Python state, so the notebook **never** prints an automatic
`ACCEPTED`.

**Lifecycle-aware presentation.** `s07f_show_model_acceptance()` never writes the protected lifecycle or the stored record (its guarded
context path has derived-state effects; see the side-effect boundary below). It reads
the sealed protected lifecycle and the verified context and then prints an evidence matrix of 14
criteria, the learning, classification, calibration and business reading, and the checkpoint
pointer.

| Lifecycle state | Behavior |
|---|---|
| `NOT_EVALUATED` | States that the actual protected test evaluation has not occurred; nothing is consumed, estimated or initiated; test-dependent criteria are `NOT TESTED`; the validation-based reading is shown |
| `IN_PROGRESS` | Reported as blocking; no partial record is consumed; test-dependent criteria are `BLOCKED` |
| `FAILED` | The failure text (with the failure-path non-interference outcome) is shown; the lifecycle criterion is `FAIL`; the others are `BLOCKED`; no retry or reset |
| `COMPLETED` | The stored record is verified by the existing 07-E verifier and every final metric is recomputed from the one stored result; identity is compared on all fields and a historical result is labelled as such |
| corrupted or rejected | Fail closed: the lifecycle criterion is `FAIL`; nothing is consumed, regenerated or restored |

The consumer calls the 07-A guard at most once (through the existing 07-C guarded entry point; no
published container is read back) and **never** trains, prepares the foundation, hashes the dataset file,
runs a preflight, calls the collector, the entry point or any model, or regenerates predictions. It
shows no synthetic or fabricated metric. `COMPLETED` is necessary evidence, not sufficient proof
of acceptance.

**Side-effect boundary (F-MAC-004).** The presentation is not free of side effects and no global
side-effect freedom is claimed. Without a published `READY` context nothing is attempted
(`NO_CONTEXT`, no guard call). Otherwise the consumer makes one call to
`s07_acquire_validation_evaluation`, which (a) replaces the contents of the derived 07-C container
`s07_validation_evaluation` on success and clears it on failure, and (b) invokes the existing 07-A
guard `s07_require_ready_context`. That guard reads the current model state through an independent
CPU copy, recomputes the in-memory Section 06 data-state digests (this includes the existing digest
of the in-memory protected-test matrix; no dataset file is hashed and no inference is run) and, on a
dataset-identity or integrity failure, **invalidates the current evaluation context**
(`s07_invalidate_context`: the context is marked `INVALIDATED`, the published context is cleared and
the foundation status becomes `NOT_READY`). This is existing 07-A fail-closed behavior; the consumer
adds no invalidation path of its own. The consumer never writes the persistent protected
lifecycle (`s07e_lifecycle`), the authoritative stored record, the frozen protocol, the model weights
or the optimizer. The stored-result path (`s07e_verify_record` and the metric recomputation)
references neither the current model, the Section 06 arrays nor the guard, so a historical result is
verified and recomputed independently of the live objects. Evidence scope: static call-graph
analysis of the final source; the fixtures compared the lifecycle state, transitions, record and
protocol digests, seal, failure and the model-call counter before and after presentation against a
call-counting guard stand-in, so the real guard's invalidation and the derived-container behavior
were not exercised (integrated runtime NOT TESTED).

**Business reading.** Class 1 is Late Delivery (positive) and class 0 is On-time Delivery
(negative). A False Positive (predicted late, arrived on time) can mean unnecessary operational
intervention or customer alerts, extra workload and resource misallocation; a False Negative
(predicted on time, arrived late) can mean a missed intervention, delayed customer notification, a
potential SLA violation and customer dissatisfaction. These are **possible** consequences, not
observed causal evidence, and no monetary cost, penalty or operational outcome is asserted.

**Student checkpoint (LO-23, LO-24; 2 minutes).** Three core tasks use only the recorded evidence
that the cell prints (the instructor's recorded evidence if actual results are unavailable); students
must not evaluate the protected test partition themselves: (1) interpret the learning behavior from
at least one fixed-state loss and one accuracy observation (not the online loss); (2) explain one
possible business consequence each of a False Positive and a False Negative from the recorded
confusion matrix; (3) state one limitation of the evidence. A short rubric separates sufficient from
insufficient answers (for example an unsupported definite diagnosis, an invented cost, or a
performance comment given as a limitation). Optional support questions lie outside the core two
minutes. No new final NB acceptance is assigned; NB-41 and NB-42 are preserved.

**Corrections of existing cells.**

| Finding | Correction |
|---|---|
| F-VC-018 | V15 draws the Precision–Recall curve with `step(where="post")`; no trapezoidal area is presented as Average Precision |
| F-VC-019 | The 07-C provenance text shows all seven fields |
| F-VC-020 | Evidence wording separates instrumented counters from static and procedural conclusions (traceable note in the 07-C subsection) |
| F-CAL-008 | Display and interruption cleanup of the 07-D display: stale result withdrawn first, `try`/`finally` closure, a display failure after publication is distinguished (note in the 07-D subsection) |
| F-PTE-008 (Protected Array Access Wording) | The protocol declaration no longer claims that no protected array was read: the existing data-state integrity checks run, but no test inference and no test metric is computed |
| F-PTE-009 | Historical identification by the context id, candidate, run, dataset, history and handoff identity (see the 07-E subsection) |
| F-PTE-010 | Independence wording: overlap with the earlier ML test partition is unverified, so neither overlap nor independence is established |
| F-PTE-011 | Best-effort failure-path non-interference comparison recorded as `VERIFIED_UNCHANGED`, `CHANGE_DETECTED` or `COULD_NOT_COMPLETE` |

**Validation (synthetic only).** A frozen preregistration (SHA-256 manifest), 42 targeted fixtures
in ten families, a static verification (37 checks) and five mutations (M44–M48) were run with a
deterministic recording callable, controlled stand-ins for the 07-A guard and the file-hashing
operation, and the production definitions of everything else; the figures were rendered with the
Agg backend from synthetic data. **No neural network was constructed or run, no Section 06
execution took place, the actual dataset was neither opened nor hashed and no protected test
evaluation was performed.** Launch accounting: of the approved two harness launches, the first
(system Python) failed at import because Matplotlib was not installed there, before any fixture
ran, and is counted; the second ran in the repository's own virtual environment (Python 3.11.15,
torch 2.14.1, scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.4.6, Matplotlib 3.11.2) and passed all 467
assertions of the 42 control fixtures; its measured orchestration totals (26 entry-point attempts
in setup, 26 declarations, 4 result displays, 23 acceptance presentations, 68 synthetic-callable
invocations, 86 guard-stand-in calls, 26 hash-stand-in calls) equalled the preregistered totals
exactly (these are not neural-network forward calls). All five mutations were **detected** through
failed value, state or counter assertions of preregistered killers (details below). **Measured
counters:** `nn.Module` construction and call, `DataLoader` construction, backward calls, optimizer
construction, CUDA calls and subprocess launches were all 0 and no dataset-like path was opened.
The remaining zero-execution statements (Section 06, foundation preparation, actual dataset
hashing, protected test inference, calibration fitting) are static or procedural conclusions, not
counters; fail-fast stand-ins for the entry point, preflight, collector and hash provider were armed
in every acceptance fixture and were never reached by unmutated code.

Numerical evidence: threshold, ranking and reference values agreed with the independent pure-Python
oracle within `1e-12` (largest observed `1.1e-16`); the float32 BCE differed from the float64 oracle
by at most `1.1e-8` and the oracle-from-logits Brier Score by at most `1.0e-8` (tolerance `1e-6`
for those two comparisons, which include float32 storage); a **separate same-input Brier
cross-check** (the production function against an independent `math.fsum` of the same stored
float32 probabilities) agreed exactly (`0.0`, tolerance `1e-12`, which is **not** weakened).

Mutations: M44 (consume a non-`COMPLETED` lifecycle) and M45 (relabel a historical result as
current when only the candidate fingerprints match) and M46 (skip stored-record verification) and
M47 (the consumer initiates inference; detected in four fixtures, the fifth was stopped by a
harness-level exception that is not counted) and M48 (treat missing runtime evidence as
acceptance) were each classified **DETECTED**. Of the preregistered killers, MAC-C2 and MAC-J1 did
not discriminate M48 (MAC-C2 contains `BLOCKED` rows and MAC-J1 asserts no overall status); M48 was
detected by MAC-C1 and MAC-F3.

**Acceptance matrix (approved definitions MAC-01 to MAC-20; synthetic scope).**

*Correction (F-MAC-001).* The first 07-F report numbered fixture-level checks as MAC-01 to MAC-19
and described MAC-20 as the integrated runtime. The approved definitions are restored below. The
earlier table is retained unchanged in the archive (`report/ACCEPTANCE_MATRIX_07F.md`) and is
mapped to these rows in the supplemental pre-commit report. Statuses are derived from retained
evidence by that crosswalk; evidence levels are U (pure function), V (rendering), G (orchestration
with stand-ins) and S (static).

| ID | Requirement | Evidence | Result |
|---|---|---|---|
| MAC-01 | Engineering acceptance separated from performance | U, G, S | PASS |
| MAC-02 | Development and runtime acceptance distinguished | U, G | PASS |
| MAC-03 | All lifecycle states handled correctly | G, M44 | PASS |
| MAC-04 | Stored record verified before consumption | U, G, M46 | PASS |
| MAC-05 | No new inference from acceptance | G, S, M47, counters | PASS |
| MAC-06 | Missing evidence remains missing | U, G | PASS |
| MAC-07 | Undefined metrics handled correctly | U, G | PASS |
| MAC-08 | Historical results correctly identified | U, G, M45 | PASS |
| MAC-09 | Candidate and protocol provenance preserved | U, G | PASS |
| MAC-10 | Evidence-based learning conclusions | U, G | PASS |
| MAC-11 | Business interpretation of FP/FN | U, G | PASS (text present; content review pending) |
| MAC-12 | Calibration limitations preserved | U, G | PASS (text present) |
| MAC-13 | No arbitrary performance thresholds | S, U | PASS |
| MAC-14 | Student checkpoint aligned with LO-23/24 | S | PASS (structural) |
| MAC-15 | Two-minute curriculum allocation preserved | S | PASS (structural) |
| MAC-16 | Authorized findings corrected or dispositioned | U, V, G | PASS (synthetic; independent review pending) |
| MAC-17 | Historical evidence preserved | S | PASS |
| MAC-18 | Protected lifecycle unchanged | S, G | PASS (lifecycle state cell identical to HEAD; no 07-F writer; fixture snapshots unchanged) |
| MAC-19 | Unauthorized repository changes absent | S | PASS |
| MAC-20 | Execution budget preserved | procedural, measured | PASS (2 of 2 launches consumed; launch 1 failed before any fixture; every instrumented prohibited-operation counter 0) |

Kept separate from MAC-20 and **not** covered by this matrix:

| Item | Status |
|---|---|
| Integrated actual runtime verification (level I) | NOT TESTED |
| Actual protected test evaluation | NOT PERFORMED |
| Final human engineering acceptance | PENDING |
| Independent source review of 07-F | PENDING |

**Findings register (07-F dispositions).**

| Finding | Disposition |
|---|---|
| F-VC-018 | RESOLVED WITH TARGETED EVIDENCE (synthetic; independent review pending; actual runtime NOT TESTED) |
| F-VC-019 | RESOLVED WITH TARGETED EVIDENCE (synthetic; independent review pending) |
| F-VC-020 | RESOLVED WITH TARGETED EVIDENCE (documentation corrected; the narrower 07-C instrumentation remains a DOCUMENTED LIMITATION) |
| F-CAL-006 | INDEPENDENTLY UNVERIFIED (retained; no new evidence) |
| F-CAL-007 | INDEPENDENTLY UNVERIFIED (retained; attribution of M29, M30 and M32 not completed) |
| F-CAL-008 | RESOLVED WITH TARGETED EVIDENCE (synthetic, with negative controls; actual runtime NOT TESTED) |
| F-PTE-001 to F-PTE-007 | Read-only evidence of the 07-E pre-commit verification: Amendment A1 confirmed (harness expectation only), mutation attribution documented (M41 was detected through a second invariant), no production dependency missing (harness dependencies of the real guard remain NOT TESTED), numerical evidence retained, control-only totals clarified, historical manifests documented, README policy text preserved: RESOLVED WITH TARGETED EVIDENCE / DOCUMENTED LIMITATION as recorded there |
| F-PTE-004 | The float32 BCE and Brier errors are reported separately; the 1e-12 same-input Brier contract is preserved and now has its own check (above) |
| F-PTE-008 (Protected Array Access Wording) | RESOLVED WITH TARGETED EVIDENCE (wording; synthetic) |
| F-PTE-008-CRLF (alias of the earlier 07-E pre-commit finding that carried the same number: README CRLF working copy) | DISPOSITIONED: the README is LF-only (175 CRLF lines were normalized; the git blob was already LF under `autocrlf`); the archived 07-E reports are unchanged |
| F-PTE-009, F-PTE-010, F-PTE-011 | RESOLVED WITH TARGETED EVIDENCE (synthetic) |
| F-EF-002 | PARTIALLY RESOLVED (unchanged; M6 was not rerun) |
| F-EF-006 | IMPLEMENTED — TARGETED SYNTHETIC EVIDENCE — ACTUAL RUNTIME NOT TESTED |
| F-MAC-001 (MAC definitions) | RESOLVED (documentation): the approved MAC-01 to MAC-20 are restored; MAC-20 is the execution budget; the notebook carries no MAC identifier |
| F-MAC-002 (finding identity collision) | RESOLVED (documentation): F-PTE-008 is Protected Array Access Wording; the CRLF finding is the alias F-PTE-008-CRLF; archived reports are not renamed |
| F-MAC-003 (mutation attribution) | CONFIRMED from retained evidence: M47 is attributed to MAC-A1 to MAC-A4 (each recorded the forbidden entry-point attempt) and not to MAC-F2 (harness-level setup exception); M48 is attributed to MAC-C1 and MAC-F3 while the preregistered killers MAC-C2 and MAC-J1 did not discriminate |
| F-MAC-004 (read-only semantics) | RESOLVED (documentation): the boundary is stated above; no violation of the protected lifecycle or the authoritative record was found; the real guard's invalidation behavior is NOT TESTED at runtime |

**Final NB evidence status.** No new final NB acceptance is assigned. NB-41 and NB-42 remain
ACCEPTED (Section 06 evidence). NB-26 (curves), NB-27, NB-28, NB-29, NB-30, NB-31, NB-32, NB-33,
NB-36 (student checkpoints), NB-43, NB-44, NB-45, NB-46 and NB-47 have implementation and synthetic
supporting evidence only and are **not accepted**: their acceptance needs the integrated actual
runtime and the independent review.

**Future runtime-validation handoff (NOT executed; needs separate project-owner authorization).**
(1) Dataset use permission and the owner's explicit declaration for a real-data Section 06 run.
(2) One fresh kernel: Section 06, then the 07-A handoff verification. (3) The 07-B, 07-C and 07-D
validation diagnostics. (4) Declare the protocol and record its fingerprint. (5) An engineering
readiness review **before** any protected test access. (6) A **separate** explicit authorization of
the single test evaluation by the owner. (7) One manual call of the entry point. (8) The acceptance
presentation, then the human review. (9) Retention of the logs without dataset rows or predictions.
A failed validation never justifies repeating the test evaluation.

**Limitations.** One split, one seed and one run; the dataset was also used in earlier ML training
and overlap of the earlier and the current protected test partitions is unverified, so neither
overlap nor independence is established; synthetic evidence never replaces the integrated runtime;
the lifecycle lives in kernel memory; a matching fingerprint is not a permission; corporate training
authorization is UNVERIFIED. Recommended commit message (the repository owner stages and commits):
`feat: complete LAB01 model acceptance and student checkpoint`.

### Section 08 — CNN, RNN, LSTM & Transformer Overview

- **Duration:** 10 minutes (instructor-guided).
- **Learning objectives:** LO-08.
- **Conceptual scope:** architecture awareness only.

  | | MLP | CNN | RNN | LSTM | Transformer |
  |---|---|---|---|---|---|
  | Problem addressed | General nonlinear mapping | Local and spatial structure | Order-dependent data | Keeping information over longer sequences | Relationships between elements |
  | Typical input | Fixed-size feature vectors | Images, grids | Sequences | Sequences | Sequences or sets of tokens |
  | Intuition | Dense layers with nonlinearities | Shared filters over local regions | Hidden state updated step by step | Gates control what is kept and forgotten | Attention weighs elements against each other |
  | Main advantage | Simple and flexible | Efficient reuse of weights | Handles variable-length order | Often retains information better than a plain RNN | Parallelizable training; can relate distant elements |
  | Important limitation | No built-in spatial or order structure | Local view per layer | Hard to learn long dependencies | Sequential computation, more parameters | Often needs much data and compute |
  | Logistics use case | Tabular shipment risk | Package damage inspection | Sequential logistics events | Demand and shipment sequence modeling | Document understanding and sequence tasks |

  These describe typical designs, not every variant.
- **Mathematical scope:** none.
- **Planned implementation:** none. No CNN, RNN, LSTM or Transformer model is built.
- **Planned visualizations:** V17 comparison matrix with simple sketches of CNN feature
  extraction, an unrolled RNN, LSTM gates and self-attention.
- **Expected learning evidence:** an architecture choice with one stated trade-off.
- **Student checkpoint:** select a suitable architecture for a logistics problem and justify it.
- **Engineering considerations:** an architecture matching a data type does not guarantee that it
  beats simpler models.

## Mathematical Foundations

**Notation:** `m` samples (batch size), `n` features, layer index `l`. Logarithms are natural.
NumPy examples use a **batch-first** convention: one sample per row.

**M1 — Artificial neuron**

$$
z = \sum_{i=1}^{n} w_i x_i + b = \mathbf{w}^{T}\mathbf{x} + b, \qquad a = g(z)
$$

`x` is the input vector, `w` the weights (influence of each input), `b` the bias (shifts the
threshold), `z` the weighted sum (pre-activation), `g` the activation and `a` the output.

**M2 — Activation functions**

$$
\mathrm{Step}(z) = 1 \text{ if } z \ge 0, \text{ otherwise } 0
$$

$$
\sigma(z) = \frac{1}{1+e^{-z}}, \qquad \sigma'(z) = \sigma(z)\,(1-\sigma(z))
$$

$$
\tanh(z)=\frac{e^z-e^{-z}}{e^z+e^{-z}}, \qquad \tanh'(z) = 1-\tanh^{2}(z)
$$

$$
\mathrm{ReLU}(z)=\max(0,z), \qquad \mathrm{ReLU}'(z) = 1 \text{ if } z>0, \; 0 \text{ if } z<0
$$

| Function | Output range | Gradient behavior | Typical use |
|---|---|---|---|
| Step | {0, 1} | Zero or undefined | Classic perceptron |
| Sigmoid | (0, 1) | Saturates for large \|z\|; maximum 0.25 | Binary probability from a logit |
| Tanh | (−1, 1) | Saturates for large \|z\|; zero-centered | Some hidden and recurrent layers |
| ReLU | [0, ∞) | Constant for z > 0; zero for z < 0 (dying-ReLU risk) | Common hidden-layer default |

**M3 — Layer forward propagation**

$$
Z^{(l)}=A^{(l-1)}W^{(l)}+b^{(l)}, \qquad A^{(l)}=g^{(l)}(Z^{(l)}), \qquad A^{(0)} = X
$$

| Symbol | Shape |
|---|---|
| A at layer l−1 | `(m, n_in)` |
| W at layer l | `(n_in, n_out)` |
| b at layer l | `(1, n_out)`, broadcast over rows |
| Z and A at layer l | `(m, n_out)` |

`torch.nn.Linear(n_in, n_out)` stores `weight` with shape `(n_out, n_in)` and computes
`x @ weight.T + bias`. Its `weight` is the transpose of `W` above.

**M4 — Trainable parameters of a dense layer:** `n_in × n_out + n_out`.

**M5 — Binary Cross-Entropy**, for label `y` in {0, 1} and probability `p`:

$$
L=-[y\log(p)+(1-y)\log(1-p)]
$$

For a batch, the lab uses the mean over samples. With a logit `z`:

$$
p=\sigma(z)
$$

`BCEWithLogitsLoss` computes the same quantity **directly from the logit** in a numerically
stable form. Computing `p` first and then `log(p)` can fail when `p` rounds to 0 or 1.

**M6 — Gradient Descent**

$$
\theta_{t+1} = \theta_t-\eta\nabla_{\theta}L(\theta_t)
$$

`θ` are the parameters and `η` is the learning rate. In mini-batch training, `L` is the loss of
the current batch. The lab uses plain SGD (no momentum, no weight decay).

**M7 — Chain rule**

$$
\frac{\partial L}{\partial w}
= \frac{\partial L}{\partial a}
\frac{\partial a}{\partial z}
\frac{\partial z}{\partial w}
$$

**M8 — Sigmoid-logit neuron with Binary Cross-Entropy** (here `a = p`):

$$
\frac{\partial L}{\partial z}=p-y, \qquad
\frac{\partial L}{\partial w_i}=(p-y)\,x_i, \qquad
\frac{\partial L}{\partial b}=p-y
$$

The simple form `p − y` results from combining Binary Cross-Entropy **with** the sigmoid: the
factor `p(1 − p)` cancels. It is not a general derivative for every loss and activation.

M9 is implemented in the Section 06 metric history (synthetic validation and actual Local CUDA
runtime validation). M10 and M11 belong to Section 07 and are not implemented in the notebook yet.

**M9 — Sample-weighted loss and accuracy** of a partition with `N` samples, evaluated in
batches `k` of size `n_k` with batch mean loss `L_k`, on one fixed model state:

$$
L = \frac{1}{N}\sum_{k} n_k L_k, \qquad
\mathrm{Accuracy} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}\left[\hat{y}_i = y_i\right], \qquad
\hat{y}_i = \mathbb{1}\left[\sigma(z_i) \ge \tau\right]
$$

`τ` is the configured decision threshold.

**M10 — Threshold-based metrics** from the confusion matrix counts TP, FP, TN and FN, with
positive class `1`:

$$
\mathrm{Accuracy} = \frac{TP+TN}{N}, \qquad
\mathrm{Precision} = \frac{TP}{TP+FP}, \qquad
\mathrm{Recall} = \frac{TP}{TP+FN}
$$

$$
F_1 = \frac{2\,TP}{2\,TP+FP+FN}, \qquad
\mathrm{Specificity} = \frac{TN}{TN+FP}, \qquad
\mathrm{Balanced\ Accuracy} = \frac{\mathrm{Recall}+\mathrm{Specificity}}{2}
$$

$$
\mathrm{MCC} = \frac{TP \cdot TN - FP \cdot FN}
{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}
$$

A metric whose denominator is zero is **undefined**.

**M11 — Score-based metrics.** For Average Precision, `P_n` and `R_n` are the precision and
recall at the `n`-th distinct score threshold, in decreasing order of the threshold, with
`R_0 = 0`:

$$
AP = \sum_{n} (R_n - R_{n-1})\,P_n, \qquad
\mathrm{Brier} = \frac{1}{N}\sum_{i=1}^{N} (p_i - y_i)^2
$$

ROC-AUC is the area under the curve of true positive rate against false positive rate. It
equals the probability that a randomly chosen positive sample gets a higher score than a
randomly chosen negative sample, counting ties as one half.

Average Precision is a **step-wise** sum. It is not the same as a **trapezoidal PR-AUC**,
which interpolates linearly between Precision–Recall points; that interpolation can be too
optimistic. The lab reports Average Precision and names it as such.

## End-to-End Methodology

```text
Environment Readiness
        |
Configuration Loading
        |
Raw Dataset Loading
        |
Dataset Validation
        |
Approved Feature Extraction
        |
Stratified Data Splitting
        |
Training-Only Preprocessing Fit
        |
Validation/Test Transformation
        |
Tensor Conversion & DataLoader (training and validation)
        |
PyTorch MLP Training
  per epoch: online training loss and validation loss
  per epoch: fixed-state training/validation loss and accuracy
        |
Final-Epoch Candidate & In-Memory Handoff
        |
Handoff Verification [planned]
        |
Validation Diagnostics [planned]
  learning curves, generalization, metrics, errors
        |
Frozen Candidate & Declared Evaluation Protocol [planned]
        |
Test Evaluation Opt-in, default deny [planned]
        |
One Test Inference [planned]
        |
Final Test Metrics from One Prediction Result [planned]
        |
Model Acceptance & Engineering Conclusions [planned]
```

Scikit-learn is used for splitting and preprocessing; no conventional ML predictive model is
fitted. Section 06 builds tensors and `DataLoader` instances for the training and validation
partitions only. Test data reaches the model only in the planned final evaluation.

```yaml
split:
  strategy: stratified
  train_ratio: 0.70
  validation_ratio: 0.15
  test_ratio: 0.15
```

The random seed is `42`. Ratios and seed are read from the configuration. Required checks:

- sample indices of the three splits are disjoint, with no overlap and no lost samples;
- split sizes match the ratios (up to rounding);
- both classes are represented in every split, in similar proportions;
- the same inputs reproduce the same split;
- every training and evaluation step uses this one split.

**Relation to the earlier ML labs:** equal seed and ratios do **not** prove an identical split.
That claim would also require verifying the split procedure, the source row order and the
sample IDs (or split fingerprints). Without this verification, results are described only as a
**same-dataset educational benchmark**.

**Seed handling:** loading the configuration applies no seed. The notebook must seed
explicitly (split, Python, NumPy, PyTorch, `DataLoader` shuffling) and document it.
`configure_runtime()` and `set_random_seed()` in
[`src/runtime.py`](../../src/runtime.py) cover the global Python, NumPy and PyTorch
generators; independent generators (`np.random.default_rng()`, `torch.Generator()`) and the
split need their own explicit seed.
`deterministic: false` means deterministic algorithms are not enforced; a seed does not make
CPU and CUDA results bitwise identical.

## Data Preprocessing Strategy

| Component | Applied to |
|---|---|
| `ColumnTransformer` | Combines both branches |
| `OneHotEncoder(handle_unknown="ignore")` (`drop=None`) | Categorical features |
| `StandardScaler` | Numerical features |

- Feature lists come from `settings.yaml`.
- Preprocessing is **fitted on the training split only**. Validation and test data are only
  transformed.
- The output must be a dense numeric array for the tensor branch; its width defines
  `input_dim`.

**Why scale?** Feature magnitudes affect gradient magnitudes, which affects optimization,
sensitivity to the learning rate and training stability. Scaling often helps gradient-based
training; it does not guarantee a benefit for every network or optimizer.

The dataset contract rejects missing values, so the core pipeline needs no imputation. SMOTE,
resampling, dimensionality reduction and feature engineering are not part of LAB01.

## Network Architecture & Training Configuration

```text
Input Features (input_dim, derived at runtime)
        |
Linear(input_dim, 16)
        |
ReLU
        |
Linear(16, 8)
        |
ReLU
        |
Linear(8, 1)
        |
Single Raw Logit
```

All values below are **PROVISIONAL EDUCATIONAL DEFAULTS** from
[`config/settings.yaml`](../../config/settings.yaml). They are not optimized or experimentally
validated, and nothing is claimed about convergence or performance.

| Parameter | Value | Configuration key |
|---|---|---|
| Hidden layers | `[16, 8]` | `lab01.model.hidden_layers` |
| Activation | ReLU | `lab01.model.activation` |
| Output units | 1 | `lab01.model.output_units` |
| Epochs | 20 | `lab01.training.epochs` |
| Batch size | 64 | `lab01.training.batch_size` |
| Learning rate | 0.01 | `lab01.training.learning_rate` |
| Optimizer | SGD | `lab01.training.optimizer` |
| Loss function | `BCEWithLogitsLoss` (`bce_with_logits`) | `lab01.training.loss_function` |
| Data type | `float32` | `runtime.dtype` |
| Device | `auto` | `runtime.device` |
| CPU threads | 2 | `runtime.num_threads` |
| DataLoader workers | 0 | `runtime.num_workers` |
| Deterministic mode | `false` | `runtime.deterministic` |
| Decision threshold | 0.5 | `lab01.evaluation.decision_threshold` |
| Primary metric | ROC-AUC (`roc_auc`) | `lab01.evaluation.primary_metric` |
| Random seed | 42 | `random_seed` |

The notebook reads these keys instead of repeating the values.

## CPU & CUDA Execution Strategy

| Device policy | Behavior |
|---|---|
| `auto` | CUDA when available, otherwise CPU |
| `cpu` | Force CPU execution |
| `cuda` | Require CUDA; fail with a clear error if unavailable (no silent fallback) |

The configuration loader validates the value; `resolve_device()` in
[`src/runtime.py`](../../src/runtime.py) turns it into a `torch.device`, and
`configure_runtime()` also applies the thread count, the deterministic policy and the seed.
`DL_LABS_ACCELERATOR` in Docker describes the installed PyTorch build and is not the device
policy. With `deterministic: true` on CUDA, `CUBLAS_WORKSPACE_CONFIG` (`:4096:8` or `:16:8`)
should be set before Python or JupyterLab starts; the module warns if it is not, and never
sets it.

GPU details shown in Section 00 come from `query_gpu_diagnostics()` and are optional. With a
CPU selection no per-GPU query is made, so a CPU run does not depend on the GPU or initialize
CUDA. With a CUDA selection, a failed query only hides that information; a failed computation
stops the notebook, with no switch to CPU.

- The notebook **must run in a CPU-only environment**. CUDA is supported but never required.
- The reference machine used for resource planning has an AMD Ryzen 7 7445HS, 16 GB RAM and an
  NVIDIA GeForce RTX 4050 Laptop GPU (6 GiB VRAM). LAB01 must not depend on this hardware.
- The core session includes only a short device demonstration: model and tensors must be on the
  same device.
- For a small tabular MLP, transfer and launch overhead can make the **CPU faster than the
  GPU**.

**Conditions for any CPU/GPU timing comparison** (optional, [Advanced E](#advanced-e--cpu-vs-cuda-benchmark)):
same architecture, same initial model state, same input tensors, same workload and precision,
warm-up runs, multiple repetitions, CUDA synchronization before reading timers, initialization
and transfer overhead reported separately, and clearly defined timing boundaries. No
performance conclusion is drawn from a single measurement.

## Model Evaluation Strategy

**Status: policy contract.** Its implementation status is tracked per milestone in the
[Section 07 status](#section-07--neural-network-evaluation--learning-diagnostics); no protected
test evaluation has been performed. It defines how
[Section 07](#section-07--neural-network-evaluation--learning-diagnostics) evaluates one
neural network. No conventional ML estimator is trained, no experimental ML-versus-DL
comparison is made and no model is selected among candidates. The conceptual comparison of
conventional ML and Deep Learning stays in Section 01, and Machine Learning knowledge remains
a [prerequisite](#prerequisites).

### Candidate Policy

The evaluated candidate is the one defined in Section 06: the **final epoch** of the main run
with the **configured learning rate**. There is no early stopping and no best-epoch selection,
and the controlled learning-rate experiment never replaces it.

### Learning Diagnostics

| Curve | Measurement | Use |
|---|---|---|
| Training and validation loss (V16) | Both on the same fixed end-of-epoch model | Learning behavior and generalization |
| Training and validation accuracy (V16) | Both on the same fixed end-of-epoch model | Learning behavior and generalization |
| Online training loss (V14) | Accumulated during the epoch while parameters change | **Optimization diagnostic only** |

The online loss and the fixed-state losses are different measurements
([why](#fixed-state-metric-history)) and are always labeled as such.

Conceptual illustrations (V18) show healthy learning, potential underfitting, potential
overfitting and optimization instability. They are labeled *Conceptual*, are kept clearly
separate from result figures and carry **no metric values**. Actual-result figures are drawn
only from executed history. A pattern is a *potential* diagnosis: one run on one split and
seed does not prove it.

### Metrics

The positive class is `1 — Late Delivery`. Because it is also the majority, a trivial
prediction can look strong on some threshold-based metrics; always read results next to the
[analytical references](#analytical-reference-values).

| Group | Metric | Computed from |
|---|---|---|
| Core | Binary Cross-Entropy | Raw logits, the same loss definition as in training (M5) |
| Core | Accuracy, Precision, Recall, F1-Score | Class predictions at the configured threshold |
| Core | ROC-AUC (**primary classification metric**) | Continuous scores, never hard predictions |
| Core | Average Precision | Continuous scores, never hard predictions |
| Supporting | Specificity, Balanced Accuracy | Class predictions at the configured threshold |
| Supporting | Brier Score | Probabilities |
| Optional | Matthews Correlation Coefficient | Class predictions at the configured threshold |

- The confusion matrix is built from class predictions at the configured threshold.
- Average Precision is not trapezoidal PR-AUC ([M11](#mathematical-foundations)).
- **Undefined values** are reported as undefined, with the reason, and are never silently
  replaced by 0 or 1. For example, Precision is undefined when nothing is predicted positive,
  and ROC-AUC needs both classes.
- `lab01.evaluation.metrics` lists `accuracy`, `precision`, `recall`, `f1`, `roc_auc` and
  `average_precision`, and `primary_metric` is `roc_auc`. Binary Cross-Entropy follows
  `lab01.training.loss_function`. Supporting and optional metrics are defined by this contract
  and are not configuration keys; adding them as keys would require changes to the
  configuration loader and its tests.

**Timing:** preprocessing, model fitting, validation, training evaluation and evaluation are
reported with separate boundaries. Single-run times are indicative, not benchmarks.

### Analytical Reference Values

References give the metrics a scale. They are **arithmetic**: no estimator is constructed or
fitted. Let `π_train` be the positive class prevalence of the **training** partition and
`π_eval` that of the partition being evaluated.

| Reference | Definition |
|---|---|
| Class prevalence | `π_eval`, reported for the evaluated partition |
| Majority-class accuracy | The majority class is determined from the **training partition only**. Its accuracy as a constant prediction is computed on the evaluated partition |
| Constant-prevalence BCE | The constant probability is `π_train`, determined from the **training partition only**. Its Binary Cross-Entropy on the evaluated partition is `−[π_eval·ln(π_train) + (1 − π_eval)·ln(1 − π_train)]` |
| Constant-score Average Precision | For an evaluated partition that contains **both classes**, the Average Precision of a constant score equals `π_eval` |
| ROC-AUC random-ranking reference | 0.5 |

- The constant-score Average Precision is **not** the expected Average Precision of a random
  ranking. On a finite sample that expectation is not exactly `π_eval`; it approaches it as
  the sample grows.
- Prevalence values come from the partitions of the current run, not from the full-file
  statistics of dataset qualification.
- References for the test partition are reported together with the final test results.
- References are not acceptance thresholds.

### Decision Threshold Policy

- The current configured default of `lab01.evaluation.decision_threshold` is `0.5`.
- The implementation **reads the configured value** and must not hardcode `0.5`. All
  thresholded results (history accuracy, validation diagnostics and the final evaluation) use
  it with the `probability >= threshold` convention.
- The final evaluation uses the configured threshold that was **declared before the
  results**.
- Threshold analysis on **validation** predictions is allowed for instruction, for example to
  show the Precision–Recall trade-off. No threshold is optimized or selected, and the
  configured value is not changed in response to the analysis or to any result.
- There is no threshold analysis on test predictions and no test-driven decision.

### Error Analysis & Calibration

- **Confusion matrix** with business interpretation. A **False Positive** predicts late for a
  shipment that arrives on time; it could cause unnecessary customer notification or
  prioritization effort. A **False Negative** predicts on time for a shipment that arrives
  late; it could cause a missed warning or missed exception handling. The business costs are
  assumptions for discussion; the dataset does not measure them.
- **ROC** and **Precision–Recall** curves show ranking behavior across thresholds.
- **Supporting calibration material:** a reliability diagram (V19) and the Brier Score. Its
  binning policy is decided **before** implementation and before results are seen. The Brier
  Score reflects calibration together with the ability to separate the classes, so it is not a
  calibration measure on its own.
- **No calibration fitting and no probability recalibration.** Probabilities are not claimed
  to be calibrated without evidence, and a diagram on one split is limited evidence.

### Handoff Verification

Before Section 07 consumes the Section 06 handoff, it verifies the following at the time of
use. A `READY` string alone is not sufficient. If any check fails, nothing is evaluated.

| Check | Requirement |
|---|---|
| Authorization | The current training authorization is verified by the Section 06 gate |
| Dataset identity | The dataset fingerprint matches the configured expected value and the handoff, and the configuration matches the handoff snapshot |
| Split fingerprints | They match the main run of the same kernel |
| Preprocessing state | The current data-state fingerprints equal those of the main run |
| Candidate fingerprint | The fingerprints of the handed-off model state, the main-run final state snapshot, the published candidate state and the candidate model equal the main run's final fingerprint |
| Metric history | One row per configured epoch, in order; required fields present and finite; accuracy values within `[0, 1]` and consistent with an integer number of correct samples; the main-run, published and handed-off copies are equal by a strict content fingerprint of all eleven fields |
| Last history row | Its fixed-state values are reproduced from the frozen candidate on training and validation data, within a declared tolerance |

Only the last row can be reproduced from the candidate. This is a consistency check; earlier
history values are never derived from the final model.

**Implementation status:** these checks are implemented as HV-01 to HV-13 in the
[Evaluation Foundation (07-A)](#evaluation-foundation-07-a) and validated on synthetic data only.
The table above is unchanged; the foundation adds consumer-side history strictness and
threshold traceability checks. The integrity correction of 2026-12-02 tightened two rows of the
table: the candidate fingerprint check now includes the main-run `final_state` snapshot and the
published candidate state (six sources), and the metric history of the main run, the published
history and the handoff must agree by a content fingerprint of all eleven fields with exact
types. Equality between the handoff's protected test arrays and the
current verified protected partition is not established by 07-A (see the
[limitation](#evaluation-foundation-07-a)); it is deferred to the protected test evaluation.

### Protected Test Set Policy

Validation diagnostics are completed first. Then the candidate is frozen and the protocol is
declared: the threshold, the metrics, the references and the figures to be produced from the
test prediction result. The frozen candidate is evaluated on the protected test partition
**once per declared evaluation protocol**, and declaring a different protocol does not grant
another evaluation ([protection](#repeated-evaluation-protection)).

**All final test metrics are calculated from the same prediction result.** Test results never
change the model, threshold, features or training settings. `protect_test_set: true` records
this policy; it does not technically block access, so the notebook must enforce it.

#### Test Evaluation Opt-in

A separate test evaluation opt-in is **mandatory**.

- The policy is **default deny**: without an explicit opt-in, no test inference happens.
- Training authorization does **not** automatically authorize test evaluation.
- **Run All must not automatically evaluate the test set**, also when training has been
  authorized.
- The mechanism is implemented in Section 07-E: `s07_run_protected_test_evaluation(protocol_fingerprint,
  authorize=False)` is defined but never called by a notebook cell and needs the exact boolean
  `True` and the fingerprint of the current protocol (see
  [Protected Test Evaluation (07-E)](#protected-test-evaluation-07-e)).
- Like the training gate, the opt-in verifies no license and grants no legal permission;
  [Dataset Governance](#dataset-governance) still applies.

Test inference may start only when handoff verification has passed, validation diagnostics are
complete, the candidate and protocol are frozen, the opt-in has been given and the lifecycle
state is `NOT_EVALUATED`. If one of these is missing, no inference happens and the state does
not change.

#### Test Evaluation Lifecycle

| State | Meaning | May new test inference start? |
|---|---|---|
| `NOT_EVALUATED` | No test inference has started | Only when all conditions above hold |
| `IN_PROGRESS` | Set **before** the first test forward pass | No |
| `COMPLETED` | A complete and validated prediction result for the whole test partition is stored | No |
| `FAILED` | The execution failed or was interrupted after `IN_PROGRESS` | No |

- The only transitions are `NOT_EVALUATED` → `IN_PROGRESS` → `COMPLETED` or `FAILED`.
- A **failed or partial execution does not automatically create a new evaluation right**. A
  state left at `IN_PROGRESS` also permits no new inference.
- This contract defines no reset. If the project owner ever decides to repeat an evaluation,
  that is a deviation from the protocol and is reported with the results.
- A prediction result is *complete and validated* when it holds one finite logit for every
  test sample, in partition order. It is kept in memory; no prediction file is written to the
  repository.
- Computing several metrics or drawing figures from the stored result is **not** new test
  inference. If a metric or figure step fails after `COMPLETED`, it is repeated on the stored
  result.
- Section 07-E implements this contract with a sealed in-memory lifecycle record, one atomic
  publication of the complete verified record and a record-level digest (see
  [Protected Test Evaluation (07-E)](#protected-test-evaluation-07-e)).

#### Repeated-Evaluation Protection

- A **protocol fingerprint alone is not the protection.** A record of the candidate
  fingerprint, split fingerprints, threshold and metric list documents what was evaluated; it
  is an audit record, not a permission key.
- The lifecycle state protects the **test data**. Changing the candidate, the threshold or
  the metric list, and thereby producing a new protocol fingerprint, does **not** allow another
  evaluation of the same protected test partition. Splitting the same dataset again does not
  make previously evaluated rows unseen and does not allow another evaluation either.
- **Rerunning Section 06 does not reset** the Section 07 lifecycle state; neither does handoff
  invalidation or rerunning Section 07 cells. The state is initialized only if it does not
  exist. The Section 06 field `test_evaluation_status` is not this state.
- A stored result belongs to the candidate recorded with it. After Section 06 is rerun, it
  must not be presented as a result of the new candidate.

#### Limitations & Methodological Isolation

- The lifecycle state lives in **kernel memory**. A kernel restart, another kernel or a copy
  of the notebook starts without it. The notebook therefore **cannot enforce a single
  evaluation across kernels**. A person with kernel access can also reassign the state; this
  is not a security boundary.
- Protection against test-driven decisions therefore rests on **methodological isolation**, a
  procedural rule: the candidate and protocol are fixed before test results are seen, and no
  test result, from any kernel, feeds back into a decision. A repeated evaluation in a new
  kernel is reported as a repetition and provides no new independent evidence.
- Reuse of the dataset in the earlier ML training is confirmed. Whether the earlier test
  partition and the LAB01 test partition are identical is **unverified**, so neither overlap nor
  independence is established. No claim of independent evidence of production generalization is
  made for the final test evaluation.

#### Instructor-Led Delivery

This is an instructional and methodological policy. The notebook does **not** identify users
and cannot technically enforce who performs a step. The opt-in, lifecycle and protection
rules above apply unchanged.

- Corporate training may be delivered only **after** the required dataset use permission has
  been obtained. Corporate training authorization is currently **UNVERIFIED**
  ([Dataset Governance](#dataset-governance)).
- The **instructor** performs the final test evaluation within the declared protocol.
- **Students** focus on training and validation diagnostics.
- Students may inspect the recorded final evaluation results.
- Independent student kernels must **not** be treated as independent test evidence.

### Model Acceptance

Subsection 07.10 is an **engineering acceptance** of the evaluation: the handoff was verified,
the order and test protocol were followed, all test metrics come from the stored result, and
the conclusions cite actual results with their limitations. No arbitrary performance
threshold is established. Acceptance is not production approval and changes no dataset
authorization. It is implemented in Section 07-F as a lifecycle-aware consumer (it never writes the protected
lifecycle or the stored record) that
prints an evidence matrix (`PASS`, `FAIL`, `BLOCKED`, `NOT TESTED`, `NOT APPLICABLE`) and never an
automatic `ACCEPTED`; see [Model Acceptance & Student Checkpoint
(07-F)](#model-acceptance--student-checkpoint-07-f).

## Visualization Plan

**V01–V14 are implemented** in the notebook (V01–V03 as text diagrams, V04–V13 as Matplotlib
figures of synthetic data, mathematical functions or conceptual schematics); V09 is also reused
in Section 06 with the shapes of the applied model, and V13 shows executed shapes. **V14 is
implemented** and was generated from the executed loss history during the 2026-12-01 validation;
like all outputs, the figure is not committed. Its training curve is the **online** training
loss. The curriculum synchronization changed its title and legend labels to say so, and the
metric tracking step also relabeled the annotation and printed labels; the plotted data is
unchanged. The relabeled figure was rendered on synthetic data only, not on the real dataset,
at the time of that step. On 2026-12-02 it was rendered from the actual Local CUDA runtime
results and archived outside the repository (see
[Actual dataset runtime validation](#actual-dataset-runtime-validation--metric-history-local-cuda)).
**V16 and V18 were implemented by 07-B, V15 by 07-C and V19 by 07-D (07-C and 07-D with synthetic validation only).** *Conceptual* figures are illustrations and must be
labeled as such. *Result* figures may be created only from real executed results.
**Core** figures are shown during the session; **Supporting** figures may be shown briefly or
left for independent study.

| ID | Visualization | Learning purpose | Type | Priority | Section |
|---|---|---|---|---|---|
| V01 | AI–ML–DL Relationship | Conceptual hierarchy | Conceptual | Core | 01 |
| V02 | Conventional ML vs Deep Learning Pipeline | Where representations come from | Conceptual | Supporting | 01 |
| V03 | Artificial Neuron Diagram (beside a biological neuron) | Neuron components | Conceptual | Core | 02 |
| V04 | Perceptron Decision Boundary, with XOR | Linear separability | Conceptual (synthetic) | Core | 02 |
| V05 | Activation Function Curves | Nonlinear behavior | Conceptual | Core | 03 |
| V06 | Activation Derivatives | Gradient intuition | Conceptual | Core | 03 |
| V07 | Effect of Weights and Bias | Output and boundary changes | Conceptual (synthetic) | Supporting | 03 |
| V08 | MLP Architecture | Layer relationships | Conceptual | Core | 04 |
| V09 | Forward Propagation and Tensor Shape Diagram, with parameter counts | Data flow and matrix dimensions | Conceptual | Core | 04, 06 |
| V10 | Loss Landscape | Optimization intuition | Conceptual (synthetic) | Supporting | 05 |
| V11 | Gradient Descent Trajectory and Learning Rate Effect | Parameter updates | Conceptual (synthetic) | Core | 05 |
| V12 | Backpropagation Graph | Gradient flow through layers | Conceptual | Core | 05 |
| V13 | Preprocessing, Training Workflow and Device Placement | Pipeline orientation | Conceptual | Supporting | 06 |
| V14 | Online Training Loss and End-of-Epoch Validation Loss | Optimization diagnostic | Result | Core | 06, 07 (reused) |
| V15 | Confusion Matrix, ROC Curve, Precision–Recall Curve | Errors, ranking quality, positive class performance | Result | Core | 07 |
| V16 | Fixed End-of-Epoch Loss and Accuracy Learning Curves, training and validation | Learning behavior and generalization | Result | Core | 07 |
| V17 | Architecture Comparison (CNN, RNN, LSTM, Transformer sketches) | Architecture awareness | Conceptual | Core | 08 |
| V18 | Learning-Behavior Patterns: healthy learning, potential underfitting, potential overfitting, optimization instability; no metric values | Curve diagnosis | Conceptual | Core | 07 |
| V19 | Reliability Diagram | Probability calibration | Result | Supporting | 07 |

V15 is implemented for validation predictions (07-C, synthetic validation only). Whether it is
also drawn from the stored test prediction result is part of the protocol declared before test
inference.

V19 is implemented for validation predictions (07-D, synthetic validation only): non-empty bins
only, no connecting line, fit or interpolation, ten fixed bins and a raw sample-count panel.

## Student Exercises & Checkpoints

The **core checkpoints** are the one *Student checkpoint* in each section contract. They fit
inside the section durations. The exercise bank below supports them: items marked **Core** are
what the checkpoints draw on; **Practice** items are optional independent work outside the
160 minutes. No student guide is included at this stage. The only solution material is the
expected reasoning that follows the Section 01–06 checkpoints in the notebook.

| Category | Exercise | Section | Scope |
|---|---|---|---|
| Conceptual | Explain the difference between ML and DL | 01 | Core |
| Conceptual | Identify the parts of an artificial neuron | 02 | Core |
| Conceptual | Explain why nonlinear activation is necessary | 03 | Practice |
| Conceptual | Distinguish Backpropagation from Gradient Descent | 05 | Core |
| Mathematical | Calculate a weighted sum | 02 | Core |
| Mathematical | Apply activation functions by hand | 03 | Core |
| Mathematical | Calculate a small layer output | 04 | Practice |
| Mathematical | Calculate a trainable parameter count | 04 | Core |
| Mathematical | Calculate Binary Cross-Entropy for one prediction | 05 | Practice |
| Mathematical | Perform one parameter update | 05 | Core |
| Practical | Modify a weight or bias | 03 | Practice |
| Practical | Compare activation outputs | 03 | Core |
| Practical | Inspect tensor shapes | 04 | Core |
| Practical | Change the learning rate in a controlled example | 06 | Core |
| Practical | Inspect training and validation curves | 06 | Practice |
| Practical | Compare model evaluation metrics | 07 | Core |
| Conceptual | Explain how online training loss differs from fixed-state loss | 07 | Practice |
| Engineering | Identify a preprocessing leakage scenario | 06 | Practice |
| Engineering | Explain why the target cannot be a feature | 06 | Practice |
| Engineering | Interpret CPU/GPU timing differences | Advanced E | Practice |
| Engineering | Diagnose a learning-curve pattern from loss and accuracy histories | 07 | Core |
| Engineering | Explain the business consequences of a False Positive and a False Negative | 07 | Core |
| Engineering | Select a suitable architecture for a logistics problem | 08 | Core |

## Optional Advanced Sections

These are **outside the 160-minute schedule**. They are an extension plan under instructor
control; there is no commitment that all of them will be implemented.

### Advanced A — XOR & Nonlinear Decision Boundaries

Single-layer perceptron limitation, nonlinear classification, hidden layer contribution.

### Advanced B — Neural Network from Scratch with NumPy

Manual forward propagation, multilayer Backpropagation with analytical gradients, parameter
updates, a NumPy training loop, gradient checking and comparison with PyTorch autograd.

### Advanced C — Learning Rate & Optimization Experiments

Controlled learning rate experiments: convergence, oscillation, instability and validation loss
interpretation.

### Advanced D — Model Capacity & Overfitting

Small versus wider MLP, parameter counts, underfitting, overfitting and the generalization gap.

### Advanced E — CPU vs CUDA Benchmark

Synchronized measurements, warm-up, repeated runs, batch size impact, transfer overhead and
resource consumption, under the [timing conditions](#cpu--cuda-execution-strategy).

### Advanced F — Architecture Selection Workshop

Logistics scenarios, architecture choice, computational trade-offs, data requirements and model
limitations.

Advanced experiments never use the test set.

## Running Instructions

> The notebook currently contains **Sections 00–06**. Complete
> [dataset placement](../../README.md#manual-placement) first, open
> `labs/lab01/lab01_deep_learning_fundamentals.ipynb` in JupyterLab and use
> **Kernel → Restart Kernel and Run All Cells**. The readiness summary (subsection 00.11) must
> report `READY`. Section 01 is Markdown only; Sections 02–05 run NumPy and Matplotlib cells
> (Sections 04 and 05 also run small PyTorch layers on CPU) whose assertions stop the notebook
> if a result differs from the expected value. Subsection 05.06 updates parameters: to repeat
> it, re-run its code cells from the layer-construction cell onwards, not the update cell alone.
>
> 🔒 **Run All stops at the main training cell of subsection 06.07, on purpose.** With the
> default `s06_training_authorized = False` that cell raises `RuntimeError: Applied training is
> blocked because dataset usage authorization has not been confirmed.` The later Section 06
> cells (history, V14, experiment, handoff) do not run, and no model is trained. Subsections
> 06.01–06.06 do run before it, including the split and the preprocessing fit on the dataset:
> the gate blocks training only. Read [Dataset Governance](#dataset-governance) before changing
> the flag: the owner declaration used for development validation does not authorize you. When
> authorized, each run of the main training cell starts a fresh run; it never adds epochs to a
> trained model, and the `READY` handoff exists only in that kernel.

### Local Environment

```powershell
# Choose exactly one profile
uv sync --locked --extra cpu
uv sync --locked --extra cuda
```

With a synchronized environment, start JupyterLab from the repository root:

```powershell
uv run --no-sync jupyter lab
```

### Docker CPU

```powershell
docker compose --profile cpu up --build -d
docker compose logs dl-lab-cpu
```

### Docker CUDA

```powershell
docker compose --profile cuda up --build -d
docker compose logs dl-lab-cuda
```

If the image already exists and dependencies have not changed, omit `--build`:

```powershell
docker compose --profile cpu up -d     # or: --profile cuda
```

Open `http://127.0.0.1:8888` using the tokenized URL from the logs. Token authentication stays
enabled; do not share or commit the token. **Run only one Docker profile at a time** (both use
port 8888; stop a local JupyterLab on that port too). Stop with
`docker compose --profile cpu down` or `docker compose --profile cuda down`. See
[Docker Environment Setup](../../README.md#docker-environment-setup) for details.

## Expected Learning Outcomes

After LAB01, participants can:

- explain the mathematical structure of an artificial neuron;
- calculate the forward pass of a small network;
- interpret activation function behavior;
- explain how loss, gradients and optimization are related;
- state what Backpropagation computes and why it is needed;
- read and explain a basic PyTorch training loop;
- run a simple MLP;
- apply leakage prevention when preprocessing tabular data;
- interpret classification metrics and classification errors;
- diagnose the learning behavior and generalization of a neural network;
- explain conceptually how Deep Learning differs from conventional ML;
- explain the CPU and CUDA device policy;
- explain the basic differences between CNN, RNN, LSTM and Transformer architectures.

No outcome depends on a model reaching a particular accuracy or ROC-AUC.

## Notebook Engineering Acceptance Criteria

These are implementation gates for the **complete** notebook. Apart from NB-41 and NB-42
(below), none has received a final evaluation, because Sections 07–08 do not exist yet.

**Status of every criterion except NB-41 and NB-42: PLANNED — Pending Notebook Implementation
and Validation. NB-41: ACCEPTED. NB-42: ACCEPTED** (2026-12-02, see below).

The 2026-12-01 curriculum revision changed the meaning of the criteria marked *(revised)* and
added those marked *(new)* (see the [Curriculum Revision Log](#curriculum-revision-log)). No
evidence exists for any of them, except the NB-41 and NB-42 evidence below.

**Partial evidence from Section 00** (not a pass; each criterion must be re-evaluated on the
complete notebook):

| ID | Verified for Section 00 only |
|---|---|
| NB-01 | Fresh-kernel execution of Section 00 |
| NB-02, NB-03, NB-04 | Section 00 reuses the configuration loader, the data loading module and the feature extraction interface |
| NB-05 | Fingerprint verified before loading |
| NB-06 | `auto`, `cpu` and unavailable-`cuda` behavior |
| NB-07, NB-08 | Section 00 on CPU and on CUDA |
| NB-09 | Seed handling explained and demonstrated |

Section 02 adds partial evidence for **NB-10** (artificial neuron calculations). Its step
function alone does not satisfy NB-11.

Section 03 adds partial evidence for **NB-11** (activation functions implemented and
visualized). It is not a final evaluation; the complete notebook does not exist yet.

Section 04 adds partial evidence for **NB-12** (NumPy forward propagation) and **NB-13** (matrix
and tensor dimensions for the small synthetic network). Its two standalone `nn.Linear` layers do
not satisfy NB-20 or NB-21, which concern the applied MLP.

Section 05 adds partial evidence for **NB-14** (Gradient Descent on a scalar objective and one
SGD update) and **NB-15** (single-neuron Backpropagation and autograd). For **NB-22**, **NB-24**
and **NB-25** it only shows raw logits passed to `BCEWithLogitsLoss`, one real parameter update
and finite loss and gradients on the synthetic example. This does not satisfy any applied
training gate.

Section 06 adds partial evidence from the **real data, including applied training**
(2026-12-01, owner-declared development validation): **NB-16** (reproducible stratified split),
**NB-17** (no overlap), **NB-18** (training-only preprocessing fit), **NB-19** (dynamic input
dimension), **NB-20** (tensor dtype and shape contracts), **NB-21** (native PyTorch MLP),
**NB-22** (raw logits to the loss), **NB-23** (training and validation modes), **NB-24** (real
parameter updates), **NB-25** (finite loss and gradients) and **NB-26** (loss curves). **NB-31**
has partial evidence (no test inference through Section 06), and **NB-34** only covers device
placement, forward agreement and single-run timings; no speedup claim is made. **NB-41** and
**NB-42** (the fixed-state metric history and the non-interference of the evaluation) are
**ACCEPTED**: actual Local CUDA runtime evidence of 2026-12-02, accepted at report level (see
[Actual dataset runtime validation](#actual-dataset-runtime-validation--metric-history-local-cuda)),
supported by the earlier [synthetic validation](#synthetic-validation-of-the-metric-history)
and by an independent source-level review. The runtime report's own criteria RV-01–RV-26 were
reported as 26 PASS, 0 FAIL, 0 BLOCKED and 0 NOT TESTED at criterion level; the verification
limits documented there (exact threshold equality and alternative thresholds on real data,
label correctness, Local CPU and Docker) remain. NB-27–NB-30, NB-32, NB-33 and NB-43–NB-47 are
not accepted (NB-43 now has implementation and targeted synthetic evidence from 07-B, see the
note below). The NB-26 evidence covers the loss curves of the pipeline without the metric
history and is not evidence for NB-43. Apart from NB-41 and NB-42, none of this is a final
evaluation.

| ID | Future Notebook Acceptance Criteria |
|---|---|
| NB-01 | Notebook executes from a fresh kernel |
| NB-02 | Existing configuration loader is reused |
| NB-03 | Existing data loading module is reused |
| NB-04 | Approved feature selection contract is enforced |
| NB-05 | Dataset fingerprint is verified |
| NB-06 | Runtime device policy is implemented correctly |
| NB-07 | CPU execution is supported |
| NB-08 | CUDA execution is supported |
| NB-09 | Random seed handling is documented |
| NB-10 | Artificial neuron calculations are demonstrated |
| NB-11 | Activation functions are implemented and visualized |
| NB-12 | NumPy forward propagation is demonstrated |
| NB-13 | Matrix and tensor dimensions are explained |
| NB-14 | Gradient Descent is demonstrated |
| NB-15 | Backpropagation and autograd are explained |
| NB-16 | Stratified split is reproducible |
| NB-17 | Split overlap is prevented |
| NB-18 | Preprocessing is fitted on training data only |
| NB-19 | Neural network input dimension is dynamic |
| NB-20 | Tensor dtype and shape contracts are enforced |
| NB-21 | MLP uses native PyTorch APIs |
| NB-22 | `BCEWithLogitsLoss` receives raw logits |
| NB-23 | Training and validation modes are correct |
| NB-24 | Training loop performs real parameter updates |
| NB-25 | Loss and gradients are finite |
| NB-26 | Training and validation curves are generated |
| NB-27 | *(revised)* No conventional ML estimator is trained; only labeled analytical reference values are used |
| NB-28 | *(revised)* All evaluation uses the partitions of the same Section 06 run, verified by split fingerprints |
| NB-29 | Classification metrics use correct inputs |
| NB-30 | *(revised)* Validation diagnostics are completed before test predictions are accessed, with the candidate, threshold and settings fixed before test evaluation |
| NB-31 | Test set is protected from tuning |
| NB-32 | Final evaluation is performed according to the declared protocol |
| NB-33 | *(revised)* Generalization and error-analysis conclusions cite actual results and their limitations |
| NB-34 | CPU/CUDA claims are evidence-based |
| NB-35 | CNN/RNN/LSTM/Transformer overview is included |
| NB-36 | Student checkpoints are included |
| NB-37 | Core material fits the training schedule |
| NB-38 | Optional content is clearly separated |
| NB-39 | Dataset and model limitations are documented |
| NB-40 | No unsupported production claims are made |
| NB-41 | *(new)* The epoch history records `train_eval_loss`, `train_accuracy` and `validation_accuracy` on the same fixed end-of-epoch state, with sample-weighted loss, per-sample correct counts and the configured threshold rule |
| NB-42 | *(new)* Training evaluation uses a separate loader; changes neither the model, gradients, optimizer, training sampler nor training sample order; and is timed separately |
| NB-43 | *(new)* Actual learning curves come from freshly trained history; online training loss is identified separately and conceptual illustrations are separated from results |
| NB-44 | *(new)* Before Section 07 consumes the handoff, authorization, dataset identity, split fingerprints, preprocessing state, candidate fingerprint and metric history are verified |
| NB-45 | *(new)* Test evaluation requires its own default-deny opt-in and never starts from Run All alone; the lifecycle state refuses repeated or retried inference in a kernel; all final test metrics come from one prediction result; limitations are documented |
| NB-46 | *(new)* The final evaluation uses the configured threshold declared before results; the value is not hardcoded, and no threshold is optimized or selected |
| NB-47 | *(new)* No calibration fitting or recalibration is performed, and no calibrated-probability claim is made without evidence |

NB-08 requires execution on a CUDA-capable machine. NB-37 requires a timed rehearsal.

**Accepted criteria (2026-12-02):** NB-41 and NB-42 only. The criterion texts above are
unchanged. This acceptance does not accept NB-01–NB-40 or NB-43–NB-47 as gates of the complete
notebook, Section 07, V16, V18, V19, a classification quality evaluation or the protected test
evaluation.

**Evidence without acceptance (2026-12-02):** the Section 07-A Evaluation Foundation adds
implementation and **synthetic** validation evidence for **NB-44** (handoff verification:
authorization, dataset identity, split fingerprints, preprocessing state, candidate fingerprint
and metric history) and supporting evidence for **NB-28** (the partitions of the same Section 06
run, verified by split fingerprints). There is no actual dataset evidence, and **neither
criterion is accepted**. The criterion texts are unchanged, and the NB-41 and NB-42 acceptance
stands.

**Evidence without acceptance (2026-12-03):** the Section 07-C Validation Classification
Evaluation adds implementation and **synthetic** validation evidence for **NB-29**
(classification metrics use correct inputs) and supporting evidence for **NB-27** (analytical
references only), **NB-28**, **NB-33** and **NB-46** (the configured threshold is read, not
hardcoded, and no threshold is selected). There is no actual dataset evidence and **none of
these criteria is accepted**; no new final NB acceptance is assigned, and the criterion texts,
NB-41 and NB-42 are unchanged.

**Evidence without acceptance (2026-12-03):** the Section 07-D Probability Calibration adds
implementation and **synthetic** validation evidence for **NB-47** (no calibration fitting or
recalibration is performed, and no calibrated-probability claim is made; supporting evidence
only) and supporting evidence for **NB-28**, **NB-33** and **NB-46** (the same validation
predictions are used, nothing is selected and the configured threshold is identity metadata
only). There is no actual dataset evidence and **none of these criteria is accepted**; no new
final NB acceptance is assigned, and the criterion texts, NB-41 and NB-42 are unchanged.

**Evidence without acceptance (2026-12-03):** the Section 07-E Protected Test Evaluation adds
implementation and **synthetic** validation evidence for **NB-45** (a separate default-deny opt-in,
a lifecycle that refuses repeated or retried inference in a kernel, and all final test metrics from
one prediction result) and supporting evidence for **NB-30**, **NB-31**, **NB-32**, **NB-46** and
**NB-47**. There is no actual dataset evidence and the protected test partition has not been
evaluated; **none of these criteria is accepted**. No new final NB acceptance is assigned, and the
criterion texts, NB-41 and NB-42 are unchanged.

## Dataset & Methodological Limitations

- The dataset is educational and not verified production data from a logistics company.
- Its license and redistribution permission are not verified.
- Prediction-time availability of the selected features is an assumption.
- Reuse of the dataset in the earlier ML training is confirmed; whether the earlier and LAB01
  test partitions are identical is unverified. LAB01 evaluation results, including test
  results, are educational, and no independent production generalization is claimed.
- Dataset qualification statistics were computed on the **full file**, including rows that will
  later belong to the test split. They qualify the data and must not guide feature, model or
  threshold choices. The same applies to findings remembered from the earlier ML labs.
- A single stratified split gives one estimate; metric values, and differences between
  partitions, may reflect sampling noise.
- No temporal information is used, so performance on future shipments is not evaluated.
- Observed categories and numeric ranges describe this file only.
- The core scope does not check probability calibration. The supporting reliability diagram and
  Brier Score (07-D, synthetic validation only) use ten fixed bins on one validation split,
  involve no calibration fitting and do not show that any probability is calibrated.
- Single-evaluation protection of the test set is procedural beyond one kernel
  ([limitations](#limitations--methodological-isolation)).
- Fairness is not evaluated; excluding `Gender` does not prove that a model is fair.
- Bitwise reproducibility across devices, platforms and library versions is not guaranteed.

## Implementation Roadmap

The notebook is developed **section by section**, never all at once. Each section has its own
implementation and validation checkpoint before the next one starts.

| Section | Topic | Status |
|---|---|---|
| 00 | Environment & Dataset Readiness | Implemented |
| 01 | Deep Learning Introduction & ML vs DL | Implemented |
| 02 | Artificial Neurons & Perceptron | Implemented |
| 03 | Weights, Biases & Activation Functions | Implemented |
| 04 | Feedforward, MLP & Forward Propagation | Implemented |
| 05 | Loss, Gradient Descent & Backpropagation | Implemented |
| 06 | Building a Neural Network with PyTorch (original pipeline) | **ACCEPTED** (implemented; applied training validated under an owner declaration, blocked by default) |
| 06 extension | Epoch-Level Metric Tracking implementation | **ACCEPTED** |
| 06 extension | Synthetic validation (local CPU/CUDA, Docker CPU/CUDA) | **ACCEPTED** — report-level evidence |
| 06 extension | Independent source-level review | **ACCEPTED** |
| 06 extension | Actual dataset runtime validation (Local CUDA only) | **ACCEPTED** — report-level evidence |
| 06 extension | NB-41 and NB-42 | **ACCEPTED** |
| 06 extension | Runtime evidence and documentation synchronization (2026-12-02) | **ACCEPTED** — after the independent source-level review of commit `fe7bd00` |
| 07-A | Evaluation Foundation (preliminary engineering checkpoint) | **ACCEPTED AND CLOSED** — independent review of commit `d162185`; F-EF-007, F-EF-008 and F-EF-009 resolved |
| 07-B | Learning Diagnostics (07.01–07.03, V16, V18) | **ACCEPTED AND CLOSED** — independent review of commit `50ef1a9`; targeted synthetic validation only, no integrated runtime evidence |
| 07-C | Validation Classification Evaluation (07.04–07.07, V15) | **IMPLEMENTED** — core accepted at source level; F-VC-018, F-VC-019 and F-VC-020 were **corrected in 07-F** with targeted synthetic evidence (independent review pending); targeted synthetic validation only (levels U, V, G, S; I NOT TESTED); no new final NB acceptance |
| 07-D | Probability Calibration (07.08, V19, Brier Score) | **ACCEPTED AND CLOSED at the development/source-review level** — independent review of commit `265bfbd`; synthetic evidence and documented deferred findings (F-CAL-006 and F-CAL-007 INDEPENDENTLY UNVERIFIED; F-CAL-008 corrected in 07-F with targeted synthetic evidence, independent review pending); integrated actual runtime NOT TESTED; no new final NB acceptance |
| 07-E | Protected Test Evaluation Lifecycle (07.09) | **ACCEPTED at the independent source-review level** — commit `1e833d8b9b7d3b24e59ff8f75ee0896e43a0f6ec`; targeted synthetic validation only (levels U, V, G, S; I NOT TESTED); F-EF-006 implemented with synthetic evidence only; no actual protected test evaluation; no new final NB acceptance |
| 07-F | Model Acceptance & Student Checkpoint (07.10) and narrowly scoped corrections | **IMPLEMENTED** — targeted synthetic validation only (levels U, V, G, S; I NOT TESTED); independent source review pending; no actual protected test evaluation; no new final NB acceptance |
| 07 | Neural Network Evaluation & Learning Diagnostics | **SECTION 07 IMPLEMENTATION COMPLETE** (07-A to 07-F are in the notebook); **FINAL INTEGRATED ENGINEERING ACCEPTANCE PENDING**; protected test evaluation has not been performed |
| 08 | CNN, RNN, LSTM & Transformer Overview | Planned |

Section 07 depends on the Section 06 extension. Each implementation step needs its own
approval. The curriculum wording of the notebook, root README and configuration comment was
synchronized with this contract on 2026-12-01, and the Section 06 metric history was
implemented the same day and validated on synthetic data. It was validated on the real dataset
(Local CUDA only) on 2026-12-02. The
[known differences](#known-differences-outside-this-document) are resolved or kept for a
documented reason. Of Section 07 the 07-A foundation, the 07-B learning diagnostics
(07.01–07.03, V16, V18), the 07-C validation classification evaluation (07.04–07.07, V15), the
07-D probability calibration (07.08, V19) and the 07-E protected test evaluation lifecycle
(07.09) and the 07-F model acceptance and student checkpoint (07.10; 07-C to 07-F with synthetic
validation only) are implemented; protected test evaluation has not been performed, Section 07
implementation is complete but its final integrated engineering acceptance is pending, Section 08
is not implemented, and LAB01 as a whole is not complete.

### Open Decisions for Notebook Implementation

These need an explicit decision before the section that depends on them. Several require
configuration changes; the configuration validator rejects unknown keys, so adding a key to
`settings.yaml` also requires updating `src/config_loader.py` and its tests.

**Decided for Section 00:**

| Topic | Decision |
|---|---|
| Expected dataset fingerprint | `config/settings.yaml`, section `dataset_integrity` (validated by the configuration loader) |
| Device resolution and seeding | Reusable module [`src/runtime.py`](../../src/runtime.py), tested by `tests/test_runtime.py` |

**Decided for Section 06:**

| Topic | Decision |
|---|---|
| Split procedure | Two stratified `train_test_split` calls on positions with the configured seed; no identity with earlier labs is claimed |
| MLP state to keep | Final epoch of the main configured run |
| Training loss reporting | Sample-weighted running loss during the epoch |
| Thread policy (PyTorch) | `runtime.num_threads` sets PyTorch intra-op threads; Section 06 adds no thread limit for Scikit-learn |
| Metric history evaluation loader | A separate fixed-order loader that owns its seeded CPU generator |
| Metric history non-interference tolerance | Same-environment maximum absolute difference `1e-6`, fixed before the runs and not changed |

**Decided for Section 07 (curriculum revision, 2026-12-01):**

| Topic | Decision |
|---|---|
| Scope | One neural network is evaluated; no conventional ML baselines and no model selection |
| Candidate | Final epoch of the main configured run |
| Decision threshold | The configured value, declared before results; not hardcoded, optimized or selected |
| Test evaluation | A separate default-deny opt-in is mandatory; lifecycle `NOT_EVALUATED`, `IN_PROGRESS`, `COMPLETED`, `FAILED` |
| References | [Analytical references](#analytical-reference-values) only |
| Undefined metrics | Reported as undefined |
| Model acceptance | Engineering acceptance without performance thresholds |
| Delivery | [Instructor-led](#instructor-led-delivery) final test evaluation, as an instructional and methodological policy |

**Still open:**

| Topic | Decision needed | Needed by |
|---|---|---|
| Dataset use | Verify a basis (license or written permission) for corporate training and redistribution, or choose another dataset. Development validation relied only on owner declarations | Corporate delivery |
| Declaration scope | The 2026-12-02 declaration (one Local CUDA execution for the metric history) is consumed. Confirm the scope for any further real-data run: Section 07 actual-data runtime validation, repeated training and the protected test evaluation, or establish another basis | Before the next real-data run |
| Test opt-in mechanism | **Decided and implemented (07-E):** `s07_run_protected_test_evaluation(protocol_fingerprint, authorize=False)`, defined and never called by a notebook cell, needs the exact boolean `True` and the current protocol fingerprint; using it on the actual dataset needs separate project-owner authorization | Resolved by 07-E |
| Reliability diagram binning | **Decided and implemented (07-D):** ten fixed equal-width float64 bins (`np.arange(11, dtype=np.float64) / 10`), declared before results; any change needs its own approval | Resolved by 07-D |
| Recording final results | How the instructor records and shares the final evaluation results with students; notebook outputs and prediction files are not committed | Section 07 implementation |

## Curriculum Revision Log

### 2026-12-01 — Section 07 revision

A documentation change only. No revised or new requirement is implemented or validated, and
the recorded Section 06 evidence is unchanged.

- **Section 07 identity:** "Model Evaluation & ML Baseline Comparison" is replaced by
  "Neural Network Evaluation & Learning Diagnostics".
- **Removed from scope:** `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`,
  conventional ML model fitting, the experimental ML-versus-DL comparison, baseline
  hyperparameters, the baseline thread policy and cross-model selection.
- **Kept:** the conceptual comparison in Section 01, the Machine Learning prerequisites and
  analytical reference values.
- **Schedule:** Section 07 changes from 15 to 25 minutes and LAB01 from 150 to 160 minutes,
  including the unchanged 10-minute break. Other section durations are unchanged.

| Identifier | Change |
|---|---|
| LO-03 | Text unchanged; now Section 01 only |
| LO-24 | **Meaning changed:** from comparing with conventional ML baselines to diagnosing learning behavior and generalization |
| V14 | Figure unchanged; its role is now stated as the **online** loss optimization diagnostic, also reused in Section 07 |
| V16 | **Meaning changed:** from a model comparison chart to fixed-state loss and accuracy learning curves |
| V18, V19 | Added: conceptual learning patterns; reliability diagram |
| M9–M11 | Added: weighted loss and accuracy; threshold-based metrics; score-based metrics |
| NB-27 | **Meaning changed:** from including three baselines to training no conventional ML estimator |
| NB-28 | **Meaning changed:** from identical partitions across models to the partitions of the same Section 06 run |
| NB-30 | **Meaning changed:** from model selection on validation data to completing validation diagnostics before test access |
| NB-33 | **Meaning changed:** from reporting an ML/DL comparison to evidence-based generalization and error conclusions |
| NB-41–NB-47 | Added |

### Known differences outside this document

The notebook and the other files below were **not** modified by the Section 07 revision. The
status column records the later curriculum synchronization. Where a difference remains, this
document defines the future work.

| Location | Difference found by the revision | Status |
|---|---|---|
| Notebook `lab01-title` | States a 150-minute session | Resolved |
| Notebook `s00-01-intro`, `s01-04-comparison`, `s01-06-use-cases`, `s01-06-business-case` | Announce an experimental comparison with conventional ML baselines | Resolved |
| Notebook `s01-07-reasoning` | A conceptual answer says an MLP should be shown against baselines under the same protocol | Kept: a general principle for a hypothetical checkpoint case, not a lab commitment |
| Notebook `s06-02-split`, `s06-02-split-code` (comment), `s06-09-reasoning` | Say the test set is used after model selection | Resolved |
| Notebook `s06-08-interpretation` | Refers to baselines in Section 07 | Resolved |
| Notebook `s06-08-curves`, `s06-08-v14-code` | V14 text, title and legend do not identify the training curve as online loss | Resolved |
| Notebook `s06-handoff` | Describes handoff fields in terms of baselines | Resolved |
| Notebook `s06-summary` | Names the earlier Section 07 and its baselines | Resolved |
| Notebook `s07-overview` and `s07a-checkpoint` | Say that 07.01–07.10 are not implemented, which is no longer true for 07.01–07.03 after 07-B | Kept: appended 07-A cells are protected; the appended cell `s07-01-history` states that 07-B added 07.01, 07.02 and 07.03 |
| Notebook `s06-summary` (the "Next" note) | Says Section 07 is planned and not yet in the notebook, which is no longer fully true after 07-A | Kept: Section 06 cells are not modified; the appended cell `s07-overview` states that only the 07-A foundation exists and 07.01–07.10 do not |
| [`config/settings.yaml`](../../config/settings.yaml), `lab01.evaluation` comment | Says to select alternative thresholds on validation data; the revised policy selects no threshold | Resolved (comment only) |
| [Root README](../../README.md), dataset limitations | Refers to LAB01 model comparisons | Resolved |
| Notebook `s06-08-v14-code`, figure annotation and printed labels | Say "train", "Training loss change" and "training gap" for the online loss; executable strings outside the synchronization scope | Resolved by the metric tracking step: the annotation and printed labels say online training and end-of-epoch validation, and the difference is no longer called a gap |
| Notebook `s06-09-experiment-code`, results table | The row "Final training loss" shows the online loss without saying so | Resolved by the metric tracking step: `Final online training loss`, with fixed-state rows added |

### 2026-12-01 — Curriculum synchronization

Wording only. No planned requirement is implemented, and no notebook, training, inference or
dataset step was executed for this change.

- **Notebook:** twelve Markdown cells and two code cells were reviewed for change; thirteen
  cells changed (eleven Markdown, two code), none was added or removed. In
  `s06-02-split-code` only a comment changed. In `s06-08-v14-code` only comments, two legend
  labels and the figure title changed; plot data and calculations are unchanged.
- **Other files:** the root README dataset limitation and the `lab01.evaluation` threshold
  comment in `config/settings.yaml`; configuration values are unchanged.
- **This document:** methodological limitation wording (dataset reuse is confirmed, test
  partition identity is unverified), the [instructor-led delivery](#instructor-led-delivery)
  policy and the status of the differences above.
- **Evidence:** the Section 06 applied training evidence of 2026-12-01 was produced with the
  notebook **before** this synchronization. At the time of this change the synchronized
  notebook had not been executed (see the next record), and the recorded evidence is not
  presented as a validation of this change.

### 2026-12-01 — Section 06 metric tracking

Implementation of the [fixed-state metric history](#fixed-state-metric-history).

- **Notebook:** seventeen Section 06 cells changed (nine code, eight Markdown); none was added
  or removed, and the first 177 cells are unchanged. The training loop, `s06_train_one_epoch()`,
  the architecture, the optimizer, the configuration values and the candidate policy are
  unchanged.
- **Other files:** the root README configuration note and the `lab01` header comment in
  `config/settings.yaml` no longer say that evaluation values will be re-evaluated with
  controlled experiments; the decision threshold is never optimized or selected. Configuration
  values and schema are unchanged.
- **Validation:** synthetic data only (see
  [Synthetic validation](#synthetic-validation-of-the-metric-history)). No real-dataset run, no
  Section 07, V16, V18 or V19, no conventional ML model and no test evaluation. The governance
  statuses are unchanged and the committed `s06_training_authorized` is `False`.
- **Evidence:** the earlier real-data evidence was not used for this extension.

### 2026-12-02 — Section 06 actual runtime evidence synchronization

A documentation change only. No notebook, configuration, dependency or infrastructure file was
changed, no notebook cell was executed, and no training, inference or dataset access took place
for this change. The committed `s06_training_authorized` remains `False`.

- **Source of the evidence:** the actual Local CUDA runtime validation of the metric history
  (2026-12-02, validated source commit `db45481026f36ed7d428634b7082fa566fe5bfc5`), accepted at
  report level. This synchronization did not repeat the validation.
- **Added:** the subsection
  [Actual dataset runtime validation](#actual-dataset-runtime-validation--metric-history-local-cuda)
  (learning history, learning diagnostics, independent metric verification, batch and optimizer
  counts, test isolation, instrumented timing, V14 and handoff observations, acceptance), the
  deferred findings F-MT-005, F-MT-006 and F-MT-007, an authorization row and a consumption note
  in [Dataset Governance](#dataset-governance), and an accepted-criteria note under the
  acceptance criteria.
- **Updated (status statements only):** the Implementation Status table, the notebook section
  overview, the status of the fixed-state metric history, the remaining-validation list, the
  NB-41 and NB-42 evidence statements (both ACCEPTED), the M9 and V14 status wording, the
  roadmap and the declaration-scope decision.
- **Preserved unchanged:** the applied training evidence of 2026-12-01, the repeatability and
  cross-environment agreement, the historical timing, the synthetic failure tests, the synthetic
  validation of the metric history (including its mutation testing results and the post-hoc
  regression evidence limitations) and the earlier revision-log entries. The synthetic and the
  actual extension evidence stay in separate subsections.
- **Limits that remain:** no actual extension runtime validation on Local CPU or Docker; exact
  threshold equality and alternative thresholds were not exercised on real data; no protected
  test evaluation; Section 07, V16, V18 and V19 remain planned; the dataset license, corporate
  training permission and redistribution permission remain unverified.

### 2026-12-02 — Section 07-A evaluation foundation

Implementation of the [Evaluation Foundation (07-A)](#evaluation-foundation-07-a), the first
Section 07 milestone and a preliminary engineering checkpoint before subsection 07.01.

- **Notebook:** sixteen cells were appended after the final Section 06 cell (nine Markdown,
  seven code); no existing cell was modified, deleted, reordered or re-identified, the
  notebook-level metadata is unchanged, and the notebook holds no outputs or execution counts.
  The committed `s06_training_authorized` remains `False`.
- **This document:** the status statements for Section 07, the Evaluation Foundation
  subsection, a note under the handoff verification contract, evidence for NB-44 and NB-28
  (not accepted), the roadmap, one known difference, and the status of the previous
  documentation synchronization (ACCEPTED after the independent source-level review of commit
  `fe7bd00`). The Section 07 curriculum, learning objectives, durations and acceptance criterion
  definitions are unchanged; Section 07 is not marked as completed.
- **Validation:** disposable synthetic data only, on Local CPU and Local CUDA, plus targeted
  mutation testing on Local CPU; no Docker validation, no actual dataset run, no protected
  test evaluation (see the Evaluation Foundation subsection).
- **Not implemented:** subsections 07.01–07.10, V15, V16, V18, V19, the classification metric
  suite, calibration, protected test inference and its lifecycle, and Section 08.
- **Evidence:** the earlier real-data evidence was not used for this milestone, and no dataset
  was opened or hashed for it.

### 2026-12-02 — Section 07-A targeted correction

Targeted corrections after the engineering review of the [Evaluation Foundation
(07-A)](#evaluation-foundation-07-a); acceptance of NB-44 remains pending.

- **Reporting corrections:** the scenario counts (188 executed and passed, one not applicable)
  and the mutation interpretation (nine valid detections, one inconclusive) were corrected in
  this document; the original result files were preserved unchanged in a separate evidence
  archive.
- **Code correction:** `s07_require_ready_context()` did not compare the notebook's in-memory
  dataset fingerprint with the verified context. The appended cell `s07a-lifecycle-code` now
  fails closed on a missing, malformed or differing identity and invalidates the context; its
  Markdown cell was updated. No earlier cell was changed. A targeted synthetic regression
  (Local CPU, one fixture) passed; the full campaigns were not repeated.
- **Limitation documented:** the protected test handoff integrity is not established by 07-A and
  is deferred to the protected test evaluation milestone.

### 2026-12-02 — Section 07-A targeted integrity correction

Targeted corrections after a source review of commit `72127b0` (findings F-EF-007, F-EF-008 and
F-EF-009); see the integrity correction in the [Evaluation Foundation
(07-A)](#evaluation-foundation-07-a).

- **Notebook:** only appended Section 07-A cells changed (`s07a-state-code`,
  `s07a-handoff-code`, `s07a-candidate-code`, `s07a-lifecycle-code` and the Markdown cells
  `s07a-handoff`, `s07a-lifecycle`, `s07a-prediction`); the inventory (235 cells), the first 219
  cells, the cell identifiers, the metadata and the empty outputs are unchanged, and
  `s06_training_authorized` remains `False`.
- **Code correction:** type-aware fingerprints; revalidation of the cached validation result;
  candidate snapshot verification (six sources and the context copy); the complete ordered history
  bound to the source identity; integrity failures invalidate the published context permanently.
- **Validation and evidence:** targeted synthetic regression and mutation on Local CPU (not the
  previous campaigns); evidence belongs to the corrected working-tree notebook, not to commit
  `72127b0`. The evidence archive is separate from the earlier archives.
- **Unchanged:** F-EF-002 PARTIALLY RESOLVED, F-EF-006 DEFERRED TO 07-E, NB-41 and NB-42 ACCEPTED,
  NB-44 final acceptance pending; no Section 07-B or later milestone, no protected test
  inference or lifecycle, and no change to Sections 00–06.

### 2026-12-02 — Section 07-B learning diagnostics

Implementation of the [Learning Diagnostics (07-B)](#learning-diagnostics-07-b) after the
independent review of commit `d162185`, which accepted and closed Section 07-A (F-EF-007,
F-EF-008 and F-EF-009 resolved).

- **Notebook:** eight cells were appended (subsections 07.01–07.03, V16, V18; V14 reused); the
  first 235 cells are unchanged, the notebook holds 243 cells and no outputs, and
  `s06_training_authorized` remains `False`.
- **This document:** the status statements, the 07-B subsection, the roadmap, one known
  difference (the protected `s07-overview` and `s07a-checkpoint` texts) and the recording of
  F-EF-010 and F-EF-011 by classification. The curriculum, durations and acceptance criterion
  definitions are unchanged.
- **Validation:** targeted synthetic unit, figure and isolated caller tests plus six targeted
  mutants, with no model, no Section 06 execution and no foundation preparation; no integrated
  runtime evidence. The evidence archive is separate from the earlier archives.
- **Unchanged:** F-EF-002 PARTIALLY RESOLVED, F-EF-006 DEFERRED TO 07-E, NB-41 and NB-42
  ACCEPTED, NB-43 and NB-44 not accepted; no subsection 07.04 or later, no V15 or V19, no
  protected test evaluation, no candidate selection and no change to Sections 00–06 or 07-A.

### 2026-12-03 — Section 07-C validation classification evaluation

Implementation of the [Validation Classification Evaluation (07-C)](#validation-classification-evaluation-07-c)
(subsections 07.04–07.07 and V15) after the independent review of commit `50ef1a9`, which accepted
and closed Section 07-B.

- **Notebook:** twelve cells were appended (six Markdown, six code); the first 243 cells are
  unchanged, the notebook holds 255 cells and no outputs, and `s06_training_authorized` remains
  `False`.
- **This document:** the status statements, the 07-B closure note, the 07-C subsection, the
  roadmap and the evidence-without-acceptance paragraph. The curriculum, durations and
  acceptance criterion definitions are unchanged.
- **Validation:** targeted synthetic unit, visualization and isolated caller tests, a static
  verification and eight mutations, with no model, no Section 06 execution, no foundation
  preparation and no DataLoader iteration; no integrated runtime evidence. The evidence archive
  is separate from the earlier archives.
- **Unchanged:** F-EF-002 PARTIALLY RESOLVED, F-EF-006 DEFERRED TO 07-E, NB-41 and NB-42
  ACCEPTED, NB-43 and NB-44 not accepted; no subsection 07.08 or later, no V19, no Brier Score, no
  protected test evaluation, no candidate selection and no change to Sections 00–06, 07-A or 07-B.

### 2026-12-03 — Section 07-D probability calibration

Implementation of the [Probability Calibration (07-D)](#probability-calibration-07-d) (subsection
07.08, V19 and the binary Brier Score) after the 07-C core was accepted at source level.

- **Notebook:** six cells were appended (three Markdown, three code); the first 255 cells are
  unchanged, the notebook holds 261 cells and no outputs, and `s06_training_authorized` remains
  `False`.
- **This document:** the status statements, the 07-D subsection, the roadmap, the Open Decisions
  row for the reliability diagram binning, the limitation sentence and the
  evidence-without-acceptance paragraph. The curriculum, durations and acceptance criterion
  definitions are unchanged.
- **Validation:** targeted synthetic unit, visualization and isolated caller tests, a static
  verification and five mutations, with no model, no Section 06 execution, no foundation
  preparation, no DataLoader iteration and no calibration fitting; no integrated runtime
  evidence. The evidence archive is separate from the earlier archives.
- **Unchanged:** the 07-C findings F-VC-018, F-VC-019 and F-VC-020 remain OPEN AND DEFERRED,
  NB-41 and NB-42 ACCEPTED, NB-43 to NB-47 not accepted; no subsection 07.09 or 07.10, no
  Expected or Maximum Calibration Error, no recalibration, no protected test evaluation and no
  change to Sections 00–06, 07-A, 07-B or 07-C.

### 2026-12-03 — Section 07-E protected test evaluation lifecycle

Implementation of the [Protected Test Evaluation (07-E)](#protected-test-evaluation-07-e)
(subsection 07.09) after the independent review of commit
`265bfbde9625af1b8793d234e654712b8d3b9859`, which accepted and closed Section 07-D at the
development/source-review level.

- **Notebook:** twelve cells were appended (five Markdown, seven code); the first 261 cells are
  unchanged, the notebook holds 273 cells and no outputs, `s06_training_authorized` remains
  `False` and no cell calls the protected entry point.
- **This document:** the status statements, the 07-D closure wording, the 07-E subsection, the
  opt-in and lifecycle pointers, the roadmap, the Open Decisions row for the opt-in mechanism, the
  limitation sentence, the evidence-without-acceptance paragraph and the Model Evaluation Strategy
  status line. The curriculum, durations and acceptance criterion definitions are unchanged.
- **Validation:** a frozen preregistration, 117 targeted synthetic fixtures, a static verification
  and ten mutations in two of three approved harness launches, with no neural network, no Section
  06 execution, no foundation preparation, no DataLoader, no actual dataset access or hashing and
  no protected test evaluation; no integrated runtime evidence. The evidence archive is separate
  from the earlier archives.
- **Unchanged:** F-EF-002 PARTIALLY RESOLVED; F-EF-006 implemented with synthetic evidence and
  independent source review pending; F-VC-018, F-VC-019, F-VC-020 and F-CAL-008 OPEN AND DEFERRED;
  F-CAL-006 and F-CAL-007 INDEPENDENTLY UNVERIFIED; NB-41 and NB-42 ACCEPTED, NB-43 to NB-47 not
  accepted; no subsection 07.10, no protected test evaluation and no change to Sections 00–06 or
  to 07-A to 07-D.

### 2026-12-03 — Section 07-F model acceptance and student checkpoint

Implementation of the [Model Acceptance & Student Checkpoint (07-F)](#model-acceptance--student-checkpoint-07-f)
(subsection 07.10) and the narrowly scoped corrections of existing cells, after the independent
source review that accepted 07-E at commit `1e833d8b9b7d3b24e59ff8f75ee0896e43a0f6ec`.

- **Notebook:** four cells were appended (three Markdown, one code) and ten existing cells were
  corrected (a limited exception to append-only; IDs and order preserved, every other existing cell
  JSON-identical); the notebook holds 277 cells (157 Markdown, 120 code), no outputs, and
  `s06_training_authorized` remains `False`; no cell calls the protected entry point.
- **This document:** the status statements, correction notes in the 07-C and 07-D subsections
  (F-VC-018, F-VC-019, F-VC-020, F-CAL-008), the 07-E wording (F-PTE-008 to F-PTE-011), the new
  07-F subsection, the Model Acceptance paragraph, the independence wording, the roadmap and this
  entry. The curriculum, durations and acceptance criterion definitions are unchanged.
- **Validation:** a frozen preregistration, 42 targeted synthetic fixtures (467 assertions), a
  static verification and five mutations (M44–M48) in two harness launches (the first failed at
  import and is counted), with no neural network, no Section 06 execution, no foundation
  preparation, no DataLoader, no actual dataset access or hashing and no protected test evaluation;
  no integrated runtime evidence. The evidence archive is separate from the earlier archives.
- **Unchanged:** F-CAL-006 and F-CAL-007 INDEPENDENTLY UNVERIFIED; F-EF-002 PARTIALLY RESOLVED;
  F-EF-006 implemented with synthetic evidence and actual runtime NOT TESTED; NB-41 and NB-42
  ACCEPTED; no new final NB acceptance; Section 07 implementation is complete but its final
  integrated engineering acceptance is pending; no Section 08 and no change to Sections 00–06,
  07-A or 07-B.
- **Pre-commit documentation corrections (F-MAC-001 to F-MAC-004):** the approved MAC-01 to MAC-20
  definitions were restored in the acceptance matrix (MAC-20 is the execution budget), the two
  findings numbered F-PTE-008 were separated by an explicit alias, the 07-F consumer is described
  with its actual side-effect boundary instead of as read-only, and the M47 and M48 attribution was
  confirmed from retained evidence. No executable notebook content changed and nothing was rerun.
