# dl-labs

A Docker-based, reproducible Deep Learning training environment
with PyTorch, CUDA support, hands-on Jupyter notebooks,
and real-world logistics and supply chain use cases.

## Local Environment Setup

### Requirements

| Component | Requirement |
|---|---|
| Python | 3.11 (pinned in `.python-version`, managed by uv; system Python is not used) |
| uv | Recent release (validated with uv 0.11.7) |
| Platforms | Windows x86-64, Linux x86-64 |
| GPU (optional) | NVIDIA GPU with a driver supporting CUDA 12.6+ (Windows ≥ 560, Linux ≥ 560 recommended) |

If Python 3.11 is not available, uv installs an isolated copy:

```bash
uv python install 3.11
```

### Install

Dependencies are defined in `pyproject.toml` and locked in `uv.lock`.
PyTorch is provided through two **mutually exclusive** accelerator extras.
Select exactly one:

```bash
# CPU-only PyTorch (any machine)
uv sync --locked --extra cpu

# CUDA 12.6 PyTorch (NVIDIA GPU)
uv sync --locked --extra cuda
```

> Plain `uv sync` does **not** select an accelerator and installs no PyTorch build.
> Requesting both extras (`--extra cpu --extra cuda`) is rejected by uv.

The `dev` dependency group (pytest) is installed by default.

| Profile | PyTorch build | Package index |
|---|---|---|
| `cpu` | `torch 2.14.1+cpu` | `https://download.pytorch.org/whl/cpu` |
| `cuda` | `torch 2.14.1+cu126` | `https://download.pytorch.org/whl/cu126` |

All other packages resolve from PyPI. The PyTorch indexes are `explicit` and used only for `torch`.

### Switching Profiles

Re-run `uv sync` with the other extra. uv replaces the PyTorch build in `.venv` in place:

```bash
uv sync --locked --extra cuda   # switch to GPU
uv sync --locked --extra cpu    # switch to CPU
```

### Dependency Locking

```bash
uv lock            # re-resolve after editing pyproject.toml
uv lock --check    # verify uv.lock is up to date
```

Do not install packages with `pip install`; add them to `pyproject.toml` and re-lock.

### Verification

`uv run` syncs the environment before running. Without an accelerator extra it does not
install any PyTorch build (on a fresh clone `import torch` fails), so state the profile
explicitly. Note that the extra also *switches* the environment: running
`uv run --extra cpu` in a CUDA environment replaces the CUDA build with the CPU build.

```bash
# CPU profile
uv run --locked --extra cpu python -c "import torch; print(torch.__version__)"

# CUDA profile
uv run --locked --extra cuda python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

If the environment was already synchronized with `uv sync --locked --extra <profile>`,
`uv run --no-sync` runs against it as-is without touching installed packages:

```bash
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### CPU Fallback

Code selects the device at runtime:

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

With the `cpu` profile, or with the `cuda` profile on a machine without a usable
NVIDIA GPU/driver, `torch.cuda.is_available()` returns `False` and computation runs on CPU.

LAB code does not repeat this expression: it applies the configured device policy through
`configure_runtime(config)` in `src/runtime.py` (see [Runtime Initialization](#runtime-initialization)).

### Known Limitations

- The `nvidia-smi` "CUDA Version" is the maximum runtime the driver supports, not the
  installed toolkit. PyTorch ships its own CUDA runtime; no CUDA Toolkit install is needed.
- PyTorch 2.15 is published only for CUDA 13.2 (requires an R580+ driver), so the project
  stays on PyTorch 2.14.x with CUDA 12.6 for broad driver compatibility.
- The lockfile targets Windows x86-64 and Linux x86-64 only; macOS and ARM are not supported.
- The `cuda` profile is a large download (several GB) on Linux, where CUDA libraries are
  installed as separate `nvidia-*` wheels.

## Docker Environment Setup

The Docker environment provides the same locked dependencies as the local setup inside a
Linux container, in two profiles built from a single `Dockerfile` and the same `uv.lock`:

| Compose profile | Service | Image | PyTorch build | GPU |
|---|---|---|---|---|
| `cpu` | `dl-lab-cpu` | `dl-labs:cpu` | `2.14.1+cpu` | No |
| `cuda` | `dl-lab-cuda` | `dl-labs:cuda` | `2.14.1+cu126` | NVIDIA, passed through at runtime |

### Requirements

- **Docker Desktop** (Windows) with the **WSL2 backend** and **Linux containers**, or Docker Engine (Linux).
- **Docker Compose v2** (`docker compose`, validated with v5.6.1).
- **CUDA profile only:**
  - NVIDIA GPU with a driver supporting CUDA 12.6+ installed on the **host**.
    Do not install a Linux NVIDIA driver inside WSL2; the Windows driver is shared with WSL2.
  - Windows: Docker Desktop GPU support (WSL2 backend) provides the NVIDIA runtime.
  - Linux: NVIDIA Container Toolkit installed and configured for Docker.
  - No CUDA Toolkit is required on the host or in the image; the CUDA runtime libraries
    come with the locked PyTorch wheels.

Check GPU passthrough on the host before using the CUDA profile:

```powershell
docker run --rm --gpus all python:3.11.15-slim-trixie nvidia-smi
```

### Build and Start

```powershell
# CPU profile
docker compose --profile cpu up --build -d

# CUDA profile
docker compose --profile cuda up --build -d
```

Images can also be built without starting a container:

```powershell
docker compose --profile cpu build dl-lab-cpu
docker compose --profile cuda build dl-lab-cuda
```

The CUDA image is built without GPU access; the GPU is only attached when the container starts.
`docker compose up` without `--profile` starts nothing, because both services are profile-gated.

### Access JupyterLab

JupyterLab listens on `127.0.0.1:8888` (localhost only) and requires a token.
A new random token is generated at every container start; read it from the logs:

```powershell
docker compose logs dl-lab-cpu
docker compose logs dl-lab-cuda
```

Open the printed `http://127.0.0.1:8888/lab?token=...` URL. Do not share or commit the token.

### Stop

```powershell
docker compose --profile cpu down
docker compose --profile cuda down
```

### Switching Profiles

Both services publish host port `8888`, and Compose profiles do not exclude each other.
**Stop the running profile before starting the other one**; running both at the same time
fails with a port conflict and is not a supported setup.

```powershell
docker compose --profile cpu down
docker compose --profile cuda up -d
```

### GPU Verification

```powershell
docker compose exec dl-lab-cuda python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
docker compose exec dl-lab-cuda nvidia-smi
```

`torch.cuda.is_available()` must return `True` in the `dl-lab-cuda` container. If it returns
`False`, the container fell back to CPU; that is not a working GPU setup.

### Bind Mounts

Only the working directories are mounted into `/app`, so changes persist on the host and
survive container removal and image rebuilds:

| Host | Container |
|---|---|
| `./labs` | `/app/labs` |
| `./data` | `/app/data` |
| `./config` | `/app/config` |
| `./src` | `/app/src` |
| `./doc` | `/app/doc` |

The Python environment lives in `/opt/venv` inside the image. The host `.venv`, `.git` and
any `.env` files are never mounted or copied into the image.

### Dependency Reproducibility

- The image runs `uv sync --locked --extra <cpu|cuda>`: the build fails if `uv.lock` is out
  of date and never modifies it.
- Base image (`python:3.11.15-slim-trixie`) and uv (`0.11.7`) are pinned by tag and digest.
- Dependencies are installed at build time only; containers never install packages at startup.
- `ACCELERATOR` accepts only `cpu` or `cuda`; any other value fails the build.
- To change dependencies, edit `pyproject.toml`, run `uv lock`, and rebuild the images.

### Runtime Details

- Containers run as the unprivileged user `labuser` (UID 1000). `/opt/venv` is read-only for
  this user; install packages through `pyproject.toml`, not inside a running container.
- `shm_size` is `1gb` for PyTorch `DataLoader` workers (Docker's default is 64 MB).
- `init: true` runs a minimal init process for signal handling and child process cleanup.
- No restart policy is set: containers do not start automatically with Docker Desktop.

### Known Limitations

- The CUDA image is several GB larger than the CPU image because of the CUDA runtime wheels.
- On Windows, bind-mounted files from the Windows filesystem are slower than files inside WSL2.
- Docker Desktop limits container memory to its WSL2 VM allocation (by default about half of host RAM).
- Docker Desktop GPU support on Windows requires the WSL2 backend; Hyper-V backend is not supported.

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `failed to connect to the docker API` | Docker Desktop is not running. Start it and retry. |
| `Bind for 127.0.0.1:8888 failed: port is already allocated` | Another profile or application uses port 8888. Stop it first. |
| `could not select device driver "nvidia"` | GPU support is unavailable in Docker. Check the host driver and Docker GPU support. |
| `torch.cuda.is_available()` is `False` in `dl-lab-cuda` | GPU not passed through. Run the `nvidia-smi` check above. |
| Browser asks for a password or token | Use the tokenized URL from `docker compose logs`. |
| `DataLoader` worker crashes with shared memory errors | Lower `num_workers` or batch size. |

## Centralized Configuration

`config/settings.yaml` is the single source of truth for project settings.
Notebooks and modules read values from it instead of hard-coding them.
It must never contain passwords, API keys or tokens.

| Section | Scope |
|---|---|
| `project_name`, `random_seed`, `dataset_dir`, `lab_dir`, `log_level` | Global |
| `runtime` | Device policy, determinism, dtype, CPU threads, DataLoader workers |
| `data` | Dataset registry: logical name → project-relative file path |
| `dataset_integrity` | Expected SHA-256 of registered dataset files |
| `lab01` | LAB-specific target, split, model, training and evaluation settings |

### Usage

```python
from src.config_loader import load_config, resolve_project_path

config = load_config()

dataset_path = resolve_project_path(config["data"]["ecommerce_shipping"])

print(config["project_name"])
print(config["runtime"]["device"])
print(dataset_path)
```

`load_config()` reads, parses and validates the file, then returns a new dictionary on every
call. It has no side effects: it does not import PyTorch, set seeds, configure logging, read
datasets or create files.

`resolve_project_path()` turns a project-relative path into an absolute one, for example
`<project-root>/data/ecommerce_shipping/Train.csv` locally and
`/app/data/ecommerce_shipping/Train.csv` in Docker. A resolved path does **not** mean the file
exists; dataset loading and validation are described in [Dataset Setup & Validation](#dataset-setup--validation).

### Project Root and Notebook Imports

`get_project_root()` derives the root from the location of `src/config_loader.py`, so it works
from any working directory and does not depend on `.git` or `pyproject.toml` (which are not
mounted into Docker containers).

The project is not an installable package (`package = false`), so a notebook adds the project
root to `sys.path` before importing from `src`. This snippet finds the root from any
directory under the project, locally and in Docker:

```python
import sys
from pathlib import Path

PROJECT_ROOT = next(
    path for path in [Path.cwd(), *Path.cwd().parents]
    if (path / "src" / "config_loader.py").is_file()
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config, resolve_project_path
```

### Configuration Semantics

- **Paths** are relative to the project root and use forward slashes. Absolute paths, Windows
  drive or UNC paths, `..` segments and symlinks resolving outside the project are rejected.
  Dataset paths must be files under `dataset_dir`.
- **`random_seed: 42`** matches `ml-labs`. Loading the configuration never applies it; LAB code
  seeds explicitly.
- **`runtime.device`**:
  - `auto` uses CUDA when available and otherwise falls back to CPU.
  - `cpu` always uses CPU.
  - `cuda` requires CUDA and must fail with a clear error rather than fall back silently.

  This policy is independent of the Docker `DL_LABS_ACCELERATOR` variable, which only
  describes the installed PyTorch build.
- **`runtime.deterministic: false`** does not enforce deterministic algorithms. Even with a
  fixed seed, results are not guaranteed to be bitwise identical between CPU and CUDA, or
  across hardware and library versions.
- **`runtime.num_workers: 0`** loads data in the main process, the most compatible setting for
  Windows and JupyterLab.
- **`dataset_integrity.<name>`** holds `algorithm` (only `sha256`) and `expected_hash` (64
  lowercase hexadecimal characters). Entries must name a registered dataset, and
  `ecommerce_shipping` is required. The loader checks only the format: it never reads or hashes
  the dataset. Verification happens in LAB code. Never change an expected hash to make a
  different file pass.
- **LAB01 model, training and evaluation values are provisional educational defaults**, not
  tuned or validated hyperparameters. Model and training values may be examined in controlled
  experiments during LAB01. The decision threshold is **never** optimized or selected, and
  test results are never used to choose it.
- **`lab01.model`** defines hidden layers only. The input size is derived from the data
  after preprocessing. The output layer emits a single logit. With `bce_with_logits`, the model
  must **not** end with a Sigmoid layer; apply `torch.sigmoid` only to turn logits into
  probabilities.
- **`protect_test_set: true`** is a policy: the test set must not be used for model or
  threshold selection. The flag alone does not block access; enforcement belongs to LAB code.

### Validation

Invalid configuration raises `ConfigurationError` naming the full key path, for example
`Invalid configuration: lab01.training.batch_size must be a positive integer.` No silent
defaults are applied. The loader:

- uses `yaml.safe_load` semantics (no Python object construction) and rejects duplicate keys;
- requires every key and rejects unknown keys (catches typos);
- checks types strictly (`true`/`false` are not accepted as numbers; NaN and infinity are
  rejected) and value ranges (split ratios must sum to 1 within a small tolerance).

Write floats with a decimal point (`0.01`, `1.0e-2`): YAML 1.1 reads `1e-2` as a string.

A new LAB adds its section to `settings.yaml` plus one validator function registered in
`LAB_VALIDATORS` in `src/config_loader.py`.

### Runtime Initialization

Loading the configuration changes nothing at runtime. `src/runtime.py` applies the runtime
settings when it is called explicitly; importing it has no side effects.

```python
from src.config_loader import load_config
from src.runtime import configure_runtime

config = load_config()
device = configure_runtime(config)
```

| Function | Behavior |
|---|---|
| `resolve_device(policy)` | `auto`: CUDA if available, else CPU. `cpu`: always CPU. `cuda`: CUDA or `RuntimeConfigurationError`, never a silent fallback |
| `query_gpu_diagnostics(device)` | Optional GPU information for display only; never changes the device. Per-GPU details are queried only for a CUDA device; a GPU query error is reported as `Not available` with a warning, while other exceptions propagate |
| `set_random_seed(seed)` | Seeds Python `random`, NumPy's global generator and PyTorch (CPU and CUDA). Not independent generators such as `np.random.default_rng()` |
| `configure_runtime(config)` | Validates, resolves the device, checks deterministic prerequisites, sets PyTorch intra-op threads, applies the deterministic policy, seeds; returns the device |

These calls change process-wide state on purpose. Only PyTorch intra-op threads are managed
(not OpenMP/BLAS variables, Scikit-learn thread pools or inter-op threads). With
`deterministic: true`, operations without a deterministic implementation raise an error, and
on CUDA the module warns unless `CUBLAS_WORKSPACE_CONFIG` was set to `:4096:8` or `:16:8`
before Python started. A seed or deterministic mode does not guarantee identical results
across hardware, platforms or library versions.

An explicit `cpu` policy does not depend on GPU queries and does not initialize CUDA. When
CUDA is selected, a failing computation stays an error; there is no fallback to CPU.

Runtime tests (`tests/test_runtime.py`) mock CUDA availability to test the device policy;
that is not evidence of GPU computation. One test needs a real CUDA device and is skipped
otherwise.

### Running Configuration Tests

The tests need neither PyTorch, a GPU nor a dataset.

```powershell
# Local environment (already synchronized)
uv run --no-sync python -m pytest tests/test_config.py -v
```

`tests/` is not part of the default Docker bind mounts. Mount it read-only for a one-off run:

```powershell
$repoRoot = (Get-Location).Path
docker compose --profile cpu run --rm --no-deps -v "${repoRoot}/tests:/app/tests:ro" `
  dl-lab-cpu python -m pytest -p no:cacheprovider /app/tests/test_config.py -v
```

## Dataset Setup & Validation

### Dataset

| Property | Value |
|---|---|
| Name | E-Commerce Shipping Data |
| Business problem | Shipment Delay Classification: will a shipment reach the customer on time? |
| Source | Kaggle, [`prachi13/customer-analytics`](https://www.kaggle.com/datasets/prachi13/customer-analytics) (version 1, 2021-02-23) |
| File | `Train.csv`, 440,462 bytes, 10,999 records, 12 columns |
| SHA-256 | `dcdc3fd8f0507ec400174ef70d88d634321cc2ce8f4ea11bf4e8c847fdd325b3` |
| Encoding | UTF-8 with byte order mark, CRLF line endings |

**License:** Kaggle lists the license as "Other (specified in description)", but the
description contains no explicit license or redistribution terms. The license is therefore
**not verified**: the dataset is not committed to this repository and is not redistributed.
Each user downloads it from Kaggle under Kaggle's terms.

The dataset is an educational Kaggle dataset. It is not verified production data from a real
logistics company, and results obtained on it are not production performance claims.

### Manual Placement

The dataset is never downloaded automatically (Kaggle requires a signed-in account).

1. Open the Kaggle page above and download the dataset archive.
2. Extract `Train.csv` without opening and re-saving it (editors may change the encoding or
   line endings, which changes the fingerprint).
3. Place it at:

```text
data/
└── ecommerce_shipping/
    └── Train.csv
```

`data/*` is ignored by Git (only `data/.gitkeep` is tracked) and excluded from the Docker build
context. Containers read the file at runtime through the `./data:/app/data` bind mount.

Verify the file:

```powershell
Get-FileHash data/ecommerce_shipping/Train.csv -Algorithm SHA256
```

The hash must match the SHA-256 above, which is also stored in `config/settings.yaml` under
`dataset_integrity` and can be checked using the command above before using the original dataset in LAB01. A matching hash shows
the bytes are identical to the validated file; it does not prove the labels are correct.

### Schema and Target

| Column | Type | Role |
|---|---|---|
| `ID` | Integer identifier (unique) | Excluded |
| `Warehouse_block` | Categorical | Feature |
| `Mode_of_Shipment` | Categorical | Feature |
| `Customer_care_calls` | Integer | Excluded |
| `Customer_rating` | Integer | Excluded |
| `Cost_of_the_Product` | Numeric | Feature |
| `Prior_purchases` | Integer | Feature |
| `Product_importance` | Categorical | Feature |
| `Gender` | Categorical | Excluded |
| `Discount_offered` | Numeric | Feature |
| `Weight_in_gms` | Numeric | Feature |
| `Reached.on.Time_Y.N` | Binary integer | Target |

**Target semantics** (from the dataset description). The column name is misleading:

| Value | Meaning | Role |
|---|---|---|
| `1` | The shipment did **NOT** reach on time (Late Delivery) | Positive class |
| `0` | The shipment reached on time (On Time) | Negative class |

### Feature Selection

`lab01.features` in `config/settings.yaml` lists the model inputs and defines their order.
Two separate checks in `src/config_loader.py` constrain it.

**Dataset schema** (`ECOMMERCE_SHIPPING_SCHEMA`, what the file must contain):

- every non-target column appears in exactly one of `categorical`, `numerical` or `excluded`;
- feature types match the schema;
- the target appears in none of the lists.

**LAB01 feature policy** (`LAB01_APPROVED_FEATURES`, what the experiment allows):

| List | Required columns (any order) |
|---|---|
| `categorical` | `Warehouse_block`, `Mode_of_Shipment`, `Product_importance` |
| `numerical` | `Cost_of_the_Product`, `Prior_purchases`, `Discount_offered`, `Weight_in_gms` |
| `excluded` | `ID`, `Customer_care_calls`, `Customer_rating`, `Gender` |

Reordering columns within a list is a YAML-only change. Adding, removing or moving a column is
rejected until the policy and its tests are deliberately changed in code.
`select_lab01_features()` validates the configuration again, so editing the dictionary after
loading does not bypass the policy.

| Excluded column | Rationale |
|---|---|
| `ID` | Identifier; not a meaningful model input |
| `Customer_care_calls` | Availability before dispatch cannot be verified |
| `Customer_rating` | May be recorded after delivery; potential leakage |
| `Gender` | No documented operational justification; fairness risk |

These columns are excluded as a precaution, not because they lack predictive value; leakage
is not proven, only not ruled out.

**Prediction-time assumption:** the model is assumed to predict before shipment dispatch. The
dataset alone does not prove that every selected feature is available at that moment; this is
an explicit, documented assumption.

`X` contains 7 raw columns: the categorical features, then the numerical features, in YAML
order. One-hot encoding in LAB01 changes the input size, so the network input layer must be
derived from the preprocessed data and never hard-coded as 7.

### Usage

```python
from src.config_loader import load_config
from src.data_loading import (
    audit_ecommerce_shipping,
    load_ecommerce_shipping,
    select_lab01_features,
)

config = load_config()

dataframe = load_ecommerce_shipping(config)

audit = audit_ecommerce_shipping(dataframe, config)

X, y = select_lab01_features(dataframe, config)

print(dataframe.shape)  # (10999, 12)
print(X.shape)  # (10999, 7)
print(y.shape)  # (10999,)
```

In Docker, run the same code inside a container (for example from JupyterLab). The module
reads `/app/data/ecommerce_shipping/Train.csv` through the bind mount and uses the CPU only.

### Validation and Audit

`load_ecommerce_shipping()` reads the original file and fails with a clear error instead of
repairing anything. It never fills missing values, drops rows, renames columns or coerces
invalid values. It checks:

- **File:** the file must exist, stay inside the dataset directory (symlinks included), and
  have no blank lines.
- **CSV structure:** UTF-8 text, a unique header, and the same field count in every row.
- **Columns:** all schema columns are present and no unexpected ones; column order does not
  matter.
- **Types:**
  - numbers must be finite, in any valid notation (`12`, `12.5`, `1.2e3`);
  - integer columns hold whole numbers;
  - categories are non-empty strings.
- **Values:** no missing values, unique `ID`s, no exact duplicate rows.
- **Target:** only `0` and `1`, with both classes present.

`audit_ecommerce_shipping()` returns a JSON-serializable report:

- structure, dtypes and missing values;
- duplicate findings, including distinct shipments that share identical selected features
  (kept, not removed);
- numerical summaries and category frequencies;
- the target distribution.

The audit qualifies the dataset. It must not be used to choose features, thresholds or models,
which would leak information from the future test split.

| Audit result for the validated file | Value |
|---|---|
| Records / columns | 10,999 / 12 |
| Missing values | 0 |
| Duplicate IDs / exact duplicate rows | 0 / 0 |
| Late Delivery (`1`) | 6,563 (59.67%) |
| On Time (`0`) | 4,436 (40.33%) |

### Tests

Unit tests use small synthetic data only and need neither the real dataset nor a GPU:

```powershell
uv run --no-sync python -m pytest tests/ -v

$repoRoot = (Get-Location).Path
docker compose --profile cpu run --rm --no-deps -v "${repoRoot}/tests:/app/tests:ro" `
  dl-lab-cpu python -m pytest -p no:cacheprovider /app/tests -v
```

Passing unit tests do not prove the real dataset is present or valid; run the usage example
above against the real file for that.

### Limitations

- The license and redistribution terms are not verified (see above).
- The same dataset was used in the earlier `ml-labs` Machine Learning training, and LAB01
  builds on the Machine Learning knowledge from that training. It has not been verified that
  the earlier test partition and the LAB01 test partition are identical. LAB01 evaluation
  results are educational and must not be presented as fully independent evidence of
  production generalization.
- The prediction-time availability of the selected features is an assumption.
- Observed category values and numeric ranges describe this file only; they are not
  business constraints.