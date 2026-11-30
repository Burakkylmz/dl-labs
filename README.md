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

### CUDA Verification

```bash
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA device')"
```

### CPU Fallback

Code selects the device at runtime:

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

With the `cpu` profile, or with the `cuda` profile on a machine without a usable
NVIDIA GPU/driver, `torch.cuda.is_available()` returns `False` and computation runs on CPU.

### Known Limitations

- The `nvidia-smi` "CUDA Version" is the maximum runtime the driver supports, not the
  installed toolkit. PyTorch ships its own CUDA runtime; no CUDA Toolkit install is needed.
- PyTorch 2.15 is published only for CUDA 13.2 (requires an R580+ driver), so the project
  stays on PyTorch 2.14.x with CUDA 12.6 for broad driver compatibility.
- The lockfile targets Windows x86-64 and Linux x86-64 only; macOS and ARM are not supported.
- The `cuda` profile is a large download (several GB) on Linux, where CUDA libraries are
  installed as separate `nvidia-*` wheels.